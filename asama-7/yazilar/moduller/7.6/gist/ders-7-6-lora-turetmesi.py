"""Ders 0019 — LoRA: düşük ranklı adaptörün türetmesi.

Bölüm A (sıfırdan): LoRALinear (rsLoRA ölçeği, birden çok hedef katman), elle örnek, gradyan ve
birleştirme doğrulaması, bellek ve parametre hesabı, birleştirmenin gecikmesi, adaptör değiş tokuşu,
SVD ve Eckart-Young, DoRA ilklendirme denetimi.
Bölüm B (deney): Ders 0018'in SFT'si (Ders 0008 GPT'si) LoRA ile tekrarlanır: öğrenme oranı, rank ve
ölçek kuralı taraması.
Bölüm C (kütüphane): Qwen2.5-0.5B-Instruct'ta kendi katmanımız ile PEFT sayısal karşılaştırması.

Çalıştırma (GPU kapısıyla):
  python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe asama-7/kod/0019_lora.py > asama-7/kod/cikti/0019_cikti.txt
Tek bölüm için argüman: A, B ya da C. Tohum sabit; tek çalıştırma < 10 dk.
"""
import math
import os
import platform
import sys
import time
from importlib import import_module
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
GECICI = KOD / "tmp0019"
sys.path.insert(0, str(KOD))
s18 = import_module("0018_sft")                    # Ders 0018: SFT verisi, eğitim ve ölçüm (Ders 0008 GPT'si)
g = s18.g
AYGIT = g.AYGIT
baslik = g.baslik
HEDEFLER = ("W_qkv", "W_o", "W1", "W3", "W2")      # GPT'nin bütün doğrusal katmanları (gömme ve norm hariç)


def kontrol(ad, kosul):
    print(f"{ad}: {'GEÇTİ' if kosul else 'KALDI'}")
    assert kosul, ad


# ================================================================ LoRA katmanı
class LoRALinear(nn.Module):
    """y = W0 x + s B A x. W0 (taban Linear) donuk. A: (r, k) Kaiming-uniform(a=sqrt(5)), B: (d, r) sıfır.
    s = alpha / r (LoRA, denklem 3) ya da rslora=True ise alpha / sqrt(r)."""

    def __init__(self, taban, r, alpha, rslora=False):
        super().__init__()
        self.taban = taban
        for p in taban.parameters():
            p.requires_grad_(False)
        self.r, self.alpha, self.rslora, self.birlesti = r, alpha, rslora, False
        self.A = nn.Parameter(torch.empty(r, taban.in_features, device=taban.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(taban.out_features, r, device=taban.weight.device))

    @property
    def olcek(self):
        return self.alpha / math.sqrt(self.r) if self.rslora else self.alpha / self.r

    def delta(self):
        return self.olcek * (self.B @ self.A)                       # (d, k)

    def forward(self, x):
        y = self.taban(x)
        if self.birlesti:
            return y
        h = F.linear(x, self.A.to(x.dtype))                         # (..., r)
        return y + self.olcek * F.linear(h, self.B.to(x.dtype))

    @torch.no_grad()
    def birlestir(self):
        if not self.birlesti:
            self.taban.weight += self.delta().to(self.taban.weight.dtype)
            self.birlesti = True

    @torch.no_grad()
    def ayir(self):
        if self.birlesti:
            self.taban.weight -= self.delta().to(self.taban.weight.dtype)
            self.birlesti = False


def lora_uygula(model, hedefler, r, alpha, rslora=False):
    """Adı hedefler içinde olan her nn.Linear'ı LoRALinear ile sarar; kalan bütün parametreleri dondurur."""
    for p in model.parameters():
        p.requires_grad_(False)
    sarilan = {}
    for ad, ust in list(model.named_modules()):
        for cocuk_ad, cocuk in list(ust.named_children()):
            if cocuk_ad in hedefler and isinstance(cocuk, nn.Linear):
                yeni = LoRALinear(cocuk, r, alpha, rslora)
                setattr(ust, cocuk_ad, yeni)
                sarilan[f"{ad}.{cocuk_ad}".lstrip(".")] = yeni
    return sarilan


def egitilebilir(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def toplam(model):
    return sum(p.numel() for p in model.parameters())


# ================================================================ A1. Elle örnek
def a_elle_ornek():
    baslik("A1. Elle örnek: d=3, k=4, r=2, alpha=4 (s = alpha/r = 2)")
    dt = torch.float64
    W0 = torch.tensor([[1, 0, 2, -1], [0, 1, 1, 0], [2, -1, 0, 1]], dtype=dt)
    A = torch.tensor([[1, 0, 1, 0], [0, 1, 0, -1]], dtype=dt, requires_grad=True)
    B = torch.zeros(3, 2, dtype=dt, requires_grad=True)
    x = torch.tensor([1, 2, 0, 1], dtype=dt)
    t = torch.tensor([1, 1, 3], dtype=dt)
    s, eta = 2.0, 0.05
    print("W0 =", W0.tolist())
    print("A  =", A.tolist(), "; B = 0; x =", x.tolist(), "; hedef t =", t.tolist())

    def ileri():
        h = A @ x
        y = W0 @ x + s * (B @ h)
        return h, y, 0.5 * ((y - t) ** 2).sum()

    h, y0, L0 = ileri()
    print(f"adım 0: h = A x = {h.tolist()}; y = W0 x + s B h = {y0.tolist()}; L = 1/2 ||y - t||^2 = {L0.item():.4f}")
    L0.backward()
    g0 = (y0 - t).detach()
    dB_el = s * torch.outer(g0, h.detach())
    dA_el = s * (B.detach().T @ g0).unsqueeze(1) * x.unsqueeze(0)
    print(f"  g = y - t = {g0.tolist()}")
    print(f"  dL/dB = s g h^T = {dB_el.tolist()}  (autograd farkı {(dB_el - B.grad).abs().max().item():.1e})")
    print(f"  dL/dA = s B^T g x^T = {dA_el.tolist()}  (B = 0 olduğu için; autograd {A.grad.abs().max().item():.1e})")
    kontrol("B = 0 iken dL/dA tam sıfır, dL/dB sıfır değil", A.grad.abs().max().item() == 0 and B.grad.abs().max().item() > 0)
    with torch.no_grad():
        B -= eta * B.grad
        A -= eta * A.grad
    print(f"  SGD (eta = {eta}): B1 = {B.tolist()}; A değişmedi")
    A.grad = B.grad = None
    h, y1, L1 = ileri()
    print(f"adım 1: y = {[round(v, 4) for v in y1.tolist()]}; L = {L1.item():.4f}")
    L1.backward()
    g1 = (y1 - t).detach()
    G = torch.outer(g1, x)                                            # dL/dW (tam ağırlığın gradyanı; saklanmaz)
    print(f"  g = {[round(v, 4) for v in g1.tolist()]}; B1^T g = {[round(v, 4) for v in (B.detach().T @ g1).tolist()]}")
    print(f"  dL/dA = s B^T g x^T = {[[round(v, 4) for v in r_] for r_ in A.grad.tolist()]}")
    print(f"  dL/dB = s g h^T     = {[[round(v, 4) for v in r_] for r_ in B.grad.tolist()]}")
    kontrol("dL/dA = s B^T G, dL/dB = s G A^T (G = g x^T)",
            torch.allclose(A.grad, s * B.detach().T @ G) and torch.allclose(B.grad, s * G @ A.detach().T))
    print(f"  G = dL/dW'nin rankı {torch.linalg.matrix_rank(G).item()} (tek örnek: g x^T); G'yi hiç oluşturmadan da hesaplanır")
    dW = (s * B @ A).detach()
    print(f"  Delta W = s B A = {[[round(v, 4) for v in r_] for r_ in dW.tolist()]}; rank {torch.linalg.matrix_rank(dW).item()}")


# ================================================================ A2. Gradyan ve birleştirme
def a_gradyan_birlestirme():
    baslik("A2. Gradyan yalnız A ve B'ye akar; birleştirilmiş ağırlık aynı çıktıyı verir")
    torch.manual_seed(0)
    tok = s18.tokenizer_kur()
    egit_l, _ = s18.veri_kur(tok)
    egit = s18.ornekleri_kodla(tok, egit_l)
    m = s18.sft_modeli(tok)
    kopya = {k: v.clone() for k, v in m.state_dict().items()}
    sar = lora_uygula(m, HEDEFLER, r=8, alpha=16)
    print(f"sarılan katman sayısı {len(sar)} (6 blok x 5); toplam parametre {toplam(m):,}; eğitilebilir {egitilebilir(m):,}")
    x, y = s18.toplu(egit, range(16))
    _, kayip = m(x, y)
    kayip.backward()
    donuk_grad = [n for n, p in m.named_parameters() if not p.requires_grad and p.grad is not None]
    ab = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    kontrol("donuk parametrelerin hiçbirinde gradyan yok (W0, gömme, norm)", len(donuk_grad) == 0)
    kontrol("eğitilebilir her parametre A ya da B", all(n.endswith(".A") or n.endswith(".B") for n, _ in ab))
    gA = sum(p.grad.abs().sum().item() for n, p in ab if n.endswith(".A"))
    gB = sum(p.grad.abs().sum().item() for n, p in ab if n.endswith(".B"))
    print(f"ilk adım: toplam |dL/dA| = {gA:.1e}; toplam |dL/dB| = {gB:.4f}")
    kontrol("B = 0 iken bütün dL/dA sıfır, dL/dB sıfır değil", gA == 0 and gB > 0)
    # birleştirme: B'yi sıfırdan farklı yap, çıktıyı karşılaştır
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for l in sar.values():
            l.B.copy_(0.05 * torch.randn(l.B.shape, generator=gen).to(AYGIT))
    m.eval()
    xx, _ = s18.toplu(egit, range(32))
    with torch.no_grad():
        a = m(xx).float()
        for l in sar.values():
            l.birlestir()
        b = m(xx).float()
        fark_birlesik = (a - b).abs().max().item()
        for l in sar.values():
            l.ayir()
        c = m(xx).float()
    print(f"birleştirilmiş ve ayrı hesap logit farkı {fark_birlesik:.2e} (logit ölçeği {a.abs().max().item():.2f})")
    kontrol("birleştirilmiş ağırlık aynı çıktıyı verir (fark < 1e-3)", fark_birlesik < 1e-3)
    print(f"birleştir + ayır sonrası logit farkı {(a - c).abs().max().item():.2e}")
    # W0 bit düzeyinde değişmedi mi (birleştir + ayır sonrası)
    w0_fark = max((l.taban.weight - kopya[k_ + ".weight"]).abs().max().item() for k_, l in sar.items())
    print(f"W0'ın en büyük sapması (birleştir + ayır sonrası) {w0_fark:.2e}")
    del m
    torch.cuda.empty_cache()


# ================================================================ A3. Parametre ve bellek
QWEN = dict(d=896, ff=4864, L=24, kv=128, P=494_032_768)


def lora_param_hesap(boyutlar, r):
    """boyutlar: [(d, k), ...] -> r (d + k) toplamı."""
    return sum(r * (d + k) for d, k in boyutlar)


def a_bellek():
    baslik("A3. Parametre ve bellek hesabı")
    # 1. Elle formül: bir (d, k) matris için r (d + k)
    print("tek matris: tam d*k, LoRA r (d + k); GPT-3 175B, d = 12288, r = 4: ", end="")
    d = 12288
    print(f"{d * d:,} -> {4 * 2 * d:,} ({d * d / (4 * 2 * d):.0f} kat az)")
    p_gpt3 = 2 * 96 * 4 * (2 * 12288)
    print(f"GPT-3 175B, yalnız Wq ve Wv, r = 4, 96 katman: 2 * 96 * 4 * 24576 = {p_gpt3:,} (makale: 18M)")
    kontrol("makalenin 18M bütçesi", abs(p_gpt3 - 18e6) / 18e6 < 0.05)
    print(f"  fp16 saklama {p_gpt3 * 2 / 2**20:.1f} MiB (makale: ~35MB); 175e9 * 2 B = {175e9 * 2 / 1e9:.0f} GB -> {350e9 / (p_gpt3 * 2):.0f} kat küçük")

    # 2. Ders GPT'si
    m = s18.sft_modeli(s18.tokenizer_kur())
    sar = lora_uygula(m, HEDEFLER, r=8, alpha=16)
    boy = {k: tuple(l.taban.weight.shape) for k, l in sar.items()}
    P = toplam(m) - egitilebilir(m)
    Pl = egitilebilir(m)
    print(f"ders GPT'si: katman boyutları (d, k): {sorted(set(boy.values()))}")
    kontrol("egitilebilir = sum r (d + k)", Pl == lora_param_hesap(list(boy.values()), 8))
    print(f"ders GPT'si r = 8: eğitilebilir {Pl:,} / toplam {toplam(m):,} = %{100 * Pl / toplam(m):.2f}")
    del m

    # 3. Qwen2.5-0.5B ve 7B sınıfı: formül ile
    q = QWEN
    qb = [(q["d"], q["d"]), (q["kv"], q["d"]), (q["kv"], q["d"]), (q["d"], q["d"]),
          (q["ff"], q["d"]), (q["ff"], q["d"]), (q["d"], q["ff"])] * q["L"]
    GiB = 2**30
    print(f"\n{'model':<28}{'r':>4}{'eğitilebilir':>16}{'oran':>9}{'tam 16 B':>12}{'LoRA, fp32 taban':>18}{'LoRA, bf16 taban':>18}")
    satirlar = []
    for ad, P_, boyutlar, rs in (
            ("Qwen2.5-0.5B (7 matris)", q["P"], qb, (8, 16, 64)),
            ("7B sınıfı, yalnız q ve v", 7_000_000_000, [(4096, 4096)] * 2 * 32, (4, 8, 16))):
        for r in rs:
            pl = lora_param_hesap(boyutlar, r)
            tam = P_ * 16 / GiB
            fp32 = (P_ * 4 + pl * 16) / GiB
            bf16 = (P_ * 2 + pl * 16) / GiB
            print(f"{ad:<28}{r:>4}{pl:>16,}{100 * pl / P_:>8.3f}%{tam:>9.2f} GiB{fp32:>15.2f} GiB{bf16:>15.2f} GiB")
            satirlar.append((ad, r, pl, tam, fp32, bf16))
    kontrol("Qwen2.5-0.5B r = 16, 7 matris: 8 798 208 parametre (Ders 0018 B bölümü ile aynı)", lora_param_hesap(qb, 16) == 8_798_208)
    print("(etkinleştirmeler ve geçici tamponlar bu sayılara girmez)")

    # 4. Ölçüm: ders GPT'sinde bir eğitim adımının tepe belleği, tam ve LoRA
    tok = s18.tokenizer_kur()
    egit_l, _ = s18.veri_kur(tok)
    egit = s18.ornekleri_kodla(tok, egit_l)
    x, y = s18.toplu(egit, range(16))
    print("\nölçüm (ders GPT'si, B = 16, bir AdamW adımı; MiB):")
    sonuc = {}
    for ad, r in (("tam ince ayar", None), ("LoRA r = 8", 8)):
        m = s18.sft_modeli(tok)
        if r:
            lora_uygula(m, HEDEFLER, r=r, alpha=16)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        taban = torch.cuda.memory_allocated()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4, fused=True)
        for _ in range(2):
            with torch.autocast(AYGIT, dtype=torch.bfloat16):
                _, kayip = m(x, y)
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
        torch.cuda.synchronize()
        tepe = torch.cuda.max_memory_allocated()
        durum = sum(t.numel() * t.element_size() for st in opt.state.values() for k, t in st.items() if k in ("exp_avg", "exp_avg_sq"))
        grad = sum(p.grad.numel() * p.grad.element_size() for p in m.parameters() if p.grad is not None)
        agirlik = sum(p.numel() * p.element_size() for p in m.parameters())
        print(f"  {ad:<14} ağırlık {agirlik / 2**20:7.1f} | gradyan {grad / 2**20:7.1f} | m ve v {durum / 2**20:7.1f} | tepe {tepe / 2**20:7.1f}")
        sonuc[ad] = dict(agirlik=agirlik, grad=grad, durum=durum, tepe=tepe)
        del m, opt
    tam, lo = sonuc["tam ince ayar"], sonuc["LoRA r = 8"]
    kontrol("LoRA'da m ve v, eğitilebilir parametre başına 8 bayt", lo["durum"] == 8 * Pl)
    kontrol("LoRA'da gradyan, eğitilebilir parametre başına 4 bayt", lo["grad"] == 4 * Pl)
    print(f"  tepe bellek oranı LoRA / tam = {lo['tepe'] / tam['tepe']:.2f} (ağırlıklar donuk ama etkinleştirmeler kalır)")
    torch.cuda.empty_cache()
    return satirlar


# ================================================================ A4. Birleştirme ve gecikme
def a_gecikme():
    baslik("A4. Çıkarım: birleştirilmemiş ve birleştirilmiş katman gecikmesi (bf16, d = k = 4096, r = 16)")
    torch.manual_seed(0)
    d = 4096
    taban = nn.Linear(d, d, bias=False).to(AYGIT, torch.bfloat16)
    lo = LoRALinear(nn.Linear(d, d, bias=False).to(AYGIT, torch.bfloat16), 16, 32)
    lo.taban.weight.data.copy_(taban.weight.data)
    with torch.no_grad():
        lo.B.copy_(0.02 * torch.randn_like(lo.B))
    lo.A.data, lo.B.data = lo.A.data.to(torch.bfloat16), lo.B.data.to(torch.bfloat16)   # dağıtımda A, B de bf16
    birl = nn.Linear(d, d, bias=False).to(AYGIT, torch.bfloat16)
    birl.weight.data.copy_(taban.weight.data + lo.delta().to(torch.bfloat16))

    def olc(f, x, n=200):
        """5 turun en küçüğü (GPU başka işlerle paylaşılıyor); mikrosaniye."""
        en_kucuk = float("inf")
        with torch.no_grad():
            for _ in range(20):
                f(x)
            for _ in range(5):
                torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(n):
                    f(x)
                b.record()
                torch.cuda.synchronize()
                en_kucuk = min(en_kucuk, a.elapsed_time(b) / n * 1000)
        return en_kucuk

    print(f"{'girdi':<22}{'taban':>10}{'birleştirilmemiş':>20}{'birleştirilmiş':>18}{'ek (birl.siz)':>16}")
    for ad, shp in (("1 token (çözme)", (1, 1, d)), ("8 x 1", (8, 1, d)), ("1 x 512 (ön doldurma)", (1, 512, d)), ("8 x 512", (8, 512, d))):
        x = torch.randn(shp, device=AYGIT, dtype=torch.bfloat16)
        t0, t1, t2 = olc(taban, x), olc(lo, x), olc(birl, x)
        print(f"{ad:<22}{t0:>8.1f} µs{t1:>17.1f} µs{t2:>15.1f} µs{100 * (t1 / t0 - 1):>13.0f} %")
    x = torch.randn(1, 4, d, device=AYGIT, dtype=torch.float32)
    lo32 = LoRALinear(nn.Linear(d, d, bias=False).to(AYGIT), 16, 32)
    with torch.no_grad():
        lo32.B.copy_(0.02 * torch.randn_like(lo32.B))
        a = lo32(x)
        lo32.birlestir()
        b = lo32(x)
    print(f"float32 birleştirme farkı (aynı katman) {(a - b).abs().max().item():.2e}")
    kontrol("float32'de birleştirilmiş ve birleştirilmemiş çıktı aynı (< 1e-4)", (a - b).abs().max().item() < 1e-4)
    print("birleştirilmiş katman taban katmanla aynı şekil ve aynı işlem: ek gecikme tanımı gereği 0")


# ================================================================ B3 (devam). Adaptör değiş tokuşu
def a_degistokus(adaptor1, adaptor2):
    baslik("B3 (devam). Çoklu adaptör: W0 + dW1 -> W0 + dW2 değiş tokuşu, tek matris ve yuvarlama")
    # adaptör: {ad: (A, B, s)}; tek matris üzerinde sayısal deney
    ad = next(iter(adaptor1))
    A1, B1, s1 = adaptor1[ad]
    A2, B2, s2 = adaptor2[ad]
    d1, d2 = (s1 * (B1 @ A1)).to(AYGIT), (s2 * (B2 @ A2)).to(AYGIT)
    print(f"matris {ad}: {tuple(d1.shape)}; ||dW1||_F = {d1.norm():.4f}, ||dW2||_F = {d2.norm():.4f}, ||dW1 - dW2||_F = {(d1 - d2).norm():.4f}")
    gen = torch.Generator().manual_seed(0)
    W0 = (0.05 * torch.randn(d1.shape, generator=gen)).to(AYGIT)
    for dt in (torch.float32, torch.bfloat16):
        ideal1 = W0.to(dt) + d1.to(dt)
        W = ideal1.clone()
        for _ in range(100):
            W = W - d1.to(dt) + d2.to(dt)                                   # 1 -> 2
            W = W - d2.to(dt) + d1.to(dt)                                   # 2 -> 1
        sapma = (W.float() - ideal1.float()).abs().max().item()
        print(f"  {str(dt):<16} 100 gidiş-dönüşten sonra W - (W0 + dW1) en büyük sapma {sapma:.2e} (|W0|_max = {W0.abs().max().item():.3f})")
    W = (W0 + d1) - d1 + d2
    fark = (W - (W0 + d2)).abs().max().item()
    print(f"  float32 tek değiş tokuş: W0 + dW1 - dW1 + dW2 ile W0 + dW2 farkı {fark:.2e}")
    kontrol("float32'de tek değiş tokuş farkı < 1e-6", fark < 1e-6)


# ================================================================ B2 (devam). SVD ve Eckart-Young
def a_svd(m_taban, m_tam, m_lora, sar):
    baslik("B2 (devam). Öğrenilen dW'nin tekil değerleri ve Eckart-Young")
    tum = {}
    for ad, p in m_tam.named_parameters():
        if p.dim() == 2 and any(ad.endswith(h + ".weight") for h in HEDEFLER):
            tum[ad] = (p.detach().float().cpu() - m_taban.state_dict()[ad].float().cpu()).double()
    print(f"tam ince ayar dW matrisi sayısı {len(tum)}")
    rs = (1, 2, 4, 8, 16, 32)
    gen = torch.Generator().manual_seed(0)
    enerji, enerji_rast, ozel = {r: [] for r in rs}, {r: [] for r in rs}, {}
    for ad, dW in tum.items():
        sv = torch.linalg.svdvals(dW)
        e = (sv ** 2).cumsum(0) / (sv ** 2).sum()
        R = torch.randn(dW.shape, generator=gen, dtype=torch.float64)
        sr = torch.linalg.svdvals(R)
        er = (sr ** 2).cumsum(0) / (sr ** 2).sum()
        for r in rs:
            enerji[r].append(e[r - 1].item())
            enerji_rast[r].append(er[r - 1].item())
        ozel[ad] = (sv, sr)
    print(f"{'r':>4}{'dW enerji oranı (30 matris ort.)':>36}{'en az':>8}{'rastgele Gauss, aynı şekil':>30}")
    for r in rs:
        print(f"{r:>4}{np.mean(enerji[r]):>36.3f}{np.min(enerji[r]):>8.3f}{np.mean(enerji_rast[r]):>30.3f}")
    # Eckart-Young kimliği: ||dW - dW_r||_F^2 = sum_{i>r} sigma_i^2
    ad0 = "bloklar.2.ffn.W1.weight"
    dW = tum[ad0]
    U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
    print(f"\nEckart-Young denetimi, {ad0} {tuple(dW.shape)}:")
    print(f"{'r':>4}{'||dW - dW_r||_F^2':>22}{'sum_(i>r) sigma_i^2':>24}{'||dW - dW_r||_2':>20}{'sigma_(r+1)':>14}")
    tamam = True
    for r in (1, 4, 8, 16):
        dWr = (U[:, :r] * S[:r]) @ Vh[:r]
        f2 = ((dW - dWr) ** 2).sum().item()
        k2 = (S[r:] ** 2).sum().item()
        sp = torch.linalg.matrix_norm(dW - dWr, ord=2).item()
        print(f"{r:>4}{f2:>22.6f}{k2:>24.6f}{sp:>20.6f}{S[r].item():>14.6f}")
        tamam &= abs(f2 - k2) < 1e-9 * (1 + k2) and abs(sp - S[r].item()) < 1e-9
    kontrol("||dW - dW_r||_F^2 = sum_(i>r) sigma_i^2 ve ||dW - dW_r||_2 = sigma_(r+1)", tamam)
    # rastgele rank-r rakibi daha kötü mü (r = 8, 200 deneme)
    r = 8
    en_iyi = (S[r:] ** 2).sum().item()
    kotu = 0
    for _ in range(200):
        Pq, _ = torch.linalg.qr(torch.randn(dW.shape[0], r, generator=gen, dtype=torch.float64))
        hata = ((dW - Pq @ (Pq.T @ dW)) ** 2).sum().item()          # rastgele r boyutlu sütun uzayına izdüşüm
        kotu += hata >= en_iyi
    kontrol("200 rastgele rank-8 izdüşüm SVD kesmesinden kötü ya da eşit", kotu == 200)
    # kesilmiş dW ile tam model
    print("\nöğrenilen dW'yi rank r'ye keserek modele geri koy (bütün 30 matris), sınama cevap kaybı:")
    return tum, ozel, enerji, enerji_rast


def kes_degerlendir(m_tam, m_taban, tum, r, tok, test, dogr):
    """30 hedef matriste dW rank r'ye kesilir (r=None: kesme yok); gömme ve norm tam ince ayardaki gibi kalır."""
    m = s18.sft_modeli(tok)
    sd = {k: v.clone() for k, v in m_tam.state_dict().items()}
    taban = m_taban.state_dict()
    for ad, dW in tum.items():
        if r is None:
            dWr = dW
        else:
            U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
            dWr = (U[:, :r] * S[:r]) @ Vh[:r]
        sd[ad] = taban[ad] + dWr.float().to(AYGIT)
    m.load_state_dict(sd)
    rr = s18.degerlendir(m, tok, test, dogr)
    del m
    return rr


# ================================================================ A5. DoRA ilklendirme
class DoRALinear(nn.Module):
    """W' = m * (W0 + s B A) / ||W0 + s B A||_satır; çıktı y = x W'^T. m, taban satır normlarıyla başlar."""

    def __init__(self, taban, r, alpha):
        super().__init__()
        self.lora = LoRALinear(taban, r, alpha)
        self.m = nn.Parameter(taban.weight.detach().norm(dim=1).clone())

    def forward(self, x):
        W = self.lora.taban.weight + self.lora.delta()
        return F.linear(x, self.m[:, None] * W / W.norm(dim=1, keepdim=True))


def a_dora():
    baslik("A5. DoRA fikri: büyüklük ve yön ayrımı (ilklendirme ve gradyan denetimi)")
    torch.manual_seed(0)
    d, k = 6, 5
    lin = nn.Linear(k, d, bias=False).double()
    x = torch.randn(4, k, dtype=torch.float64)
    do = DoRALinear(lin, 2, 4).double()
    y0 = lin(x)
    y1 = do(x)
    print(f"başlangıçta ||DoRA(x) - W0 x||_max = {(y0 - y1).abs().max().item():.1e}")
    kontrol("DoRA ilklendirmesi modeli değiştirmez", (y0 - y1).abs().max().item() < 1e-12)
    W = lin.weight.detach()
    m = W.norm(dim=1)
    print(f"ayrışma: W = m * (W / ||W||): fark {(W - m[:, None] * W / W.norm(dim=1, keepdim=True)).abs().max().item():.1e}")
    do(x).pow(2).sum().backward()
    print(f"dL/dm var mı: {do.m.grad is not None}; dL/dA = {do.lora.A.grad.abs().sum().item():.2e}; dL/dB = {do.lora.B.grad.abs().sum().item():.2e}")
    kontrol("B = 0 iken m ve B gradyan alır", do.m.grad.abs().sum() > 0 and do.lora.B.grad.abs().sum() > 0)
    with torch.no_grad():
        do.lora.B += 0.3
    W2 = do.lora.taban.weight + do.lora.delta()
    Wd = do.m[:, None] * W2 / W2.norm(dim=1, keepdim=True)
    print(f"B değişince satır normları: önce {m.norm():.4f} -> sonra {Wd.norm(dim=1).norm():.4f}; "
          f"m değişmediği için satır normu m'de kalır: fark {(Wd.norm(dim=1) - m).abs().max().item():.1e}")
    kontrol("DoRA'da satır normu yalnız m ile belirlenir (B'den bağımsız)", (Wd.norm(dim=1) - m).abs().max().item() < 1e-12)


# ================================================================ A6. Ölçek kuralı (alpha/r ve alpha/sqrt(r))
def a_olcek():
    baslik("A6. Ölçek kuralı: alpha/r ve alpha/sqrt(r), r büyürken ilk adımın kayıp düşüşü")
    torch.manual_seed(0)
    d = k = 512
    N = 128
    dt = torch.float64
    W0 = torch.randn(d, k, dtype=dt) / math.sqrt(k)
    X = torch.randn(N, k, dtype=dt)
    T = torch.randn(N, d, dtype=dt)
    alpha, eta = 16.0, 1e-4
    rs = (1, 4, 16, 64, 256)
    tohumlar = range(10)
    print(f"d = k = {d}, N = {N}, alpha = {alpha}, eta = {eta}; B = 0'dan tek adım; 10 A örneğinin ortalaması")
    print("ilk adımın kayıp düşüşü L(0) - L(1), L = ||Y - T||_F^2 / (2N); r = 1 değerine bölünmüş oran:")
    print(f"{'r':>5}{'SGD a/r':>16}{'SGD a/sqrt(r)':>18}{'Adam a/r':>16}{'Adam a/sqrt(r)':>18}{'|A_j|^2':>10}")
    sonuc = {}
    for r in rs:
        satir = []
        for opt_ad in ("sgd", "adam"):
            for kural in ("r", "sqrt"):
                v = []
                for ts in tohumlar:
                    gen = torch.Generator().manual_seed(1000 * r + ts)
                    bound = 1 / math.sqrt(k)                    # kaiming_uniform(a = sqrt(5)): U(-1/sqrt(k), 1/sqrt(k))
                    A = (2 * torch.rand(r, k, generator=gen, dtype=dt) - 1) * bound
                    s = alpha / r if kural == "r" else alpha / math.sqrt(r)
                    Y = X @ W0.T                                # B = 0
                    G = (Y - T).T @ X / N                       # dL/dW
                    dB = s * G @ A.T
                    B1 = -eta * dB if opt_ad == "sgd" else -eta * torch.sign(dB)
                    Y1 = X @ (W0 + s * B1 @ A).T
                    v.append(0.5 * (((Y - T) ** 2).sum() - ((Y1 - T) ** 2).sum()).item() / N)
                satir.append(float(np.mean(v)))
        sonuc[r] = satir
        sonuc[r].append((A ** 2).sum(1).mean().item())
    for r in rs:
        o = [sonuc[r][j] / sonuc[1][j] for j in range(4)]
        print(f"{r:>5}{sonuc[r][0]:>9.2e} ({o[0]:6.3f}){sonuc[r][1]:>9.2e} ({o[1]:6.3f}){sonuc[r][2]:>9.2e} ({o[2]:6.3f}){sonuc[r][3]:>9.2e} ({o[3]:6.3f}){sonuc[r][4]:>10.4f}")
    o_sgd_r = sonuc[256][0] / sonuc[1][0]
    o_sgd_s = sonuc[256][1] / sonuc[1][1]
    o_ad_r = sonuc[256][2] / sonuc[1][2]
    o_ad_s = sonuc[256][3] / sonuc[1][3]
    print(f"r = 256 / r = 1: SGD a/r {o_sgd_r:.4f} (kuram 1/256 = {1 / 256:.4f}); SGD a/sqrt(r) {o_sgd_s:.3f} (kuram 1); "
          f"Adam a/r {o_ad_r:.3f} (kuram 1); Adam a/sqrt(r) {o_ad_s:.2f} (kuram sqrt(256) = 16)")
    kontrol("SGD: a/sqrt(r) ilk adım kayıp düşüşünü r'den bağımsız tutar (oran 0,8-1,25)", 0.8 < o_sgd_s < 1.25)
    kontrol("SGD: a/r düşüşü 1/r ile küçültür (oran < 0,01)", o_sgd_r < 0.01)
    kontrol("Adam: a/r düşüşü r'den bağımsız tutar (oran 0,8-1,25)", 0.8 < o_ad_r < 1.25)
    kontrol("Adam: a/sqrt(r) düşüşü büyütür (oran > 8)", o_ad_s > 8)
    return rs, sonuc


# ================================================================ B. SFT deneyleri
def lora_sft(tok, egit, test, dogr, r, alpha, lr, rslora=False, adim=500, hedef=HEDEFLER, tohum=0, egit_alt=None):
    torch.manual_seed(tohum)
    m = s18.sft_modeli(tok)
    sar = lora_uygula(m, hedef, r, alpha, rslora)
    t0 = time.time()
    kayit = s18.sft_egit(m, egit_alt or egit, adim, lr=lr, tohum=tohum)
    sure = time.time() - t0
    rr = s18.degerlendir(m, tok, test, dogr)
    rr.update(kayit=kayit, sure=sure, egitilebilir=egitilebilir(m), toplam=toplam(m))
    return m, sar, rr


def ozet_lora(ad, r_):
    print(f"{ad:<34s} toplama {r_['topla']:.2f} | tekrar {r_['tekrar']:.2f} | durdu {r_['durdu']:.2f} | "
          f"sınama cevap kaybı {r_['cevap_kaybi']:.3f} | Shakespeare doğrulama kaybı {r_['shak']:.4f}")


def b_deneyler():
    baslik("B1. SFT'yi LoRA ile tekrarla (Ders 0018 düzeni: 500 adım, B = 16, maskeli kayıp)")
    tok = s18.tokenizer_kur()
    egit_l, test_l = s18.veri_kur(tok)
    egit, test = s18.ornekleri_kodla(tok, egit_l), s18.ornekleri_kodla(tok, test_l)
    dogr = np.memmap(CIKTI / "0008_dogrulama.bin", dtype=np.uint16, mode="r")
    sonuc = {}
    t0 = time.time()
    m0 = s18.sft_modeli(tok)
    sonuc["taban"] = s18.degerlendir(m0, tok, test, dogr)
    ozet_lora("SFT öncesi (taban)", sonuc["taban"])

    torch.manual_seed(0)
    m_tam = s18.sft_modeli(tok)
    kayit = s18.sft_egit(m_tam, egit, 500, lr=3e-4)
    sonuc["tam"] = s18.degerlendir(m_tam, tok, test, dogr)
    sonuc["tam"]["kayit"] = kayit
    ozet_lora("tam ince ayar (lr 3e-4)", sonuc["tam"])
    print(f"  (Ders 0018 çıktısındaki aynı satır: toplama 0.00 | tekrar 0.88 | sınama cevap kaybı 0.487)")

    print("\n--- öğrenme oranı taraması (LoRA r = 8, alpha = 16, ölçek 2) ---")
    lrler = [3e-4, 1e-3, 3e-3, 1e-2]
    lr_sonuc = {}
    for lr in lrler:
        m, _, rr = lora_sft(tok, egit, test, dogr, 8, 16, lr)
        ozet_lora(f"LoRA r=8 lr {lr:.0e}", rr)
        lr_sonuc[lr] = rr
        del m
    en_iyi_lr = min(lrler, key=lambda l: lr_sonuc[l]["cevap_kaybi"])
    print(f"en düşük sınama cevap kaybı: lr {en_iyi_lr:.0e}")

    print(f"\n--- rank taraması (lr {en_iyi_lr:.0e}, alpha = 16 sabit, ölçek alpha/r) ---")
    rank_sonuc = {}
    ranklar = [1, 2, 4, 8, 16, 32, 64]
    ana = None
    for r in ranklar:
        if r == 8:
            m, sar, rr = lora_sft(tok, egit, test, dogr, 8, 16, en_iyi_lr)
        else:
            m, sar, rr = lora_sft(tok, egit, test, dogr, r, 16, en_iyi_lr)
        rank_sonuc[r] = rr
        ozet_lora(f"LoRA r={r}", rr)
        print(f"{'':<34s} eğitilebilir {rr['egitilebilir']:,} / {rr['toplam']:,} = %{100 * rr['egitilebilir'] / rr['toplam']:.2f}; eğitim {rr['sure']:.1f} sn")
        if r == 8:
            ana = (m, sar)
        else:
            del m

    print(f"\n--- ölçek kuralı: alpha/r ve alpha/sqrt(r) (lr {en_iyi_lr:.0e}, alpha = 16) ---")
    olcek_sonuc = {}
    for r in (1, 4, 16, 64):
        for ad, rs_ in (("a/r", False), ("a/sqrt(r)", True)):
            if ad == "a/r":
                rr = rank_sonuc[r]
            else:
                m, _, rr = lora_sft(tok, egit, test, dogr, r, 16, en_iyi_lr, rslora=True)
                del m
            olcek_sonuc[(r, ad)] = rr
            print(f"r = {r:<3d} ölçek {ad:<10s} s = {16 / r if ad == 'a/r' else 16 / math.sqrt(r):6.3f} | tekrar {rr['tekrar']:.2f} | sınama cevap kaybı {rr['cevap_kaybi']:.3f} | Shakespeare {rr['shak']:.4f}")
    print(f"toplam süre (B): {time.time() - t0:.0f} sn")
    return dict(tok=tok, egit=egit, test=test, dogr=dogr, m0=m0, m_tam=m_tam, ana=ana, sonuc=sonuc,
                lr_sonuc=lr_sonuc, rank_sonuc=rank_sonuc, olcek_sonuc=olcek_sonuc, lr=en_iyi_lr)


def b_sonrasi(D):
    """Ana LoRA modeli: dW rankı, SVD, kesme deneyi, adaptör boyutu ve değiş tokuş."""
    tok, egit, test, dogr = D["tok"], D["egit"], D["test"], D["dogr"]
    m_lora, sar = D["ana"]
    baslik("B2. Öğrenilen dW'nin rankı, SVD ve adaptör dosyası")
    # LoRA dW'si tam rank r mi
    rk = []
    for ad, l in sar.items():
        sv = torch.linalg.svdvals(l.olcek * (l.B.detach().double() @ l.A.detach().double()))
        rk.append(int((sv > 1e-9 * sv[0]).sum().item()))
    print(f"LoRA dW rankları (30 matris): en az {min(rk)}, en çok {max(rk)} (r = 8)")
    kontrol("her LoRA dW'nin rankı en çok 8", max(rk) <= 8)
    # adaptör dosyası
    GECICI.mkdir(exist_ok=True)
    ad_dosya = GECICI / "0019_adaptor.pt"
    tam_dosya = GECICI / "0019_tam.pt"
    torch.save({k: (l.A.detach().cpu(), l.B.detach().cpu()) for k, l in sar.items()}, ad_dosya)
    torch.save(D["m_tam"].state_dict(), tam_dosya)
    print(f"adaptör dosyası {ad_dosya.stat().st_size / 2**20:.2f} MiB; tam model {tam_dosya.stat().st_size / 2**20:.2f} MiB; oran {tam_dosya.stat().st_size / ad_dosya.stat().st_size:.1f}")
    ad_dosya.unlink()
    tam_dosya.unlink()

    # SVD
    m0 = D["m0"]
    tum, ozel, enerji, enerji_rast = a_svd(m0, D["m_tam"], m_lora, sar)
    rr_tam = D["sonuc"]["tam"]
    print(f"{'r':>6}{'sınama cevap kaybı':>22}{'tekrar':>9}{'Shakespeare':>14}")
    kes = {}
    for r in (1, 2, 4, 8, 16, 32, 64, None):
        rr = kes_degerlendir(D["m_tam"], m0, tum, r, tok, test, dogr)
        kes[r] = rr
        print(f"{'tam' if r is None else r:>6}{rr['cevap_kaybi']:>22.3f}{rr['tekrar']:>9.2f}{rr['shak']:>14.4f}")
    kontrol("kesmesiz (tam dW) sonuç tam ince ayar ile aynı (cevap kaybı farkı < 1e-3)", abs(kes[None]["cevap_kaybi"] - rr_tam["cevap_kaybi"]) < 1e-3)

    # adaptör değiş tokuşu: 2. adaptör yalnız tekrar örneklerinde
    baslik("B3. İkinci adaptör (yalnız 'tekrar' örnekleri) ve değiş tokuş")
    tekrar = [o for o in egit if o["tur"] == "tekrar"]
    m2, sar2, rr2 = lora_sft(tok, egit, test, dogr, 8, 16, D["lr"], adim=300, tohum=1, egit_alt=tekrar)
    ozet_lora("adaptör 2 (tekrar, 300 adım)", rr2)
    ozet_lora("adaptör 1 (hepsi, 500 adım)", D["rank_sonuc"][8])
    ad = "bloklar.0.ffn.W1"
    a1 = {ad: (sar[ad].A.detach().cpu(), sar[ad].B.detach().cpu(), sar[ad].olcek)}
    a2 = {ad: (sar2[ad].A.detach().cpu(), sar2[ad].B.detach().cpu(), sar2[ad].olcek)}
    a_degistokus(a1, a2)
    # tüm model düzeyinde: adaptör 1 birleştir -> ayır -> adaptör 2 yerleştir ve birleştir
    m_lora.eval()
    m2.eval()
    xx, _ = s18.toplu(egit, range(32))
    with torch.no_grad():
        ref1 = m_lora(xx).float()
        ref2 = m2(xx).float()
        for l in sar.values():
            l.birlestir()
        b1 = m_lora(xx).float()
        for k_, l in sar.items():
            l.ayir()
            l.A.copy_(sar2[k_].A)
            l.B.copy_(sar2[k_].B)
            l.birlestir()
        b2 = m_lora(xx).float()
    print(f"adaptör 1: birleştirilmiş - ayrı logit farkı {(b1 - ref1).abs().max().item():.2e}")
    print(f"iki adaptörün çıktısı birbirinden farklı: ||ref1 - ref2||_max = {(ref1 - ref2).abs().max().item():.2f}")
    print(f"adaptör 1 birleştir -> ayır -> adaptör 2 birleştir: logit farkı (adaptör 2 ayrı model ile) {(b2 - ref2).abs().max().item():.2e}")
    kontrol("değiş tokuş sonrası model, adaptör 2'nin kendi modeliyle aynı (< 1e-3)", (b2 - ref2).abs().max().item() < 1e-3)
    del m2
    return tum, ozel, enerji, enerji_rast, kes, rr2


# ================================================================ C. Qwen ve PEFT
def c_peft():
    baslik("C. Qwen2.5-0.5B-Instruct: kendi LoRALinear'ımız ile PEFT sayısal karşılaştırması")
    import peft
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"transformers {transformers.__version__}, peft {peft.__version__}")
    ad = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(ad)
    ids = tok("LoRA adaptörü ağırlığa birleştirilir; the quick brown fox jumps over the lazy dog.", return_tensors="pt")["input_ids"].to(AYGIT)
    HED = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    print(f"istem {ids.shape[1]} token")

    def taban():
        return AutoModelForCausalLM.from_pretrained(ad, dtype=torch.float32).to(AYGIT).eval()

    # PEFT
    base = taban()
    with torch.no_grad():
        l_taban = base(ids).logits.float().clone()
    cfg = LoraConfig(r=16, lora_alpha=32, target_modules=HED, lora_dropout=0.0, init_lora_weights=True)
    pm = get_peft_model(base, cfg).eval()
    n_tr, n_top = pm.get_nb_trainable_parameters()
    print(f"PEFT eğitilebilir parametre {n_tr:,} / {n_top:,} = %{100 * n_tr / n_top:.2f}")
    kontrol("PEFT parametre sayısı = sum r (d + k) = 8 798 208", n_tr == 8_798_208)
    with torch.no_grad():
        l0 = pm(ids).logits.float()
    print(f"başlangıç (B = 0): ||PEFT - taban||_max = {(l0 - l_taban).abs().max().item():.2e}")
    kontrol("PEFT'te B = 0 iken çıktı tabanla aynı", (l0 - l_taban).abs().max().item() == 0)
    gen = torch.Generator().manual_seed(0)
    ab = {}
    with torch.no_grad():
        for n, mod in pm.named_modules():
            if hasattr(mod, "lora_B") and "default" in getattr(mod, "lora_B", {}):
                mod.lora_B["default"].weight.copy_(0.02 * torch.randn(mod.lora_B["default"].weight.shape, generator=gen).to(AYGIT))
                key = n.replace("base_model.model.", "", 1)
                ab[key] = (mod.lora_A["default"].weight.detach().clone(), mod.lora_B["default"].weight.detach().clone(), mod.scaling["default"])
        l_peft = pm(ids).logits.float().clone()
        merged = pm.merge_and_unload()
        l_peft_birlesik = merged(ids).logits.float().clone()
    print(f"adaptör sayısı {len(ab)}; PEFT ölçek (alpha/r) = {next(iter(ab.values()))[2]}")
    print(f"PEFT adaptörlü ve PEFT birleştirilmiş logit farkı {(l_peft - l_peft_birlesik).abs().max().item():.2e} (logit ölçeği {l_peft.abs().max().item():.1f})")
    del pm, merged, base
    torch.cuda.empty_cache()

    # Kendi katmanımız, aynı A ve B
    base2 = taban()
    sar = lora_uygula(base2, set(HED), 16, 32)
    with torch.no_grad():
        for k_, l in sar.items():
            A, B, sc = ab[k_]
            l.A.copy_(A)
            l.B.copy_(B)
        l_ben = base2(ids).logits.float()
    f1 = (l_ben - l_peft).abs().max().item()
    print(f"bizim LoRALinear ve PEFT logit farkı {f1:.2e}")
    kontrol("bizim katman = PEFT (logit farkı < 1e-3, fp32 TF32 kapalı)", f1 < 1e-3)
    with torch.no_grad():
        for l in sar.values():
            l.birlestir()
        l_ben_b = base2(ids).logits.float()
    f2 = (l_ben_b - l_peft_birlesik).abs().max().item()
    print(f"bizim birleştirilmiş ve PEFT birleştirilmiş logit farkı {f2:.2e}")
    kontrol("birleştirilmiş modeller aynı (< 1e-3)", f2 < 1e-3)
    ols = {k_: l.olcek for k_, l in sar.items()}
    print(f"ölçek: bizim {next(iter(ols.values()))}; en büyük sapma {max(abs(ols[k_] - ab[k_][2]) for k_ in ols):.1e}")
    del base2, sar
    torch.cuda.empty_cache()

    # rsLoRA ve DoRA ölçeği: küçük oyuncak modülde
    class Oyun(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(64, 48, bias=False)

        def forward(self, x):
            return self.fc(x)

    print("\nrsLoRA ve ölçek: PEFT use_rslora ile bizim rslora=True")
    for r in (4, 16, 64):
        torch.manual_seed(0)
        om = Oyun()
        pm2 = get_peft_model(om, LoraConfig(r=r, lora_alpha=16, target_modules=["fc"], use_rslora=True, init_lora_weights=True))
        sc = pm2.base_model.model.fc.scaling["default"]
        bizim = LoRALinear(nn.Linear(64, 48, bias=False), r, 16, rslora=True).olcek
        print(f"  r = {r:<3d} PEFT ölçek {sc:.6f}; bizim {bizim:.6f}; alpha/sqrt(r) = {16 / math.sqrt(r):.6f}")
        kontrol(f"rsLoRA ölçeği r = {r}", abs(sc - bizim) < 1e-12)
    del om


def c_bellek():
    """0.5B'de LoRA eğitim adımı: tepe bellek (bf16 taban). Önceki karşılaştırmanın artıkları temizlenir."""
    import gc
    from transformers import AutoModelForCausalLM
    HED = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    ad = "Qwen/Qwen2.5-0.5B-Instruct"
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sifir = torch.cuda.memory_allocated()
    print(f"\nQwen2.5-0.5B bf16 taban + LoRA r = 16 (fp32 A, B): 3 eğitim adımı, B = 4, T = 128; başlangıç belleği {sifir / 2**20:.1f} MiB")
    mq = AutoModelForCausalLM.from_pretrained(ad, dtype=torch.bfloat16).to(AYGIT)
    lora_uygula(mq, set(HED), 16, 32)
    agirlik_b = torch.cuda.memory_allocated() - sifir
    opt = torch.optim.AdamW([p for p in mq.parameters() if p.requires_grad], lr=1e-4, fused=True)
    gen = torch.Generator().manual_seed(0)
    x = torch.randint(0, 50000, (4, 128), generator=gen).to(AYGIT)
    mq.train()
    for _ in range(3):
        kayip = mq(input_ids=x, labels=x).loss
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        opt.step()
    torch.cuda.synchronize()
    tepe = (torch.cuda.max_memory_allocated() - sifir) / 2**30
    print(f"  yüklenen ağırlıklar {agirlik_b / 2**30:.2f} GiB; eğitim adımı tepe belleği {tepe:.2f} GiB (formül: ağırlık + 16 B x 8,8M = 1,05 GiB + etkinleştirmeler)")
    kontrol("tepe bellek 6 GiB altında", tepe < 6)
    del mq, opt
    torch.cuda.empty_cache()


def c_qwen():
    c_peft()
    c_bellek()


# ================================================================ Şekiller
def ciz(satir_ol, olcek_rs, olcek_sonuc, D, svd):
    tum, ozel, enerji, enerji_rast, kes, rr2 = svd
    # 1. tekil değerler
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for ad, c in (("bloklar.2.ffn.W1.weight", "C0"), ("bloklar.3.attn.W_o.weight", "C1"), ("bloklar.1.attn.W_qkv.weight", "C2")):
        sv, sr = ozel[ad]
        ax[0].semilogy(np.arange(1, 65), sv[:64].numpy() / sv[0].item(), c, label=ad.replace("bloklar.", "blok ").replace(".weight", ""))
        ax[0].semilogy(np.arange(1, 65), sr[:64].numpy() / sr[0].item(), c, ls=":", alpha=0.6)
    ax[0].set_xlabel("sıra i"); ax[0].set_ylabel("sigma_i / sigma_1"); ax[0].set_title("tam ince ayar dW: tekil değerler (noktalı: Gauss)")
    ax[0].legend(fontsize=7)
    rs = sorted(enerji)
    ax[1].plot(rs, [np.mean(enerji[r]) for r in rs], "o-", label="öğrenilen dW")
    ax[1].plot(rs, [np.mean(enerji_rast[r]) for r in rs], "s--", label="rastgele Gauss")
    ax[1].set_xscale("log", base=2); ax[1].set_xlabel("r"); ax[1].set_ylabel("ilk r tekil değerin enerji oranı"); ax[1].legend()
    ax[1].set_title("enerji: sum_(i<=r) sigma_i^2 / sum sigma_i^2")
    ks = [r for r in kes if r is not None]
    ax[2].plot(ks, [kes[r]["cevap_kaybi"] for r in ks], "o-", label="dW'yi rank r'ye kes")
    ax[2].axhline(kes[None]["cevap_kaybi"], color="k", ls="--", label="tam ince ayar")
    rk = D["rank_sonuc"]
    ax[2].plot(list(rk), [rk[r]["cevap_kaybi"] for r in rk], "^-", label="LoRA (r ile eğitilmiş)")
    ax[2].set_xscale("log", base=2); ax[2].set_yscale("log"); ax[2].set_xlabel("r"); ax[2].set_ylabel("sınama cevap kaybı"); ax[2].legend(fontsize=8)
    ax[2].set_title("kesme ve doğrudan LoRA")
    fig.tight_layout(); fig.savefig(CIKTI / "0019_tekil_degerler.png", dpi=110); plt.close(fig)
    # 2. ölçek kuralı ve rank
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for j, (ad, st) in enumerate((("SGD a/r", "o-"), ("SGD a/sqrt(r)", "s-"), ("Adam a/r", "o--"), ("Adam a/sqrt(r)", "s--"))):
        ax[0].loglog(olcek_rs, [olcek_sonuc[r][j] for r in olcek_rs], st, label=ad)
    ax[0].set_xlabel("r"); ax[0].set_ylabel("ilk adım kayıp düşüşü"); ax[0].legend(); ax[0].set_title("ilk adımın büyüklüğü ve ölçek kuralı")
    ranklar = list(rk)
    ax[1].plot(ranklar, [rk[r]["cevap_kaybi"] for r in ranklar], "o-", label="alpha/r")
    sq = [(r, D["olcek_sonuc"][(r, "a/sqrt(r)")]["cevap_kaybi"]) for r in (1, 4, 16, 64)]
    ax[1].plot([a for a, _ in sq], [b for _, b in sq], "s--", label="alpha/sqrt(r)")
    ax[1].axhline(D["sonuc"]["tam"]["cevap_kaybi"], color="k", ls=":", label="tam ince ayar")
    ax[1].set_xscale("log", base=2); ax[1].set_yscale("log"); ax[1].set_xlabel("r"); ax[1].set_ylabel("sınama cevap kaybı"); ax[1].legend()
    ax[1].set_title("SFT: rank ve ölçek kuralı")
    fig.tight_layout(); fig.savefig(CIKTI / "0019_olcek_rank.png", dpi=110); plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    CIKTI.mkdir(exist_ok=True)
    GECICI.mkdir(exist_ok=True)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parca = sys.argv[1] if len(sys.argv) > 1 else "ABC"
    import peft
    print(f"Python {platform.python_version()}, torch {torch.__version__}, peft {peft.__version__}, aygıt {torch.cuda.get_device_name(0)}")
    if "A" in parca:
        a_elle_ornek()
        a_gradyan_birlestirme()
        satir = a_bellek()
        a_gecikme()
        a_dora()
        olcek_rs, olcek_sonuc = a_olcek()
    if "B" in parca:
        D = b_deneyler()
        svd = b_sonrasi(D)
        if "A" in parca:
            ciz(satir, olcek_rs, olcek_sonuc, D, svd)
    if "C" in parca:
        c_qwen()
    print(f"\ntepe GPU belleği (süreç): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
