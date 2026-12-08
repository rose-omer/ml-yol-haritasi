"""Ders 0011 — Ön eğitimde kararlılık: QK-norm, z-kaybı, soft-capping, çizelgeler, kurtarma.

Çalıştırma (depo kökünden, GPU kapısıyla):
    python araclar\\gpu_calistir.py asama-7\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-7\\kod\\0011_kararlilik.py > asama-7\\kod\\cikti\\0011_cikti.txt
Model: Ders 0008'deki GPT (0008_gpt.GPT); yalnız dikkat katmanı değiştirilir (QK-norm, logit istatistiği).
Veri: Ders 0008'in kaydettiği BPE token dosyaları. Tohum sabit. Çıktı: kod/cikti/0011_cikti.txt, 0011_*.png.
Hızlı deneme: ... 0011_kararlilik.py --hizli
"""
import copy
import math
import platform
import sys
import time
from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
sys.path.insert(0, str(KOD))
g = import_module("0008_gpt")                      # Ders 0008: GPT, batch_al, dogrulama_kaybi, lr_cizelge, optimizer_kur
CIKTI = g.CIKTI
AYGIT = g.AYGIT
T = g.T_BAGLAM
baslik, esik, esit = g.baslik, g.esik, g.esit
Dikkat, RMSNorm, rope = g.d7.Dikkat, g.d7.RMSNorm, g.d7.rope


# ================================================================ model: GPT + QK-norm + istatistik
class KararliDikkat(Dikkat):
    """Ders 0007'nin RoPE'li dikkati; açık softmax (logit'ler görünür) ve isteğe bağlı QK-norm.

    QK-norm (ViT-22B, §2): q ve k, başlık boyutu d_h üzerinde RMSNorm'dan geçer; RoPE bundan sonra gelir.
    Kaydedilen: en büyük dikkat logit'i, ortalama dikkat entropisi, başlık başına en düşük entropi."""

    def __init__(self, d, h, qk_norm=False, T_max=4096):
        super().__init__(d, h, T_max)
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm, self.k_norm = RMSNorm(self.dh), RMSNorm(self.dh)
        self.izle = False
        self.stat = None

    def forward(self, x, ofset=0):
        B, T_, d = x.shape
        q, k, v = self.W_qkv(x).split(d, dim=-1)
        q, k, v = (t.view(B, T_, self.h, self.dh).transpose(1, 2) for t in (q, k, v))     # (B, h, T, dh)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = self.cos[ofset:ofset + T_], self.sin[ofset:ofset + T_]
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        z = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)                                # dikkat logit'leri (B, h, T, T)
        z = z.float().masked_fill(torch.ones(T_, T_, dtype=torch.bool, device=x.device).triu(1), float("-inf"))
        p = z.softmax(-1)
        if self.izle:
            with torch.no_grad():
                en_buyuk = z.amax()
                ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)                        # (B, h, T) nat
                self.stat = (en_buyuk, ent.mean(), ent.mean(dim=(0, 2)).min())
        o = (p.to(v.dtype) @ v).transpose(1, 2).reshape(B, T_, d)
        return self.W_o(o)


def model_kur(qk_norm, tohum=1234):
    """Ders 0008'in GPT'si; dikkat katmanları KararliDikkat. Aynı tohum -> iki sürümün ortak ağırlıkları aynı."""
    m = g.GPT(**g.CFG)
    for b in m.bloklar:
        b.attn = KararliDikkat(g.CFG["d"], g.CFG["h"], qk_norm)
    torch.manual_seed(tohum)
    m.gpt2_ilk()
    return m.to(AYGIT)


def izle_ac(model, acik):
    for b in model.bloklar:
        b.attn.izle = acik


# ================================================================ çizelgeler
def lr_wsd(adim, lr_max, lr_min, warm, toplam, sonum=0.2):
    """Warmup - stable - decay: doğrusal ısınma, sabit plato, son %20'de doğrusal sönüm."""
    if adim < warm:
        return lr_max * (adim + 1) / warm
    ds = int(toplam * (1 - sonum))
    if adim < ds:
        return lr_max
    o = min(1.0, (adim - ds) / max(toplam - ds, 1))
    return lr_max + (lr_min - lr_max) * o


# ================================================================ eğitim koşusu
def kos(ad, qk, zkat, lr, adim, egitim, dogr, B=32, klip=1.0, warm=30, cizelge="kosinus", wd=0.1,
        eps=1e-8, beta2=0.95, tohum_veri=7, kurtar=None, bozuk=None):
    """Tek koşu; her adımda istatistik kaydeder. zkat: z-kaybı katsayısı (0 = yok).
    kurtar: None ya da dict(K=ara, atla=batch sayısı, kat=eşik, en_cok=geri alma sınırı): kayıp ema*kat'ı aşınca
            son kontrol noktasına dön ve sıçramayı başlatan batch'ten itibaren 'atla' batch'i atla.
    bozuk: None ya da (lo, hi): gen'den çekilen lo..hi-1. batch'lerin hedefleri rastgele token (bozuk veri parçası)."""
    torch.manual_seed(0)
    model = model_kur(qk)
    opt, _ = g.optimizer_kur(model, lr, wd, betas=(0.9, beta2))
    for grup in opt.param_groups:
        grup["eps"] = eps
    gen = torch.Generator().manual_seed(tohum_veri)
    gur = torch.Generator().manual_seed(99)                     # bozuk hedefler için
    poz, atlanan = [0], set()                                   # poz[0]: gen'den çekilen batch sayısı

    def al():
        while poz[0] in atlanan:                                # atlanan batch çekilir, kullanılmaz
            g.batch_al(egitim, B, T, gen)
            poz[0] += 1
        x, y = g.batch_al(egitim, B, T, gen)
        n = poz[0]
        poz[0] += 1
        if bozuk and bozuk[0] <= n < bozuk[1]:
            y = torch.randint(0, g.CFG["V"], y.shape, generator=gur).to(AYGIT)
        return x, y, n
    params = [p for p in model.parameters()]
    lr_f = g.lr_cizelge if cizelge == "kosinus" else lr_wsd
    kay = {k: [] for k in ("kayip", "z", "gnorm", "oran", "dmax", "ent", "entmin", "cmax", "lse", "lr")}
    dkayit = []
    izle_ac(model, True)
    nan_adim = None
    ck, olay = None, []
    s = 0
    ema = None
    t0 = time.perf_counter()
    while s < adim:
        if s % 25 == 0 or s == adim - 1:
            izle_ac(model, False)
            dkayit.append((s, g.dogrulama_kaybi(model, dogr, T)))
            izle_ac(model, True)
        if kurtar and s % kurtar["K"] == 0 and (ck is None or s > ck[0]):
            ck = (s, copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()), gen.get_state(), ema, poz[0])
        lr_s = lr_f(s, lr, lr / 10, warm, adim)
        for grup in opt.param_groups:
            grup["lr"] = lr_s
        x, y, n_batch = al()
        old = [p.detach().clone() for p in params]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            logit = model(x)
        lf = logit.float()
        ce = F.cross_entropy(lf.view(-1, lf.size(-1)), y.reshape(-1))
        lse = torch.logsumexp(lf, dim=-1)
        zl = zkat * lse.pow(2).mean() if zkat > 0 else torch.zeros((), device=AYGIT)
        (ce + zl).backward()
        gn = torch.nn.utils.clip_grad_norm_(params, klip).item()
        opt.step()
        with torch.no_grad():
            wn = math.sqrt(sum(float(o.float().pow(2).sum()) for o in old))
            dn = math.sqrt(sum(float((p - o).float().pow(2).sum()) for p, o in zip(params, old)))
            st = [b.attn.stat for b in model.bloklar]
            cmax = torch.stack([a[0] for a in st]).max().item()
            ent = torch.stack([a[1] for a in st]).mean().item()
            entmin = torch.stack([a[2] for a in st]).min().item()
            dmax = lf.abs().max().item()
        kayip = ce.item()
        if not math.isfinite(kayip) or not math.isfinite(gn):
            nan_adim = s
            break
        # kurtarma kuralı: kayıp hareketli ortalamanın kat katını aşarsa son kontrol noktasına dön, veri parçasını atla
        if kurtar and ema is not None and kayip > kurtar["kat"] * ema and ck is not None and len(olay) < kurtar["en_cok"]:
            olay.append((s, ck[0], n_batch, kayip, ema))
            atlanan.update(range(n_batch, n_batch + kurtar["atla"]))
            s = ck[0]
            model.load_state_dict(ck[1])
            opt.load_state_dict(copy.deepcopy(ck[2]))
            gen.set_state(ck[3])
            ema = ck[4]
            poz[0] = ck[5]
            for k in kay:
                kay[k] = kay[k][:s]
            dkayit = [d for d in dkayit if d[0] < s]
            continue
        ema = kayip if ema is None else 0.9 * ema + 0.1 * kayip
        for k, v in zip(kay, (kayip, zl.item(), gn, dn / wn, dmax, ent, entmin, cmax, lse.mean().item(), lr_s)):
            kay[k].append(v)
        s += 1
    sure = time.perf_counter() - t0
    izle_ac(model, False)
    son_dogr = g.dogrulama_kaybi(model, dogr, T) if nan_adim is None else float("nan")
    return dict(ad=ad, kay=kay, dogr=dkayit, son=son_dogr, nan=nan_adim, sure=sure, olay=olay)


# ================================================================ kuramsal doğrulamalar (kısa, CPU, float64)
def bolum_zkaybi():
    baslik("2. z-kaybı: L_z = lambda * (ln Z)^2 ve gradyanı")
    z = torch.tensor([2.0, 0.0, -1.0], dtype=torch.float64, requires_grad=True)
    y = 0
    lam = 0.01
    lnZ = torch.logsumexp(z, 0)
    p = z.softmax(0)
    ce = lnZ - z[y]                                   # -ln p_y = ln Z - z_y
    lz = lam * lnZ ** 2
    (ce + lz).backward()
    print(f"z = {z.detach().tolist()}; Z = {math.exp(lnZ.item()):.4f}; ln Z = {lnZ.item():.4f}; p = {[round(v, 4) for v in p.tolist()]}")
    print(f"CE = {ce.item():.4f}; L_z (lambda={lam}) = {lz.item():.5f}")
    formul = (1 + 2 * lam * lnZ.item()) * p.detach()
    formul[y] -= 1.0
    print(f"autograd gradyan : {[round(v, 5) for v in z.grad.tolist()]}")
    print(f"formül (1+2*lam*lnZ)*p - y: {[round(v, 5) for v in formul.tolist()]}")
    esik("autograd - formül, en büyük fark", (z.grad - formul).abs().max().item(), 1e-12)
    print(f"gradyan toplamı: {z.grad.sum().item():.5f}; 2*lam*ln Z = {2 * lam * lnZ.item():.5f} (CE tek başına 0 verir)")
    # kaydırma değişmezliği: CE logit'e sabit eklemekle değişmez; z-kaybı değişir
    for c in (0.0, 3.0, -3.0):
        zc = z.detach() + c
        lc = torch.logsumexp(zc, 0)
        print(f"  logit'lere {c:+.0f} eklenince: CE = {(lc - zc[y]).item():.4f}, ln Z = {lc.item():+.4f}, L_z = {(lam * lc ** 2).item():.5f}")


def bolum_kesme():
    baslik("3. Logit yumuşak kesme: c * tanh(z / c)")
    c = 30.0
    z = torch.tensor([-100.0, -30.0, 0.0, 5.0, 30.0, 100.0], dtype=torch.float64, requires_grad=True)
    out = c * torch.tanh(z / c)
    out.sum().backward()
    for zi, oi, gi in zip(z.tolist(), out.tolist(), z.grad.tolist()):
        print(f"  z = {zi:7.1f} -> {oi:8.3f}; türev sech^2(z/c) = {gi:.5f}")
    kucuk = 5.0
    print(f"küçük z için z - z^3/(3c^2) = {kucuk - kucuk ** 3 / (3 * c * c):.5f}; c*tanh = {c * math.tanh(kucuk / c):.5f}")
    esik("|çıkış| <= c", max(0.0, out.abs().max().item() - c), 1e-9)


def bolum_qknorm_siniri(dh=64):
    baslik("4. QK-norm: dikkat logit'i için kesin üst sınır")
    torch.manual_seed(0)
    norm = RMSNorm(dh).double()
    N = 20000
    print(f"d_h = {dh}; sınır (kazanç g = 1): |q_hat . k_hat| / sqrt(d_h) <= sqrt(d_h) = {math.sqrt(dh):.2f}")
    for olcek in (1.0, 10.0, 100.0):
        q, k = torch.randn(N, dh, dtype=torch.float64) * olcek, torch.randn(N, dh, dtype=torch.float64) * olcek
        ham = (q * k).sum(-1) / math.sqrt(dh)
        qn, kn = norm(q), norm(k)
        nn_ = (qn * kn).sum(-1) / math.sqrt(dh)
        print(f"  girdi ölçeği {olcek:6.1f}: normsuz en büyük |logit| {ham.abs().max().item():10.2f} | QK-norm ile {nn_.abs().max().item():6.3f}")
    # en kötü durum: q = k, bütün genlik aynı işaret
    q = torch.randn(dh, dtype=torch.float64) * 500
    qn = norm(q)
    print(f"  en kötü durum q = k: logit = {(qn * qn).sum().item() / math.sqrt(dh):.4f} (sınır {math.sqrt(dh):.4f})")
    esik("sınır aşımı", max(0.0, (qn * qn).sum().item() / math.sqrt(dh) - math.sqrt(dh)), 1e-9)
    # elle örnek (d_h = 4): q = (3, -1, 2, -2), k = (1, 2, -2, 3)
    qe, ke = torch.tensor([3.0, -1.0, 2.0, -2.0], dtype=torch.float64), torch.tensor([1.0, 2.0, -2.0, 3.0], dtype=torch.float64)
    n4 = RMSNorm(4).double()
    rq, rk = qe.pow(2).mean().sqrt().item(), ke.pow(2).mean().sqrt().item()
    print(f"  elle örnek d_h=4: rms(q) = {rq:.4f}, rms(k) = {rk:.4f}; q_hat = {[round(v, 4) for v in n4(qe).tolist()]}; k_hat = {[round(v, 4) for v in n4(ke).tolist()]}")
    print(f"  q.k = {(qe * ke).sum().item():.1f}; logit normsuz = {(qe * ke).sum().item() / 2:.3f}; QK-norm ile = {(n4(qe) * n4(ke)).sum().item() / 2:.3f} (sınır 2)")
    print(f"  q ve k 100 ile çarpılınca: normsuz {(100 * qe * 100 * ke).sum().item() / 2:.1f}; QK-norm ile {(n4(100 * qe) * n4(100 * ke)).sum().item() / 2:.3f}")
    # kazanç büyüyünce sınır g^2 ile büyür
    for gk in (1.0, 2.0, 4.0):
        print(f"  kazanç g = {gk}: sınır g^2 * sqrt(d_h) = {gk * gk * math.sqrt(dh):.2f}")


def bolum_entropi():
    baslik("5. Logit ölçeği ve dikkat entropisi")
    torch.manual_seed(0)
    n = 64
    u = torch.randn(n, dtype=torch.float64)
    print(f"{n} anahtar, skorlar s*u (u ~ N(0,1)); düzgün dağılımın entropisi ln {n} = {math.log(n):.4f}")
    for s in (0.0, 1.0, 3.0, 10.0, 30.0, 100.0):
        p = (s * u).softmax(0)
        h = -(p * p.clamp_min(1e-300).log()).sum().item()
        print(f"  s = {s:6.1f}: en büyük logit {(s * u).max().item():8.2f}, entropi {h:.4f}, en büyük ağırlık {p.max().item():.4f}")
    # dH/d(alpha) = -alpha * Var_p(u): sonlu fark ile sınama
    for alfa in (0.5, 2.0, 8.0):
        def ent(a):
            q = (a * u).softmax(0)
            return -(q * q.clamp_min(1e-300).log()).sum().item()
        h_ = 1e-6
        fark = (ent(alfa + h_) - ent(alfa - h_)) / (2 * h_)
        q = (alfa * u).softmax(0)
        var = (q * u ** 2).sum() - (q * u).sum() ** 2
        print(f"  alpha = {alfa}: sonlu fark dH/dalpha = {fark:.6f}; -alpha*Var_p(u) = {(-alfa * var).item():.6f}")
        esik("dH/dalpha farkı", abs(fark - (-alfa * var).item()), 1e-6)


def bolum_adam():
    baslik("6. Adam: epsilon ve beta2")
    print("Adam adımı (bias düzeltmesi yok, durağan): Delta = m / (sqrt(v) + eps); sabit gradyan g için m = g, v = g^2.")
    for gk in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
        satir = "  ".join(f"eps={e:.0e}: {gk / (abs(gk) + e):.4f}" for e in (1e-8, 1e-15))
        print(f"  g = {gk:.0e}: Delta/Delta_ideal -> {satir}")
    print("Uzun süre g = 1 olan bir parametrede gradyan aniden 10 olur ve sürer (m ve v durağan başlar: m = 1, v = 1):")
    for b2 in (0.999, 0.99, 0.95):
        m, v, tepe = 1.0, 1.0, 0.0
        ilk = None
        for adim in range(1, 61):
            m = 0.9 * m + 0.1 * 10.0
            v = b2 * v + (1 - b2) * 100.0
            d = m / math.sqrt(v)
            if ilk is None:
                ilk = d
            tepe = max(tepe, d)
        print(f"  beta2 = {b2}: ilk adımda |Delta| = {ilk:.3f}; 60 adımdaki tepe {tepe:.3f}; 60. adım {d:.3f} (kararlı değer 1)")


def bolum_kritik_batch():
    baslik("7. Kritik batch boyutu (Kaplan 2001.08361, (5.1)-(5.2), (1.4))")
    print("(S/Smin - 1)(E/Emin - 1) = 1, E = B*S, Bcrit = Emin/Smin  =>  S = Smin(1 + Bcrit/B), E = Emin(1 + B/Bcrit)")
    Bcrit, Smin = 200.0, 1000.0
    Emin = Bcrit * Smin
    print(f"örnek: Bcrit = {Bcrit:.0f} dizi, Smin = {Smin:.0f} adım, Emin = {Emin:.0f} dizi")
    for B in (25, 50, 100, 200, 400, 1600, 6400):
        S = Smin * (1 + Bcrit / B)
        E = Emin * (1 + B / Bcrit)
        assert abs((S / Smin - 1) * (E / Emin - 1) - 1) < 1e-9 and abs(E - B * S) < 1e-6
        print(f"  B = {B:5d}: S = {S:8.0f} adım ({S / Smin:5.2f} Smin); E = {E:9.0f} dizi ({E / Emin:5.2f} Emin)")
    print("B = Bcrit: tam 2 Smin adım ve 2 Emin örnek.")
    print("Bcrit(L) = B* / L^(1/alpha_B), B* = 2e8 token, alpha_B = 0,21 (kayıp Kaplan'ın WebText2 token nat'ı):")
    for L in (4.0, 3.0, 2.5, 2.0, 1.5):
        print(f"  L = {L:.1f}: Bcrit = {2e8 / L ** (1 / 0.21):.3e} token")
    print(f"  kayıp %13 düşünce Bcrit oranı: {(1 / 0.87) ** (1 / 0.21):.3f} (Kaplan: ~2 kat)")


def bolum_bf16():
    baslik("8. bfloat16'da birikim: ağırlık güncellemesi kaybolur")
    print(f"bfloat16: 8 bit anlam (7 açık bit); eps = 2^-7 = {torch.finfo(torch.bfloat16).eps}; float32 eps = {torch.finfo(torch.float32).eps:.3e}")
    w16 = torch.tensor(1.0, dtype=torch.bfloat16)
    w32 = torch.tensor(1.0, dtype=torch.float32)
    master = torch.tensor(1.0, dtype=torch.float32)
    for _ in range(1000):
        w16 = w16 + torch.tensor(1e-3, dtype=torch.bfloat16)
        w32 = w32 + 1e-3
        master = master + 1e-3                                     # ana ağırlık float32; model kopyası bf16'ya yuvarlanır
    print(f"1000 kez w += 0,001: saf bfloat16 -> {w16.item():.4f}; float32 -> {w32.item():.4f}; float32 ana ağırlık -> bf16 kopya {master.to(torch.bfloat16).item():.4f}")
    print(f"w = 1 civarında bf16 aralığı: {(torch.tensor(1.0, dtype=torch.bfloat16).nextafter(torch.tensor(2.0, dtype=torch.bfloat16)) - 1.0).item():.5f}")
    kucuk = torch.tensor(1.0, dtype=torch.bfloat16) + torch.tensor(0.003, dtype=torch.bfloat16)
    print(f"1 + 0,003 bfloat16'da = {kucuk.item():.4f} (adımın yarısından küçük: yuvarlanıp 1'e döner)")
    # toplam: 10000 küçük sayının toplamı
    x = torch.full((10000,), 1e-3)
    s16 = torch.zeros((), dtype=torch.bfloat16)
    for v in x.to(torch.bfloat16):
        s16 = s16 + v
    print(f"10000 x 0,001 ardışık bf16 toplamı = {s16.item():.3f}; float32 toplamı = {x.sum().item():.3f}; bf16 girdi, float32 birikim = {x.to(torch.bfloat16).float().sum().item():.3f}")


def bolum_moe():
    baslik("9. MoE yük dengeleme kaybı: L_dengeli = alpha * N * sum_i f_i * P_i")
    N = 4
    alpha = 0.01
    ornekler = {
        "dengeli (f = P = 1/4)": ([0.25] * 4, [0.25] * 4),
        "hafif dengesiz": ([0.4, 0.3, 0.2, 0.1], [0.4, 0.3, 0.2, 0.1]),
        "çöküş (hepsi uzman 0)": ([1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
    }
    for ad, (f, P) in ornekler.items():
        deger = alpha * N * sum(a * b for a, b in zip(f, P))
        print(f"  {ad:26s}: N * sum f*P = {N * sum(a * b for a, b in zip(f, P)):.3f}; kayıp = {deger:.5f}")
    # P_i üzerinden gradyan: dL/dP_i = alpha * N * f_i  (f sabit sayılır)
    logit = torch.tensor([2.0, 1.0, 0.0, -1.0], dtype=torch.float64, requires_grad=True)
    P = logit.softmax(0)
    f = torch.tensor([0.7, 0.2, 0.1, 0.0], dtype=torch.float64)           # gerçek yönlendirme payı (sabit)
    kayip = alpha * N * (f * P).sum()
    kayip.backward()
    print(f"router logit {logit.detach().tolist()}; P = {[round(v, 4) for v in P.tolist()]}; f = {f.tolist()}")
    print(f"gradyan dL/dlogit = {[round(v, 6) for v in logit.grad.tolist()]} (en yüklü uzmanda artı: logit'i azaltmak kaybı düşürür)")
    for adim in range(1, 4):
        with torch.no_grad():
            logit -= 5.0 * logit.grad
        logit.grad = None
        P = logit.softmax(0)
        (alpha * N * (f * P).sum()).backward()
        print(f"  gradyan inişi {adim}. adım: P = {[round(v, 4) for v in P.tolist()]}")


def bolum_cizelge_degerleri(adim, lr, warm):
    baslik("10. Çizelgeler: kosinüs ve WSD (warmup-stable-decay)")
    print(f"adım sayısı {adim}, lr_max {lr:g}, lr_min {lr / 10:g}, ısınma {warm}")
    print("adım   kosinüs     WSD")
    for s in sorted({x for x in (0, 29, 30, 60, 120, 150, 239, 240, 270, adim - 1) if x < adim}):
        print(f"{s:4d}  {g.lr_cizelge(s, lr, lr / 10, warm, adim):.3e}  {lr_wsd(s, lr, lr / 10, warm, adim):.3e}")
    sk = sum(g.lr_cizelge(s, lr, lr / 10, warm, adim) for s in range(adim))
    sw = sum(lr_wsd(s, lr, lr / 10, warm, adim) for s in range(adim))
    print(f"toplam öğrenme oranı (kosinüs) = {sk:.4f}; (WSD) = {sw:.4f}")


# ================================================================ koşu özeti
def sicrama(kayip, pencere=20, esik_nat=0.3, baslangic=40):
    """Her adımda: kayıp - önceki 'pencere' adımın medyanı. Eşiği aşan adımların sayısı ve en büyük fark."""
    k = np.asarray(kayip)
    fark = [k[s] - np.median(k[s - pencere:s]) for s in range(max(baslangic, pencere), len(k))]
    return (int(sum(f > esik_nat for f in fark)), float(max(fark)) if fark else float("nan"))


def ozet_satiri(r):
    ka = r["kay"]
    n = len(ka["kayip"])
    sayi, en_buyuk = sicrama(ka["kayip"])
    en_iyi = min(v for _, v in r["dogr"]) if r["dogr"] else float("nan")
    return (f"{r['ad']:<27s} | {n:4d} | {en_iyi:6.3f} | {r['son']:6.3f} | {np.mean(ka['kayip'][-20:]):6.3f} | {max(ka['cmax']):8.1f} | "
            f"{min(ka['entmin'][20:] or [float('nan')]):6.3f} | {max(ka['gnorm'][20:]):6.2f} | {max(ka['dmax']):6.1f} | {np.mean(ka['lse'][-20:]):6.2f} | {sayi:3d} | {en_buyuk:5.2f}")


def tablo(sonuclar):
    print("koşu                        | adım | en iyi | son    | son 20 | tepe att | min    | tepe   | tepe   | son 20 | sıç | en büyük")
    print("                            |      | dogr.  | dogr.  | eğitim | logit    | entmin | gnorm* | |z_out| | ln Z   | çık | sıçrama")
    for r in sonuclar:
        print(ozet_satiri(r))
    print("* gnorm: adım 20'den sonra (ilk adımlarda gradyan normu 6-7 ile başlar)")


def ciz_kosular(sonuclar, yol):
    renk = {}
    pal = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for i, r in enumerate(sonuclar):
        ka = r["kay"]
        x = np.arange(len(ka["kayip"]))
        renk[r["ad"]] = pal[i % len(pal)]
        for a, anahtar, y_log in ((ax[0, 0], "kayip", False), (ax[0, 1], "cmax", True), (ax[0, 2], "entmin", False),
                                  (ax[1, 0], "gnorm", True), (ax[1, 1], "oran", True), (ax[1, 2], "lse", False)):
            a.plot(x, ka[anahtar], color=renk[r["ad"]], lw=1.2, label=r["ad"])
            if y_log:
                a.set_yscale("log")
    for a, bas in zip(ax.ravel(), ("eğitim kaybı (CE)", "en büyük dikkat logit'i (en kötü katman)", "en düşük başlık entropisi (nat)",
                                   "gradyan normu (kırpma öncesi)", "güncelleme / ağırlık oranı", "ortalama ln Z (çıkış)")):
        a.set_title(bas, fontsize=10)
        a.set_xlabel("adım")
        a.grid(alpha=0.3)
    ax[0, 0].set_ylim(2.5, 8)
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(yol, dpi=110)
    plt.close(fig)


def ciz_cizelge_batch(adim, lr, warm, yol):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    s = np.arange(adim)
    ax[0].plot(s, [g.lr_cizelge(i, lr, lr / 10, warm, adim) for i in s], label="kosinüs")
    ax[0].plot(s, [lr_wsd(i, lr, lr / 10, warm, adim) for i in s], label="WSD")
    ax[0].set_xlabel("adım")
    ax[0].set_ylabel("öğrenme oranı")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    B = np.logspace(0, 4, 200) * 1.0
    Bc = 200.0
    ax[1].plot(B / Bc, 1 + Bc / B, label="S / Smin = 1 + Bcrit/B")
    ax[1].plot(B / Bc, 1 + B / Bc, label="E / Emin = 1 + B/Bcrit")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("B / Bcrit")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(yol, dpi=110)
    plt.close(fig)


# ================================================================ ana akış
ADIM = 300
LR_DUSUK = 1e-3          # Ders 0008'in kararlı öğrenme oranı
LR_ORTA = 3e-3
LR_YUKSEK = 1e-2         # bilerek kararsız bölge
ZKAT = 1e-4              # z-kaybı katsayısı (ViT-22B ve küçük ölçek vekilleri makalesindeki değer: 1e-4)
BOZUK = (120, 128)       # bozuk veri parçası: 120.-127. batch'lerin hedefleri rastgele


def ciz_kurtarma(sonuclar, yol):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for r in sonuclar:
        ax[0].plot(r["kay"]["kayip"], lw=1.2, label=r["ad"])
        d = np.array(r["dogr"])
        ax[1].plot(d[:, 0], d[:, 1], marker="o", ms=3, lw=1.2, label=r["ad"])
    ax[0].set_title("eğitim kaybı (CE)")
    ax[1].set_title("doğrulama kaybı")
    for a in ax:
        a.set_xlabel("adım")
        a.grid(alpha=0.3)
    ax[0].set_ylim(2.5, 8)
    ax[1].set_ylim(3.0, 6)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(yol, dpi=110)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    hizli = "--hizli" in sys.argv
    adim = 60 if hizli else ADIM
    torch.cuda.reset_peak_memory_stats()
    baslik("1. Kurulum")
    print(f"Python {platform.python_version()}, torch {torch.__version__}, aygıt {torch.cuda.get_device_name(0)}")
    egitim = np.memmap(CIKTI / "0008_egitim.bin", dtype=np.uint16, mode="r")
    dogr = np.memmap(CIKTI / "0008_dogrulama.bin", dtype=np.uint16, mode="r")
    m0 = model_kur(False)
    m1 = model_kur(True)
    print(f"model: Ders 0008'in GPT'si ({g.numel(m0):,} parametre); QK-norm'lu sürüm {g.numel(m1):,} (+{g.numel(m1) - g.numel(m0)}: "
          f"{g.CFG['M']} blok x 2 norm x d_h={g.CFG['d'] // g.CFG['h']})")
    ayni = all(torch.equal(a, b) for (na, a), (nb, b) in zip(m0.state_dict().items(), m1.state_dict().items())
               if na == nb and "_norm" not in na)
    print(f"iki sürümün ortak ağırlıkları aynı başlangıçta: {ayni}")
    nparam = g.numel(m0)
    print(f"veri: {len(egitim):,} eğitim, {len(dogr):,} doğrulama token'ı (Ders 0008); T = {T}; batch 32 x {T} = {32 * T:,} token/adım; "
          f"{adim} adım = {adim * 32 * T / 1e6:.2f} milyon token = {adim * 32 * T / len(egitim):.1f} epoch")
    del m0, m1
    ort = sum(math.log(t) for t in range(1, T + 1)) / T
    print(f"düzgün dikkat entropisi, nedensel maske, ortalama (1/T) sum ln(t) = {ort:.3f} nat")

    bolum_zkaybi()
    bolum_kesme()
    bolum_qknorm_siniri()
    bolum_entropi()
    bolum_adam()
    bolum_kritik_batch()
    bolum_bf16()
    bolum_moe()
    bolum_cizelge_degerleri(adim, LR_DUSUK, 30)

    baslik(f"11. Bilerek kararsızlık: {adim} adım, kırpma 1,0, AdamW(0,9; 0,95), eps 1e-8; kararlı referans lr {LR_DUSUK:g}")
    sonuclar = []

    def calistir(*a, **kw):
        r = kos(*a, **kw)
        sonuclar.append(r)
        print(f"  koşu bitti: {r['ad']} ({r['sure']:.0f} s)", flush=True)
        return r
    r_ref = calistir("taban, lr 1e-3", False, 0.0, LR_DUSUK, adim, egitim, dogr)
    r_t3 = calistir("taban, lr 3e-3", False, 0.0, LR_ORTA, adim, egitim, dogr)
    r_q3 = calistir("QK-norm+z, lr 3e-3", True, ZKAT, LR_ORTA, adim, egitim, dogr)
    r_tab = calistir("taban, lr 1e-2", False, 0.0, LR_YUKSEK, adim, egitim, dogr)
    r_qk = calistir("QK-norm, lr 1e-2", True, 0.0, LR_YUKSEK, adim, egitim, dogr)
    r_z = calistir("z-kaybı, lr 1e-2", False, ZKAT, LR_YUKSEK, adim, egitim, dogr)
    r_qkz = calistir("QK-norm+z, lr 1e-2", True, ZKAT, LR_YUKSEK, adim, egitim, dogr)
    tablo(sonuclar)
    print("\nadım başına istatistikler (taban lr 1e-2 | QK-norm+z lr 1e-2):")
    print("adım | kayıp        | att logit      | min entropi  | gnorm        | güncelleme/ağırlık")
    for s in (0, 10, 20, 30, 40, 60, 100, 200, adim - 1):
        if s >= adim:
            continue
        a, b = r_tab["kay"], r_qkz["kay"]
        print(f"{s:4d} | {a['kayip'][s]:5.2f} {b['kayip'][s]:5.2f} | {a['cmax'][s]:6.1f} {b['cmax'][s]:6.1f} | {a['entmin'][s]:5.2f} {b['entmin'][s]:5.2f} | "
              f"{a['gnorm'][s]:5.2f} {b['gnorm'][s]:5.2f} | {a['oran'][s]:.2e} {b['oran'][s]:.2e}")
    grms = r_tab['kay']['gnorm'][-1] / math.sqrt(nparam)
    print(f"\ngradyan RMS (= gnorm / sqrt(N), N = {nparam:,}), son adım, taban lr 1e-2: {grms:.2e}; Adam eps = 1e-8 bunun {1e-8 / grms:.1e} katı")

    baslik("12. Çizelge: WSD ve kosinüs (kararlı lr 1e-3)")
    r_wsd = calistir("WSD, lr 1e-3", False, 0.0, LR_DUSUK, adim, egitim, dogr, cizelge="wsd")
    for r in (r_ref, r_wsd):
        d = dict(r["dogr"])
        print(f"  {r['ad']:<16s}: adım 150 eğitim kaybı {np.mean(r['kay']['kayip'][140:160]):.4f}; adım {adim - 1} eğitim {np.mean(r['kay']['kayip'][-10:]):.4f}; "
              f"doğrulama en iyi {min(d.values()):.4f}, son {r['son']:.4f}")

    baslik("13. Adam beta2 (taban, lr 1e-2)")
    r_b2 = calistir("taban, lr 1e-2, beta2 0,999", False, 0.0, LR_YUKSEK, adim, egitim, dogr, beta2=0.999)
    print(ozet_satiri(r_tab))
    print(ozet_satiri(r_b2))

    baslik(f"14. Kurtarma: bozuk veri parçası (batch {BOZUK[0]}-{BOZUK[1] - 1}, hedefler rastgele), lr 1e-3, kontrol noktası her 25 adım")
    kur = []
    kur.append(calistir("bozuk, kurtarma yok", False, 0.0, LR_DUSUK, adim, egitim, dogr, bozuk=BOZUK))
    kur.append(calistir("bozuk, dön, atlama yok", False, 0.0, LR_DUSUK, adim, egitim, dogr, bozuk=BOZUK,
                        kurtar=dict(K=25, atla=0, kat=1.35, en_cok=3)))
    kur.append(calistir("bozuk, dön + 8 atla", False, 0.0, LR_DUSUK, adim, egitim, dogr, bozuk=BOZUK,
                        kurtar=dict(K=25, atla=8, kat=1.35, en_cok=3)))
    r_kt = calistir("taban lr 1e-2, dön + 8 atla", False, 0.0, LR_YUKSEK, adim, egitim, dogr,
                    kurtar=dict(K=25, atla=8, kat=1.35, en_cok=3))
    print("koşu                         | geri alma olayları (adım, dönülen kontrol noktası, batch, kayıp, hareketli ort.)")
    for r in kur + [r_kt]:
        print(f"{r['ad']:<28s} | {[(s, c, n, round(k, 2), round(e, 2)) for s, c, n, k, e in r['olay']]}")
    print("\nkoşu                         | en iyi dogr. | son dogr. | adım 100-119 | adım 120-149 ort. eğitim kaybı | adım 280-299")
    for r in [r_ref] + kur + [r_tab, r_kt]:
        k = r["kay"]["kayip"]
        print(f"{r['ad']:<28s} | {min(v for _, v in r['dogr']):12.4f} | {r['son']:9.4f} | {np.mean(k[100:120]):12.3f} | "
              f"{np.mean(k[120:150]):30.3f} | {np.mean(k[-20:]):11.3f}")

    ciz_kosular([r_ref, r_tab, r_qk, r_z, r_qkz], CIKTI / "0011_kosu_karsilastirma.png")
    ciz_cizelge_batch(adim, LR_DUSUK, 30, CIKTI / "0011_cizelge_ve_batch.png")
    ciz_kurtarma([r_ref] + kur, CIKTI / "0011_kurtarma.png")
    print("\nşekiller: 0011_kosu_karsilastirma.png, 0011_cizelge_ve_batch.png, 0011_kurtarma.png")
    print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
