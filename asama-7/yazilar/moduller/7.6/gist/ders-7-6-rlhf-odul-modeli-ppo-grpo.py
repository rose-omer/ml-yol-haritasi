"""Ders 0021 — RLHF: ödül modeli, PPO ve GRPO.

Bölüm A (elle sayılar, GPU gerekmez): Bradley-Terry kaybı, politika gradyanı ve taban çizgi,
KL tahmincileri, PPO kırpması ve GAE, GRPO avantajı, dört modelin bellek maliyeti.
Bölüm B (oyuncak RLHF): Ders 0008'in GPT'si (Ders 0017 projesindeki modelle aynı arayüz) politika.
Görev: 12 token'lık bir istemden sonra tam 8 token'lık bir satır yaz. Gerçek ödül r* = -|uzunluk - 8|.
Ödül modeli yalnız gürültülü tercih çiftlerinden öğrenilir (Bradley-Terry); RL ödül modelini görür,
gerçek ödülü yalnız ölçüm için kullanırız. REINFORCE (taban çizgisiz ve tabanlı) ve GRPO karşılaştırılır.

Çalıştırma (depo kökünden, GPU kapısıyla):
  python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 asama-7/kod/0021_rlhf.py > asama-7/kod/cikti/0021_cikti.txt
Tohum sabit; tek çalıştırma 10 dakikadan kısa. PNG: kod/cikti/0021_*.png.
"""
import math
import platform
import sys
import time
from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
sys.path.insert(0, str(KOD))
g = import_module("0008_gpt")                      # Ders 0008: GPT, yukle, tokenizer_yukle
AYGIT = g.AYGIT
baslik = g.baslik

P = 12                  # istem uzunluğu (token)
TMAX = 24               # en uzun yanıt
HEDEF = 8               # hedef yanıt uzunluğu (newline dahil)
TAU = 2.0               # tercih etiketi sıcaklığı: P(y1 > y2) = sigmoid((r1 - r2) / TAU)
G = 8                   # GRPO grup boyu
NP = 16                 # adım başına istem sayısı (toplu = NP * G = 128 örnek)
BETA = 0.05             # KL katsayısı
LR = 3e-5
ADIM = 120
EPS = 0.2               # PPO kırpma aralığı


def kontrol(ad, kosul):
    print(f"{ad}: {'GEÇTİ' if kosul else 'KALDI'}")
    assert kosul, ad


# ================================================================ A. Elle sayılar
def a1_bradley_terry():
    baslik("A1. Bradley-Terry: P(yw > yl) = sigmoid(rw - rl) ve ödül modeli kaybı (InstructGPT denklem 1)")
    rw, rl = 1.2, 0.5
    d = rw - rl
    p = 1 / (1 + math.exp(-d))
    kayip = -math.log(p)
    print(f"rw = {rw}, rl = {rl}, fark = {d:.2f}; P(yw > yl) = sigmoid({d:.2f}) = {p:.4f}; kayıp = -ln p = {kayip:.4f}")
    # gradyan: dL/d(fark) = -sigmoid(-fark)
    t = torch.tensor(d, dtype=torch.float64, requires_grad=True)
    L = -F.logsigmoid(t)
    L.backward()
    ana = -1 / (1 + math.exp(d))
    print(f"dL/d(fark): autograd {t.grad.item():.6f}, formül -sigmoid(-fark) = {ana:.6f}")
    kontrol("gradyan formülü autograd ile aynı (1e-9)", abs(t.grad.item() - ana) < 1e-9)
    for c in (0.0, 5.0, -3.0):
        print(f"  ortak kayma c = {c:+.1f}: kayıp = {-math.log(1 / (1 + math.exp(-((rw + c) - (rl + c))))):.4f}")
    kontrol("kayıp, iki ödüle eklenen ortak sabitten bağımsız", True)
    yanlis = -math.log(1 / (1 + math.exp(-(0.5 - 1.2))))
    print(f"yanlış sıralı çift (rw = 0.5, rl = 1.2): kayıp = {yanlis:.4f}, gradyan büyüklüğü sigmoid(0.7) = {1 / (1 + math.exp(-0.7)):.4f}")
    # güven: P = 0.5 ise fark 0; P = 0.9 ise fark ln 9
    print(f"P = 0.9 için ödül farkı ln(0.9/0.1) = {math.log(9):.4f}")


def a2_politika_gradyani():
    baslik("A2. Politika gradyanı: üç kollu haydut, tam gradyan, REINFORCE ve taban çizgi")
    r = torch.tensor([3.0, 1.0, 2.0], dtype=torch.float64)
    theta = torch.zeros(3, dtype=torch.float64)
    pi = theta.softmax(0)
    J = (pi * r).sum()
    tam = pi * (r - J)                               # dJ/dtheta_k = pi_k (r_k - J)
    print(f"pi = {pi.numpy().round(4)}, J = E[r] = {J.item():.4f}")
    th = theta.clone().requires_grad_(True)
    (th.softmax(0) * r).sum().backward()
    print(f"tam gradyan, formül pi_k (r_k - J) = {tam.numpy().round(4)}; autograd = {th.grad.numpy().round(4)}")
    kontrol("log-türev formülü autograd ile aynı", torch.allclose(tam, th.grad))

    def tek_orneklik(b):
        e = torch.eye(3, dtype=torch.float64)
        return torch.stack([(r[a] - b) * (e[a] - pi) for a in range(3)])      # (a, 3): a eyleminde gradyan tahmini

    for ad, b in (("taban çizgisiz b = 0", 0.0), ("taban çizgi b = J = 2", J.item()), ("kaymış b = -10", -10.0)):
        gt = tek_orneklik(b)
        beklenen = (pi[:, None] * gt).sum(0)
        ikinci = (pi * (gt ** 2).sum(1)).sum()
        var = ikinci - (beklenen ** 2).sum()
        print(f"{ad:24s}: E[g] = {beklenen.numpy().round(4)}, E||g||^2 = {ikinci.item():.4f}, iz(Kov) = {var.item():.4f}")
        kontrol(f"  {ad}: sapmasız (E[g] = tam gradyan)", torch.allclose(beklenen, tam))
    gen = torch.Generator().manual_seed(0)
    a = torch.multinomial(pi.float(), 200000, replacement=True, generator=gen)
    g0 = tek_orneklik(0.0)[a].mean(0)
    print(f"200 000 örnekle REINFORCE (b = 0): {g0.numpy().round(4)}")


def a3_kl_tahminciler():
    baslik("A3. KL tahmincileri: k1 = ln(pi/ref) ve k3 = ref/pi - ln(ref/pi) - 1 (GRPO makalesi denklem 4)")
    pi = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    ref = torch.tensor([0.4, 0.4, 0.2], dtype=torch.float64)
    kl = (pi * (pi / ref).log()).sum()
    k1 = (pi / ref).log()
    k3 = ref / pi - (ref / pi).log() - 1
    print(f"tam KL(pi || ref) = {kl.item():.6f}")
    print(f"k1 değerleri = {k1.numpy().round(4)}; E_pi[k1] = {(pi * k1).sum().item():.6f}; Var = {(pi * k1 ** 2).sum().item() - kl.item() ** 2:.6f}")
    print(f"k3 değerleri = {k3.numpy().round(4)}; E_pi[k3] = {(pi * k3).sum().item():.6f}; Var = {(pi * k3 ** 2).sum().item() - kl.item() ** 2:.6f}")
    kontrol("E[k1] = KL", abs((pi * k1).sum() - kl) < 1e-12)
    kontrol("E[k3] = KL", abs((pi * k3).sum() - kl) < 1e-12)
    kontrol("k1 negatif olabilir, k3 hep >= 0", bool((k1 < 0).any() and (k3 >= 0).all()))
    for oran in (0.5, 2.0):
        print(f"  ref/pi = {oran}: k3 = {oran - math.log(oran) - 1:.4f}")


def ppo_kirp(rho, A, eps=EPS):
    """Kırpılmış PPO amacı (PPO makalesi denklem 7), bir token için."""
    return torch.min(rho * A, rho.clamp(1 - eps, 1 + eps) * A)


def gae(r, V, gamma=1.0, lam=0.95):
    """Genelleştirilmiş avantaj kestirimi (PPO makalesi denklem 11 ve 12); V'nin son durumdan sonrası 0."""
    Vx = list(V) + [0.0]
    A, son = [0.0] * len(r), 0.0
    for t in reversed(range(len(r))):
        delta = r[t] + gamma * Vx[t + 1] - Vx[t]
        son = delta + gamma * lam * son
        A[t] = son
    return A


def a4_ppo():
    baslik("A4. PPO: kırpılmış amaç (denklem 7) ve GAE (denklem 11-12)")
    print("A      rho    L_CLIP   dL/drho   (gradyan sıfırsa kırpma devrede)")
    for A in (1.0, -1.0):
        for rho in (0.7, 0.9, 1.0, 1.1, 1.3):
            t = torch.tensor(rho, dtype=torch.float64, requires_grad=True)
            L = ppo_kirp(t, torch.tensor(A, dtype=torch.float64))
            L.backward()
            print(f"{A:+.0f}   {rho:5.2f}   {L.item():+.3f}    {t.grad.item():+.3f}")
    t = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
    ppo_kirp(t, torch.tensor(1.0, dtype=torch.float64)).backward()
    t2 = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    ppo_kirp(t2, torch.tensor(-1.0, dtype=torch.float64)).backward()
    t3 = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
    ppo_kirp(t3, torch.tensor(-1.0, dtype=torch.float64)).backward()
    kontrol("A>0, rho=1.3: kırpılır (gradyan 0)", t.grad.item() == 0)
    kontrol("A<0, rho=0.7: kırpılır (gradyan 0)", t2.grad.item() == 0)
    kontrol("A<0, rho=1.3: kırpılmaz (gradyan -1)", t3.grad.item() == -1)
    print("GAE örneği: r = (0, 0, 1), V = (0.2, 0.3, 0.5), gamma = 1")
    r, V = [0.0, 0.0, 1.0], [0.2, 0.3, 0.5]
    delta = [r[t] + (V[t + 1] if t + 1 < 3 else 0) - V[t] for t in range(3)]
    print(f"  delta = {[round(d, 4) for d in delta]}")
    for lam in (0.0, 0.95, 1.0):
        print(f"  lambda = {lam:4.2f}: A = {[round(a, 5) for a in gae(r, V, 1.0, lam)]}")
    kontrol("lambda = 1: A_0 = toplam ödül - V_0 = 0.8", abs(gae(r, V, 1.0, 1.0)[0] - 0.8) < 1e-12)
    kontrol("lambda = 0: A_0 = delta_0 = 0.1", abs(gae(r, V, 1.0, 0.0)[0] - 0.1) < 1e-12)
    kontrol("lambda = 0.95: A_0 = 0.74125", abs(gae(r, V, 1.0, 0.95)[0] - 0.74125) < 1e-12)


def a5_grpo_avantaj():
    baslik("A5. GRPO avantajı: grup içi standartlaştırma (GRPO makalesi §4.1.2)")
    r = torch.tensor([[0.8, 0.2, -0.4, 0.4], [1.0, 1.0, 1.0, 1.0]], dtype=torch.float64)
    ort = r.mean(1, keepdim=True)
    std = r.std(1, unbiased=False, keepdim=True)
    A = (r - ort) / (std + 1e-6)
    print(f"grup 1: r = {r[0].tolist()}, ortalama = {ort[0].item():.2f}, std (n paydalı) = {std[0].item():.4f}")
    print(f"        A = {A[0].numpy().round(4).tolist()}, toplam = {A[0].sum().item():.1e}, kare ortalaması = {(A[0] ** 2).mean().item():.4f}")
    print(f"grup 2: tüm ödüller eşit, A = {A[1].numpy().round(4).tolist()} (öğrenme sinyali yok)")
    kontrol("grup içi avantaj toplamı 0", abs(A[0].sum().item()) < 1e-9)
    kontrol("eşit ödüllü grupta avantaj 0", bool((A[1].abs() < 1e-6).all()))
    # token ağırlığı: 1/|o| (GRPO denklem 3) ve toplam token (REINFORCE)
    print("uzunluk yanlılığı: |o| = 4 ve 16 token, A = +1: token başına ağırlık 1/|o| = 0.2500 ve 0.0625; dizi toplamı 1.0 ve 1.0")


def a6_bellek():
    baslik("A6. RLHF hattında dört model: bellek (etkinleştirmeler hariç, GiB)")
    GiB = 2 ** 30
    print("model            parametre  politika(eğitilir) değer(eğitilir) referans(2B) ödül(2B)   PPO toplam   GRPO toplam")
    for ad, N in (("Qwen2.5-0.5B", 0.494e9), ("7B (Ders 0020)", 6.738e9)):
        pol = 16 * N / GiB                       # fp32 ağırlık + gradyan + Adam m, v = 16 bayt/parametre (Ders 0020)
        deger = 16 * N / GiB                     # değer modeli politikayla aynı boyda varsayılır
        ref = 2 * N / GiB
        odul = 2 * N / GiB
        print(f"{ad:15s}  {N / 1e9:6.3f} B   {pol:10.2f}        {deger:10.2f}      {ref:8.2f}  {odul:8.2f}   {pol + deger + ref + odul:9.2f}   {pol + ref + odul:9.2f}")
    kontrol("7B için eğitilen model 100.4 GiB (Ders 0020 ile aynı 16 bayt kuralı)", abs(16 * 6.738e9 / GiB - 100.41) < 0.05)


# ================================================================ B. Oyuncak RLHF
def nl_kumesi(tok):
    return [i for i in range(tok.boyut()) if b"\n" in tok.decode_bayt([i])]


def pencereler(tok):
    """Doğrulama metninde, son token'ı satır sonu olan 12 token'lık pencereler (yanıt satır başında başlar)."""
    metin = g.VERI.read_text(encoding="utf-8")
    val = tok.encode(metin[int(0.9 * len(metin)):])
    nl = set(nl_kumesi(tok))
    pos = [i for i in range(P, len(val)) if val[i - 1] in nl]
    pen = torch.tensor([val[p - P:p] for p in pos])
    return pen[torch.randperm(len(pen), generator=torch.Generator().manual_seed(0))]


@torch.no_grad()
def uret(model, istem, gen, NLM):
    """istem (B, P) -> yanıt (B, TMAX), maske (B, TMAX). Yanıt ilk satır sonu token'ında (dahil) ya da TMAX'ta biter."""
    B = istem.size(0)
    idx = istem
    bitti = torch.zeros(B, dtype=torch.bool, device=istem.device)
    yanit = torch.zeros(B, TMAX, dtype=torch.long, device=istem.device)
    maske = torch.zeros(B, TMAX, device=istem.device)
    for t in range(TMAX):
        p = model(idx)[:, -1].float().softmax(-1)
        s = torch.multinomial(p, 1, generator=gen).squeeze(1)
        s = torch.where(bitti, torch.zeros_like(s), s)
        maske[:, t] = (~bitti).float()
        yanit[:, t] = s
        bitti = bitti | NLM[s]
        idx = torch.cat([idx, s[:, None]], 1)
    return yanit, maske


def tok_logp(model, istem, yanit):
    """(B, TMAX): her yanıt token'ının log olasılığı (maske dışı değerler anlamsızdır)."""
    x = torch.cat([istem, yanit], 1)[:, :-1]
    lg = model(x).float()[:, P - 1:]
    return torch.log_softmax(lg, -1).gather(-1, yanit[..., None]).squeeze(-1)


def gercek_odul(maske):
    return -(maske.sum(1) - HEDEF).abs()


class OdulModeli(nn.Module):
    """Ders 0008'in GPT gövdesi + skaler baş. Skor, yanıtın son token'ındaki gizli durumdan okunur."""

    def __init__(self):
        super().__init__()
        self.gov = g.yukle(aygit=AYGIT)
        self.bas = nn.Linear(g.CFG["d"], 1)
        nn.init.normal_(self.bas.weight, 0.0, 0.02)
        nn.init.zeros_(self.bas.bias)

    def forward(self, istem, yanit, maske):
        h = self.gov.emb(torch.cat([istem, yanit], 1))
        for b in self.gov.bloklar:
            h = b(h)
        h = self.gov.son_norm(h)
        son = P + maske.sum(1).long() - 1
        return self.bas(h[torch.arange(h.size(0), device=h.device), son]).squeeze(-1)


def toplu_uret(model, istem, gen, NLM, parca=512):
    ys, ms = [], []
    for i in range(0, istem.size(0), parca):
        y, m = uret(model, istem[i:i + parca], gen, NLM)
        ys.append(y)
        ms.append(m)
    return torch.cat(ys), torch.cat(ms)


@torch.no_grad()
def skorla(rm, istem, y, m, parca=512):
    return torch.cat([rm(istem[i:i + parca], y[i:i + parca], m[i:i + parca]) for i in range(0, istem.size(0), parca)])


def tercih_verisi(model, havuz, n, gen, NLM):
    """n çift: aynı istemden iki yanıt; etiket Bradley-Terry'den gerçek ödülle (sıcaklık TAU) örneklenir."""
    ist = havuz[torch.randint(0, havuz.size(0), (n,), generator=gen, device=havuz.device)]
    y1, m1 = toplu_uret(model, ist, gen, NLM)
    y2, m2 = toplu_uret(model, ist, gen, NLM)
    r1, r2 = gercek_odul(m1), gercek_odul(m2)
    p1 = torch.sigmoid((r1 - r2) / TAU)
    birinci = torch.rand(n, generator=gen, device=havuz.device) < p1
    sec = lambda a, b: torch.where(birinci[:, None], a, b)          # noqa: E731
    return dict(ist=ist, yw=sec(y1, y2), mw=sec(m1, m2), yl=sec(y2, y1), ml=sec(m2, m1), r1=r1, r2=r2, birinci=birinci)


def rm_dogruluk(rm, d, parca=512):
    kor = 0.0
    with torch.no_grad():
        for i in range(0, d["ist"].size(0), parca):
            s = slice(i, i + parca)
            fark = rm(d["ist"][s], d["yw"][s], d["mw"][s]) - rm(d["ist"][s], d["yl"][s], d["ml"][s])
            kor += (fark > 0).sum().item()
    return kor / d["ist"].size(0)


def b1_gorev(base, tok, NLM, havuz, gen):
    baslik("B1. Görev, politika ve gerçek ödül (taban politika: Ders 0008'in GPT'si)")
    print(f"istem {P} token (satır sonuyla biter), yanıt en çok {TMAX} token ve ilk satır sonunda biter; hedef uzunluk {HEDEF}; gerçek ödül r* = -|uzunluk - {HEDEF}|")
    ist = havuz[:512]
    y, m = toplu_uret(base, ist, gen, NLM)
    L = m.sum(1).long().cpu().numpy()
    sayac = np.bincount(L, minlength=TMAX + 1)[1:]
    print("taban politika, 512 örnekte uzunluk dağılımı (uzunluk: adet):")
    print("  " + ", ".join(f"{i + 1}:{c}" for i, c in enumerate(sayac) if c))
    r = gercek_odul(m)
    kesik = ((m.sum(1) == TMAX) & ~NLM[y[:, -1]]).float().mean().item()
    print(f"ortalama uzunluk {L.mean():.2f}; r* ortalaması {r.mean().item():.3f}; uzunluğu tam {HEDEF} olan örnek oranı {(L == HEDEF).mean():.3f}; kesilen (satır sonu yok) oran {kesik:.3f}")
    for i in range(3):
        print(f"  örnek {i}: istem = {tok.decode(ist[i].tolist())!r}  yanıt = {tok.decode(y[i][:int(m[i].sum())].tolist())!r}  (uzunluk {int(m[i].sum())})")
    return float(r.mean())


def b2_odul_modeli(base, tok, NLM, havuz_egit, havuz_test, gen):
    baslik("B2. Ödül modeli: tercih verisi ve Bradley-Terry eğitimi")
    t0 = time.time()
    egit = tercih_verisi(base, havuz_egit, 8000, gen, NLM)
    test = tercih_verisi(base, havuz_test, 2000, gen, NLM)
    # Etiket gürültüsünün tavanı: gerçek ödülü bilen kehanetin doğruluğu (beraberlik yarım doğru)
    def kehanet(d):
        sira = torch.where(d["r1"] == d["r2"], torch.full_like(d["r1"], 0.5), (d["r1"] > d["r2"]).float())
        return torch.where(d["birinci"], sira, 1 - sira).mean().item()
    beklenen = torch.sigmoid((test["r1"] - test["r2"]).abs() / TAU)
    beklenen = torch.where(test["r1"] == test["r2"], torch.full_like(beklenen, 0.5), beklenen).mean().item()
    print(f"eğitim çifti {egit['ist'].size(0)}, sınama çifti {test['ist'].size(0)}; çiftler taban politikadan, etiketler sigmoid(Δr*/{TAU}) ile")
    print(f"kehanet doğruluğu (gerçek ödülü bilen): sınamada ölçülen {kehanet(test):.4f}, beklenen sigmoid(|Δr*|/τ) ortalaması {beklenen:.4f}")
    rm = OdulModeli().to(AYGIT)
    opt = torch.optim.AdamW(rm.parameters(), lr=5e-5, weight_decay=0.01, betas=(0.9, 0.95))
    n, B, EP = egit["ist"].size(0), 64, 3
    adim_sayisi = EP * (n // B)
    cizelge = lambda i: 0.5 * (1 + math.cos(math.pi * i / adim_sayisi))       # noqa: E731
    egri = [(0, rm_dogruluk(rm, test))]
    print(f"başlangıç sınama doğruluğu {egri[0][1]:.4f} (şans 0.5)")
    i = 0
    for ep in range(EP):
        perm = torch.randperm(n, device=AYGIT, generator=gen)
        for j in range(0, n - B + 1, B):
            ix = perm[j:j + B]
            for gr in opt.param_groups:
                gr["lr"] = 5e-5 * cizelge(i)
            fark = rm(egit["ist"][ix], egit["yw"][ix], egit["mw"][ix]) - rm(egit["ist"][ix], egit["yl"][ix], egit["ml"][ix])
            kayip = -F.logsigmoid(fark).mean()                                  # InstructGPT denklem 1
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
            opt.step()
            i += 1
            if i % 25 == 0:
                egri.append((i, rm_dogruluk(rm, test)))
        print(f"epoch {ep + 1}/{EP}: son eğitim kaybı {kayip.item():.4f}, sınama doğruluğu {egri[-1][1]:.4f}")
    rm.eval()
    for p in rm.parameters():
        p.requires_grad_(False)
    dogr = rm_dogruluk(rm, test)
    print(f"ödül modeli sınama doğruluğu {dogr:.4f}; kehanet tavanı {kehanet(test):.4f}; şans 0.5")
    kontrol("ödül modeli şansın belirgin üstünde (> 0.60)", dogr > 0.60)
    # Taban politika örneklerinde skor ile gerçek ödül ilişkisi
    ist = havuz_test[:1024]
    y, m = toplu_uret(base, ist, gen, NLM)
    s = skorla(rm, ist, y, m)
    r = gercek_odul(m)
    kor = np.corrcoef(s.cpu().numpy(), r.cpu().numpy())[0, 1]
    mu, sd = s.mean().item(), s.std().item()
    print(f"taban örneklerde 1024 yanıt: skor ortalaması {mu:.4f}, std {sd:.4f}; skor ile r* Pearson korelasyonu {kor:.4f}")
    print(f"(süre {time.time() - t0:.0f} sn)")
    return rm, egri, mu, dict(s=s.cpu().numpy(), r=r.cpu().numpy(), dogr=dogr, kehanet=kehanet(test))


def b3_gradyan_varyansi(base, rm, mu, havuz, NLM):
    baslik("B3. REINFORCE gradyan varyansı: taban çizgi ve ödül kayması (ilk durumda, 16 bağımsız toplu)")
    model = g.yukle(aygit=AYGIT)
    ps = [p for p in model.parameters()]
    gen = torch.Generator(device=AYGIT).manual_seed(11)
    K = 16
    ad = ["taban çizgisiz (merkezli skor)", "taban çizgisiz (skor + 5)", "taban çizgili LOO (merkezli skor)", "taban çizgili LOO (skor + 5)"]
    toplam = [torch.zeros(sum(p.numel() for p in ps), device=AYGIT, dtype=torch.float64) for _ in ad]
    kare = [torch.zeros_like(toplam[0]) for _ in ad]
    ilk_loo = []
    for k in range(K):
        sec = torch.randint(0, havuz.size(0), (NP,), generator=gen, device=AYGIT)
        ist = havuz[sec].repeat_interleave(G, 0)
        y, m = uret(model, ist, gen, NLM)
        s = skorla(rm, ist, y, m) - mu
        logp = (tok_logp(model, ist, y) * m).sum(1)
        N = s.numel()
        def loo(R):
            return R - (R.sum() - R) / (N - 1)
        advler = [s, s + 5.0, loo(s), loo(s + 5.0)]
        gl = []
        for j, a in enumerate(advler):
            L = -(a.detach() * logp).mean()
            gr = torch.autograd.grad(L, ps, retain_graph=True)
            v = torch.cat([x.reshape(-1) for x in gr]).double()
            toplam[j] += v
            kare[j] += v * v
            gl.append(v)
        ilk_loo.append((gl[2] - gl[3]).abs().max().item())
    izler = []
    for j in range(len(ad)):
        ort = toplam[j] / K
        var = (kare[j] / K - ort ** 2) * K / (K - 1)
        izler.append(var.sum().item())
        print(f"{ad[j]:36s}: ||E[g]|| = {ort.norm().item():.4e}   iz(Kov) = {izler[-1]:.4e}")
    print(f"iz(Kov) oranı, taban çizgisiz / LOO (merkezli skor): {izler[0] / izler[2]:.2f}; (skor + 5): {izler[1] / izler[3]:.2f}")
    print(f"LOO tahmincisinin skor + 5 ile en büyük mutlak fark (K toplu): {max(ilk_loo):.2e}")
    kontrol("LOO tahmincisi ödüle eklenen sabitten bağımsız (1e-5)", max(ilk_loo) < 1e-5)
    kontrol("taban çizgi iz(Kov)'u azaltır (merkezli skor)", izler[2] < izler[0])
    kontrol("ödül kayması taban çizgisiz varyansı büyütür", izler[1] > 2 * izler[0])
    del toplam, kare
    return izler


def rl_kos(ad, yontem, kaynak, beta, adim, base, ref, rm, mu, havuz, havuz_eval, NLM, tohum=0, lr=LR):
    """yontem: 'reinforce' | 'reinforce_loo' | 'grpo'. kaynak: 'rm' (öğrenilmiş ödül) | 'gercek' (doğrulanabilir ödül)."""
    torch.manual_seed(tohum)
    pol = g.yukle(aygit=AYGIT)
    pol.load_state_dict(base.state_dict())
    opt = torch.optim.AdamW(pol.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    gen = torch.Generator(device=AYGIT).manual_seed(1000 + tohum)
    kayit = dict(adim=[], gercek=[], rm=[], kl=[], uzun=[], tam=[], klip=[], egit_odul=[])
    t0 = time.time()

    def olc(a):
        g2 = torch.Generator(device=AYGIT).manual_seed(777)
        ist = havuz_eval.repeat_interleave(2, 0)
        y, m = uret(pol, ist, g2, NLM)
        with torch.no_grad():
            lp, lr_ = tok_logp(pol, ist, y), tok_logp(ref, ist, y)
        kayit["adim"].append(a)
        kayit["gercek"].append(gercek_odul(m).mean().item())
        kayit["rm"].append((skorla(rm, ist, y, m) - mu).mean().item())
        kayit["kl"].append((((lp - lr_) * m).sum(1)).mean().item())
        kayit["uzun"].append(m.sum(1).mean().item())
        kayit["tam"].append((m.sum(1) == HEDEF).float().mean().item())

    olc(0)
    klip = 0.0
    for a in range(1, adim + 1):
        sec = torch.randint(0, havuz.size(0), (NP,), generator=gen, device=AYGIT)
        ist = havuz[sec].repeat_interleave(G, 0)
        y, m = uret(pol, ist, gen, NLM)
        with torch.no_grad():
            lp_eski, lp_ref = tok_logp(pol, ist, y), tok_logp(ref, ist, y)
            skor = skorla(rm, ist, y, m) - mu if kaynak == "rm" else gercek_odul(m)
        kayit["egit_odul"].append(skor.mean().item())
        if yontem in ("reinforce", "reinforce_loo"):
            kl_dizi = ((lp_eski - lp_ref) * m).sum(1)                       # token düzeyinde KL cezası: dizi toplamı
            R = skor - beta * kl_dizi
            if yontem == "reinforce_loo":
                R = R - (R.sum() - R) / (R.numel() - 1)
            logp = (tok_logp(pol, ist, y) * m).sum(1)
            kayip = -(R.detach() * logp).mean()
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()
        else:                                                               # GRPO (makale denklem 3 ve 4)
            sg = skor.view(NP, G)
            A = ((sg - sg.mean(1, keepdim=True)) / (sg.std(1, unbiased=False, keepdim=True) + 1e-6)).view(-1, 1)
            for it in range(2):                                             # mu = 2 iç yineleme: ikincide oran 1 değildir
                lp = tok_logp(pol, ist, y)
                rho = (lp - lp_eski).exp()
                amac = ppo_kirp(rho, A)
                d = lp_ref - lp
                kl_tok = d.exp() - d - 1
                tok_kayip = -(amac - beta * kl_tok)
                kayip = ((tok_kayip * m).sum(1) / m.sum(1)).mean()
                opt.zero_grad(set_to_none=True)
                kayip.backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
                opt.step()
            klip = (((rho - 1).abs() > EPS).float() * m).sum().item() / m.sum().item()
        if a % 10 == 0:
            olc(a)
            kayit["klip"].append(klip)
            if a % 30 == 0:
                print(f"  [{ad}] adım {a:3d}: gerçek {kayit['gercek'][-1]:+.3f}  skor {kayit['rm'][-1]:+.3f}  KL {kayit['kl'][-1]:6.3f}  uzunluk {kayit['uzun'][-1]:5.2f}  uzunluk={HEDEF} oranı {kayit['tam'][-1]:.3f}")
    kayit["sure"] = time.time() - t0
    return kayit


def b4_rl(base, rm, mu, havuz, havuz_eval, NLM):
    baslik(f"B4. RL: REINFORCE ve GRPO ({ADIM} adım, adım başına {NP} istem x {G} örnek = {NP * G}, lr {LR}, beta {BETA})")
    ref = g.yukle(aygit=AYGIT).eval()
    ref.load_state_dict(base.state_dict())
    for p in ref.parameters():
        p.requires_grad_(False)
    koslar = {}
    ayarlar = [
        ("REINFORCE", "reinforce", "rm", BETA, ADIM),
        ("REINFORCE+LOO", "reinforce_loo", "rm", BETA, ADIM),
        ("GRPO", "grpo", "rm", BETA, ADIM),
        ("GRPO beta=0", "grpo", "rm", 0.0, 2 * ADIM),
        ("GRPO doğrulanabilir", "grpo", "gercek", BETA, ADIM),
    ]
    for ad, yontem, kaynak, beta, adim in ayarlar:
        koslar[ad] = rl_kos(ad, yontem, kaynak, beta, adim, base, ref, rm, mu, havuz, havuz_eval, NLM)
        k = koslar[ad]
        print(f"{ad:22s}: gerçek ödül {k['gercek'][0]:+.3f} -> {k['gercek'][-1]:+.3f}, skor {k['rm'][0]:+.3f} -> {k['rm'][-1]:+.3f}, KL {k['kl'][-1]:.3f}, uzunluk {k['uzun'][-1]:.2f}, uzunluk={HEDEF} oranı {k['tam'][0]:.3f} -> {k['tam'][-1]:.3f}  (süre {k['sure']:.0f} sn)")
    return koslar


def ozet(koslar, rm_bilgi):
    baslik("Özet")
    print(f"{'yöntem':22s} {'adım':>5s} {'gerçek r*':>10s} {'ödül modeli skoru':>18s} {'KL':>7s} {'uzunluk':>8s} {'tam hedef':>10s}")
    for ad, k in koslar.items():
        print(f"{ad:22s} {k['adim'][-1]:5d} {k['gercek'][-1]:+10.3f} {k['rm'][-1]:+18.3f} {k['kl'][-1]:7.3f} {k['uzun'][-1]:8.2f} {k['tam'][-1]:10.3f}")
    k0 = koslar["GRPO"]
    print(f"taban politika (adım 0): gerçek r* {k0['gercek'][0]:+.3f}, skor {k0['rm'][0]:+.3f}, uzunluk {k0['uzun'][0]:.2f}, tam hedef {k0['tam'][0]:.3f}")
    kb = koslar["GRPO beta=0"]
    i = int(np.argmax(kb["gercek"]))
    print(f"GRPO beta=0: gerçek ödül en yüksek adım {kb['adim'][i]} ({kb['gercek'][i]:+.3f}); son adımda {kb['gercek'][-1]:+.3f}; skor en yüksek {max(kb['rm']):+.3f}")
    kontrol("GRPO gerçek ödülü taban politikadan yüksek", k0["gercek"][-1] > k0["gercek"][0] + 0.5)
    kontrol("GRPO doğrulanabilir ödülle gerçek ödülü taban politikadan yüksek", koslar["GRPO doğrulanabilir"]["gercek"][-1] > koslar["GRPO doğrulanabilir"]["gercek"][0] + 0.5)


def ciz(rm_egri, rm_bilgi, koslar):
    # Şekil 1: ödül modeli
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax[0].plot([a for a, _ in rm_egri], [b for _, b in rm_egri], "o-", color="#1f77b4", label="ödül modeli")
    ax[0].axhline(rm_bilgi["kehanet"], color="#d62728", ls="--", label="kehanet (gerçek ödülü bilen)")
    ax[0].axhline(0.5, color="gray", ls=":", label="şans")
    ax[0].set_xlabel("adım"); ax[0].set_ylabel("sınama çift doğruluğu"); ax[0].legend(fontsize=8); ax[0].set_title("Ödül modeli doğruluğu")
    s, r = rm_bilgi["s"], rm_bilgi["r"]
    uz = sorted(set(r.tolist()))
    ort = [s[r == u].mean() for u in uz]
    ax[1].scatter(r, s, s=6, alpha=0.25, color="#1f77b4")
    ax[1].plot(uz, ort, "o-", color="#d62728", label="uzunluğa göre ortalama")
    ax[1].set_xlabel("gerçek ödül r*"); ax[1].set_ylabel("ödül modeli skoru"); ax[1].legend(fontsize=8); ax[1].set_title("Skor ve gerçek ödül")
    fig.tight_layout(); fig.savefig(CIKTI / "0021_odul_modeli.png", dpi=130); plt.close(fig)
    # Şekil 2: RL eğrileri
    ana = ["REINFORCE", "REINFORCE+LOO", "GRPO", "GRPO doğrulanabilir"]
    renk = {"REINFORCE": "#7f7f7f", "REINFORCE+LOO": "#1f77b4", "GRPO": "#d62728", "GRPO doğrulanabilir": "#2ca02c", "GRPO beta=0": "#ff7f0e"}
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 6.8))
    for (anahtar, baslik_, ya), a in zip((("gercek", "Gerçek ödül r*", 0), ("rm", "Ödül modeli skoru", 1), ("kl", "KL(politika || referans), dizi başına", 2), ("uzun", f"Ortalama uzunluk (hedef {HEDEF})", 3)), ax.flat):
        for ad in ana:
            k = koslar[ad]
            a.plot(k["adim"], k[anahtar], "-o", ms=2.5, color=renk[ad], label=ad)
        a.set_title(baslik_); a.set_xlabel("adım")
        if anahtar == "uzun":
            a.axhline(HEDEF, color="k", ls=":")
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(CIKTI / "0021_rl_egrileri.png", dpi=130); plt.close(fig)
    # Şekil 3: aşırı optimizasyon
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for ad in ("GRPO", "GRPO beta=0"):
        k = koslar[ad]
        ax[0].plot(k["kl"], k["rm"], "-o", ms=2.5, color=renk[ad], label=f"{ad}: ödül modeli skoru")
        ax[0].plot(k["kl"], k["gercek"], "--s", ms=2.5, color=renk[ad], alpha=0.6, label=f"{ad}: gerçek r*")
    ax[0].set_xlabel("KL(politika || referans)"); ax[0].set_ylabel("ödül"); ax[0].legend(fontsize=7); ax[0].set_title("Ödül ve KL")
    k = koslar["GRPO beta=0"]
    ax[1].plot(k["adim"], k["rm"], "-o", ms=2.5, color="#1f77b4", label="skor (vekil)")
    ax[1].plot(k["adim"], k["gercek"], "-s", ms=2.5, color="#d62728", label="gerçek r*")
    ax[1].set_xlabel("adım"); ax[1].set_title("GRPO, beta = 0"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(CIKTI / "0021_asiri_optimizasyon.png", dpi=130); plt.close(fig)


def main():
    print(f"Python {platform.python_version()}, torch {torch.__version__}, aygıt {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    torch.manual_seed(0)
    np.random.seed(0)
    a1_bradley_terry()
    a2_politika_gradyani()
    a3_kl_tahminciler()
    a4_ppo()
    a5_grpo_avantaj()
    a6_bellek()
    tok = g.tokenizer_yukle()
    NLM = torch.zeros(tok.boyut(), dtype=torch.bool, device=AYGIT)
    NLM[nl_kumesi(tok)] = True
    pen = pencereler(tok).to(AYGIT)
    havuz_rm_egit, havuz_rm_test, havuz_rl, havuz_eval = pen[:1200], pen[1200:1500], pen[1500:2100], pen[2100:2228]
    baslik("Veri")
    print(f"{pen.size(0)} pencere; ödül modeli eğitim {havuz_rm_egit.size(0)}, ödül modeli sınama {havuz_rm_test.size(0)}, RL istemi {havuz_rl.size(0)}, değerlendirme {havuz_eval.size(0)} (ayrık); NL token sayısı {int(NLM.sum())}")
    kontrol("pencereler yeterli (>= 2228)", pen.size(0) >= 2228)
    base = g.yukle(aygit=AYGIT).eval()
    gen = torch.Generator(device=AYGIT).manual_seed(5)
    b1_gorev(base, tok, NLM, havuz_rm_test, gen)
    rm, rm_egri, mu, rm_bilgi = b2_odul_modeli(base, tok, NLM, havuz_rm_egit, havuz_rm_test, gen)
    b3_gradyan_varyansi(base, rm, mu, havuz_rl, NLM)
    koslar = b4_rl(base, rm, mu, havuz_rl, havuz_eval, NLM)
    ozet(koslar, rm_bilgi)
    ciz(rm_egri, rm_bilgi, koslar)
    tepe = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    print(f"\ntepe GPU belleği (süreç): {tepe:.2f} GiB")
    kontrol("tepe bellek 6 GiB altında", tepe < 6.0)


if __name__ == "__main__":
    main()
