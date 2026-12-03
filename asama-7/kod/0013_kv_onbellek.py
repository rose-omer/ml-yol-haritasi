"""Ders 0013 — KV önbellek, MQA ve GQA.

Çalıştırma (depo kökünden, GPU kapısıyla):
    python araclar\\gpu_calistir.py asama-7\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-7\\kod\\0013_kv_onbellek.py > asama-7\\kod\\cikti\\0013_cikti.txt
Model: Ders 0008 GPT'sinin (cikti/0008_gpt.pt) ağırlıkları; dikkat katmanı burada yeniden yazılır (G anahtar/değer başlığı,
KV önbellek, kayan pencere, INT8 önbellek). Tek GPU, tohum sabit, 10 dakikadan kısa. Çıktı: cikti/0013_cikti.txt, 0013_*.png.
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
from torch.utils.flop_counter import FlopCounterMode

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
sys.path.insert(0, str(KOD))
gpt8 = import_module("0008_gpt")                   # Ders 0008 (içinde 0007 ve 0002 var)
d7 = gpt8.d7                                       # Ders 0007: RMSNorm, SwiGLU, rope, flop_sayaci
torch.set_default_dtype(torch.float32)
CIKTI = gpt8.CIKTI
AYGIT = gpt8.AYGIT
baslik = gpt8.baslik
T_BAG = gpt8.T_BAGLAM


def dogru(ad, kosul, ayrinti=""):
    print(f"{ad}{': ' + ayrinti if ayrinti else ''} {'GEÇTİ' if kosul else 'KALDI'}")
    assert kosul, ad


def senk():
    if AYGIT == "cuda":
        torch.cuda.synchronize()


def zaman(f, tekrar=2):
    f()
    senk()
    en_iyi = 1e9
    for _ in range(tekrar):
        senk()
        t0 = time.perf_counter()
        f()
        senk()
        en_iyi = min(en_iyi, time.perf_counter() - t0)
    return en_iyi


def mib(b):
    return b / 2**20


# ================================================================ dikkat: G anahtar/değer başlığı, önbellek
def grup_dikkat(q, K, V, maske=None, nedensel=False):
    """Gruplanmış dikkat, genişletmeden. q: (B, h, T, dh); K, V: (B, G, Tk, dh). h = G r; baş i, grup i // r'dir.
    Sorguları (B, G, r, T, dh) olarak görür: her grubun K'si r sorgu başı için BİR kez okunur."""
    B, h, T, dh = q.shape
    G, Tk = K.size(1), K.size(2)
    q5 = q.reshape(B, G, h // G, T, dh)
    s = torch.einsum("bgrtd,bgkd->bgrtk", q5, K) / math.sqrt(dh)
    if nedensel:
        maske = torch.ones(T, Tk, dtype=torch.bool, device=q.device).tril()
    if maske is not None:
        s = s.masked_fill(~maske, float("-inf"))
    return torch.einsum("bgrtk,bgkd->bgrtd", s.softmax(-1), V).reshape(B, h, T, dh)


class KVOnbellek:
    """Katman başına ön ayrılmış K ve V tamponu (B, G, kapasite, dh). Anahtar RoPE ile DÖNDÜRÜLMÜŞ saklanır.
    pencere verilirse halka tamponu (kapasite = pencere); nicem=True ise INT8 + (token, grup) başına ölçek."""

    def __init__(self, M, B, G, dh, T_max, aygit, dtype=torch.float32, nicem=False, pencere=None):
        self.nicem, self.pencere, self.uzunluk = nicem, pencere, 0
        self.kap = pencere if pencere else T_max
        kd = torch.int8 if nicem else dtype
        sek = (B, G, self.kap, dh)
        self.K = [torch.zeros(sek, dtype=kd, device=aygit) for _ in range(M)]
        self.V = [torch.zeros(sek, dtype=kd, device=aygit) for _ in range(M)]
        self.sK = [torch.ones(B, G, self.kap, 1, device=aygit) for _ in range(M)] if nicem else None
        self.sV = [torch.ones(B, G, self.kap, 1, device=aygit) for _ in range(M)] if nicem else None

    def bayt(self):
        t = self.K + self.V + (self.sK + self.sV if self.nicem else [])
        return sum(x.numel() * x.element_size() for x in t)

    def _yaz(self, tampon, olcek, x, yer):
        if self.nicem:
            s = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
            tampon[:, :, yer] = (x / s).round().clamp(-127, 127).to(torch.int8)
            olcek[:, :, yer] = s
        else:
            tampon[:, :, yer] = x

    def _oku(self, tampon, olcek, n):
        x = tampon[:, :, :n]
        return x.float() * olcek[:, :, :n] if self.nicem else x

    def ekle(self, l, k, v):
        """k, v: (B, G, T, dh), yeni token'lar. Dönen: dikkatin okuyacağı K, V."""
        T, P = k.size(2), self.uzunluk
        sk = self.sK[l] if self.nicem else None
        sv = self.sV[l] if self.nicem else None
        if self.pencere is None:
            yer = slice(P, P + T)
            self._yaz(self.K[l], sk, k, yer)
            self._yaz(self.V[l], sv, v, yer)
            return self._oku(self.K[l], sk, P + T), self._oku(self.V[l], sv, P + T)
        W = self.pencere
        assert T == 1 or P == 0, "pencereli önbellekte ön doldurma boş önbelleğe yapılır"
        yer = (torch.arange(P, P + T, device=k.device)[-W:]) % W        # mutlak konum mod W
        self._yaz(self.K[l], sk, k[:, :, -W:], yer)
        self._yaz(self.V[l], sv, v[:, :, -W:], yer)
        if T > 1:
            return k, v                                                # ön doldurma: taze K, V (bant maskesiyle)
        n = min(P + 1, W)
        return self._oku(self.K[l], sk, n), self._oku(self.V[l], sv, n)   # sıra önemsiz: konum RoPE'ta


class GQADikkat(nn.Module):
    """RoPE'li nedensel dikkat, h sorgu başı, G anahtar/değer başı (G = h: MHA, G = 1: MQA). Sapma yok."""

    def __init__(self, d, h, G, T_max=4096, b=10000.0):
        super().__init__()
        assert d % h == 0 and h % G == 0
        self.d, self.h, self.G, self.dh, self.r = d, h, G, d // h, h // G
        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, G * self.dh, bias=False)
        self.W_v = nn.Linear(d, G * self.dh, bias=False)
        self.W_o = nn.Linear(d, d, bias=False)
        cos, sin = d7.rope_onbellek(T_max, self.dh, b)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x, onb=None, katman=0, ofset=0, pencere=None, genislet="sdpa"):
        B, T, d = x.shape
        q = self.W_q(x).view(B, T, self.h, self.dh).transpose(1, 2)        # (B, h, T, dh)
        k = self.W_k(x).view(B, T, self.G, self.dh).transpose(1, 2)        # (B, G, T, dh)
        v = self.W_v(x).view(B, T, self.G, self.dh).transpose(1, 2)
        cos, sin = self.cos[ofset:ofset + T], self.sin[ofset:ofset + T]
        q, k = d7.rope(q, cos, sin), d7.rope(k, cos, sin)                   # konum: ofset + 0..T-1
        P = 0
        if onb is None:
            K, V = k, v
        else:
            P = onb.uzunluk
            K, V = onb.ekle(katman, k, v)
            pencere = onb.pencere
        Tk = K.size(2)
        maske, nedensel = None, False
        if T > 1:
            if P == 0 and pencere is None:
                nedensel = True
            else:
                i = torch.arange(T, device=x.device)[:, None] + P
                j = torch.arange(Tk, device=x.device)[None, :]
                maske = j <= i
                if pencere:
                    maske &= j > i - pencere
        if genislet == "sdpa":
            o = F.scaled_dot_product_attention(q, K, V, attn_mask=maske, is_causal=nedensel, enable_gqa=self.G != self.h)
        elif genislet == "tekrar":
            o = F.scaled_dot_product_attention(q, K.repeat_interleave(self.r, 1), V.repeat_interleave(self.r, 1),
                                               attn_mask=maske, is_causal=nedensel)
        else:
            o = grup_dikkat(q, K, V, maske, nedensel)
        return self.W_o(o.transpose(1, 2).reshape(B, T, d))


class Blok(nn.Module):
    def __init__(self, d, h, G, h_ff):
        super().__init__()
        self.norm1, self.norm2 = d7.RMSNorm(d), d7.RMSNorm(d)
        self.attn = GQADikkat(d, h, G)
        self.ffn = d7.SwiGLU(d, h_ff)


class KVGPT(nn.Module):
    """Ders 0008 GPT'si ile aynı yapı (gömme, pre-norm blok, SwiGLU, bağlı baş); dikkatte G anahtar/değer başı ve KV önbellek."""

    def __init__(self, V, d, h, M, G, h_ff=None, dropout=0.0):
        super().__init__()
        self.cfg = dict(V=V, d=d, h=h, M=M, G=G)
        h_ff = h_ff or d7.swiglu_gizli(d)
        self.emb = nn.Embedding(V, d)
        self.bloklar = nn.ModuleList(Blok(d, h, G, h_ff) for _ in range(M))
        self.son_norm = d7.RMSNorm(d)
        self.bas = nn.Linear(d, V, bias=False)
        self.bas.weight = self.emb.weight
        self.p = dropout

    def _d(self, x):
        return F.dropout(x, self.p, self.training) if self.p > 0 else x

    def forward(self, idx, hedef=None, onb=None, ofset=None, pencere=None, genislet="sdpa"):
        of = (onb.uzunluk if onb is not None else 0) if ofset is None else ofset
        x = self._d(self.emb(idx))
        for l, b in enumerate(self.bloklar):
            x = x + self._d(b.attn(b.norm1(x), onb, l, of, pencere, genislet))
            x = x + self._d(b.ffn(b.norm2(x)))
        if onb is not None:
            onb.uzunluk += idx.size(1)
        logit = self.bas(self.son_norm(x))
        if hedef is None:
            return logit
        return logit, F.cross_entropy(logit.float().view(-1, logit.size(-1)), hedef.reshape(-1))

    @classmethod
    def gptden(cls, gpt, G, yontem="ortalama", dropout=0.0, tohum=0):
        """Ders 0008 GPT'sinden G anahtar/değer başlı model. yontem: 'ortalama' (GQA makalesi, Şekil 1), 'ilk', 'rastgele'."""
        c = gpt.cfg
        d, h, M = c["d"], c["h"], c["M"]
        dh, r = d // h, h // G
        h_ff = gpt.bloklar[0].ffn.W1.out_features
        m = cls(c["V"], d, h, M, G, h_ff, dropout).to(gpt.emb.weight.device)
        gen = torch.Generator().manual_seed(tohum)
        with torch.no_grad():
            m.emb.weight.copy_(gpt.emb.weight)
            m.son_norm.g.copy_(gpt.son_norm.g)
            for a, b in zip(m.bloklar, gpt.bloklar):
                a.norm1.g.copy_(b.norm1.g)
                a.norm2.g.copy_(b.norm2.g)
                for ad in ("W1", "W2", "W3"):
                    getattr(a.ffn, ad).weight.copy_(getattr(b.ffn, ad).weight)
                Wq, Wk, Wv = b.attn.W_qkv.weight.split(d, 0)
                a.attn.W_q.weight.copy_(Wq)
                a.attn.W_o.weight.copy_(b.attn.W_o.weight)
                for W, hedef in ((Wk, a.attn.W_k), (Wv, a.attn.W_v)):
                    Wb = W.reshape(G, r, dh, d)                              # satır = baş * dh + j; baş = grup * r + k
                    if yontem == "ortalama":
                        yeni = Wb.mean(1)
                    elif yontem == "ilk":
                        yeni = Wb[:, 0]
                    else:
                        yeni = (torch.randn(G, dh, d, generator=gen) * 0.02).to(W.device)
                    hedef.weight.copy_(yeni.reshape(G * dh, d))
        return m


def sayi(m):
    return sum(p.numel() for p in m.parameters())


# ================================================================ üretim döngüleri (açgözlü)
@torch.no_grad()
def uret_onbelleksiz(model, idx, n):
    """Her adımda bütün önek yeniden hesaplanır (Ders 0008, 0012)."""
    for _ in range(n):
        idx = torch.cat([idx, model(idx)[:, -1].argmax(-1, keepdim=True)], 1)
    return idx


def onbellek_kur(model, B, T_max, **kw):
    c = model.cfg
    return KVOnbellek(c["M"], B, c["G"], c["d"] // c["h"], T_max, AYGIT, **kw)


@torch.no_grad()
def uret_onbellekli(model, idx, n, genislet="sdpa", **kw):
    """Ön doldurma: bütün istem tek ileri geçişte. Kod çözme: her adımda tek token, K ve V önbellekten."""
    onb = onbellek_kur(model, idx.size(0), idx.size(1) + n, **kw)
    logit = model(idx, onb=onb, genislet=genislet)[:, -1]
    for adim in range(n):
        sonraki = logit.argmax(-1, keepdim=True)
        idx = torch.cat([idx, sonraki], 1)
        if adim < n - 1:
            logit = model(sonraki, onb=onb, genislet=genislet)[:, -1]
    return idx, onb


# ================================================================ bölümler
def bolum_kurulum():
    baslik("1. Kurulum: Ders 0008 GPT'si, veri, tokenizer")
    print(f"Python {platform.python_version()}, torch {torch.__version__}, aygıt {torch.cuda.get_device_name(0)}")
    tok = gpt8.tokenizer_yukle()
    gpt = gpt8.yukle(aygit=AYGIT).eval()
    egitim = np.memmap(CIKTI / "0008_egitim.bin", dtype=np.uint16, mode="r")
    dogr = np.memmap(CIKTI / "0008_dogrulama.bin", dtype=np.uint16, mode="r")
    c = gpt.cfg
    print(f"model: {sayi(gpt):,} parametre; V={c['V']}, d={c['d']}, h={c['h']}, d_k={c['d'] // c['h']}, M={c['M']}, "
          f"h_ff={gpt.bloklar[0].ffn.W1.out_features}, bağlam {T_BAG}")
    print(f"doğrulama kaybı (bfloat16 autocast, Ders 0008 ile aynı) {gpt8.dogrulama_kaybi(gpt, dogr, T_BAG):.4f}")
    return tok, gpt, egitim, dogr


def bolum_elle():
    baslik("2. Elle örnek: tek başlık, d_k=2, 3 token; önbelleksiz ve önbellekli")
    Q = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], dtype=torch.float64)
    K = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], dtype=torch.float64)
    V = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], dtype=torch.float64)
    s = Q @ K.T / math.sqrt(2)
    s = s.masked_fill(~torch.ones(3, 3, dtype=torch.bool).tril(), float("-inf"))
    tam = s.softmax(-1) @ V
    print(f"nedensel dikkat, tek geçiş: çıkış satırları\n{tam}")
    skor_onbelleksiz, skor_onbellekli = 0, 0
    kv_onbelleksiz, kv_onbellekli = 0, 0
    Kc, Vc = torch.zeros(0, 2, dtype=torch.float64), torch.zeros(0, 2, dtype=torch.float64)
    for t in range(1, 4):
        Kc, Vc = torch.cat([Kc, K[t - 1:t]]), torch.cat([Vc, V[t - 1:t]])
        sk = (Q[t - 1] @ Kc.T) / math.sqrt(2)
        e = sk.exp()
        p = e / e.sum()
        o = p @ Vc
        print(f"adım {t}: önbellek K, V {t} satır; skor = q_{t}·K^T/√2 = {[round(float(x), 4) for x in sk]}; "
              f"exp = {[round(float(x), 4) for x in e]}, toplam {float(e.sum()):.4f}")
        print(f"   ağırlık = {[round(float(x), 4) for x in p]}; çıkış = {[round(float(x), 4) for x in o]}; "
              f"tek geçişin {t}. satırı = {[round(float(x), 4) for x in tam[t - 1]]}; fark {float((o - tam[t - 1]).abs().max()):.1e}")
        assert torch.allclose(o, tam[t - 1])
        skor_onbelleksiz += t * t          # her adımda t x t skor matrisi (yoğun)
        skor_onbellekli += t               # her adımda 1 x t skor satırı
        kv_onbelleksiz += t                # her adımda t token'ın K ve V izdüşümü
        kv_onbellekli += 1
    print(f"hesaplanan skor sayısı (3 adım): önbelleksiz {skor_onbelleksiz} = 1+4+9, önbellekli {skor_onbellekli} = 1+2+3")
    print(f"K ve V izdüşümü yapılan token sayısı: önbelleksiz {kv_onbelleksiz} = 1+2+3, önbellekli {kv_onbellekli} = 3 (adım başına 1)")
    for n in (3, 128, 1024):
        a, b = n * (n + 1) * (2 * n + 1) // 6, n * (n + 1) // 2
        print(f"n={n}: Σt² = {a:,}, Σt = {b:,}, oran {a / b:.1f} = (2n+1)/3 = {(2 * n + 1) / 3:.1f}")
    dogru("elle örnek: her adımın önbellekli çıkışı tek geçişin satırıyla aynı", True)


def bolum_dogrulama(gpt, tok, dogr):
    baslik("3. Doğrulama: KVGPT(G=h) = Ders 0008 GPT'si; önbellekli = önbelleksiz")
    m = KVGPT.gptden(gpt, gpt.cfg["h"]).eval()
    x = torch.from_numpy(dogr[2000:2000 + 128].astype(np.int64))[None].to(AYGIT)
    with torch.no_grad():
        fark0 = float((m(x) - gpt(x)).abs().max())
    print(f"KVGPT(G=6) ile gpt8.GPT logit farkı: {fark0:.2e}")
    dogru("KVGPT(G=h) = GPT (eşik 1e-4)", fark0 < 1e-4)
    # teacher forcing: 48 token ön doldurma, kalan 80 token tek tek
    with torch.no_grad():
        tam = m(x)
        onb = onbellek_kur(m, 1, 128)
        lg = [m(x[:, :48], onb=onb)]
        for t in range(48, 128):
            lg.append(m(x[:, t:t + 1], onb=onb))
        lg = torch.cat(lg, 1)
    fark = float((lg - tam).abs().max())
    print(f"önbellekli (48 ön doldurma + 80 kod çözme) ile tek geçiş logit farkı: {fark:.2e}; önbellek uzunluğu {onb.uzunluk}")
    dogru("önbellekli logit = tam geçiş logit (eşik 1e-4)", fark < 1e-4)
    # açgözlü üretim
    istemler = ["ROMEO:", "To be, or not", "The king", "First Citizen:\nBefore we proceed"]
    esit_say = 0
    for ist in istemler:
        ids = torch.tensor([tok.encode(ist)], device=AYGIT)
        a = uret_onbelleksiz(m, ids, 200)
        b, _ = uret_onbellekli(m, ids, 200)
        ayni = bool((a == b).all())
        esit_say += ayni
        print(f"istem {ist!r:30} ({ids.size(1)} token) + 200 token: önbelleksiz = önbellekli {ayni}")
    dogru(f"açgözlü üretim, B=1: {esit_say}/4 istemde token token aynı", esit_say == 4)
    ids = torch.stack([torch.from_numpy(dogr[1000 + 50 * i:1008 + 50 * i].astype(np.int64)) for i in range(8)]).to(AYGIT)
    a = uret_onbelleksiz(m, ids, 200)
    b, _ = uret_onbellekli(m, ids, 200)
    dogru("açgözlü üretim, B=8 (8 istem x 8 token + 200): aynı", bool((a == b).all()),
          f"eşleşen dizi {(a == b).all(1).sum().item()}/8")
    print("örnek (önbellekli, açgözlü, 'ROMEO:' + 60 token):")
    ids = torch.tensor([tok.encode("ROMEO:")], device=AYGIT)
    o, _ = uret_onbellekli(m, ids, 60)
    print("  " + tok.decode(o[0].tolist()).replace("\n", " | "))
    return m


def bolum_flop(m):
    baslik("4. FLOP: adım başına maliyet O(T²) -> O(T)")
    c = m.cfg
    V, d, M, h_ff = c["V"], c["d"], c["M"], m.bloklar[0].ffn.W1.out_features
    N = M * (4 * d * d + 3 * d * h_ff)

    def decode_flop(t):                        # t = dikkatin gördüğü anahtar sayısı (geçmiş + yeni)
        return 2 * N + 4 * M * t * d + 2 * d * V

    print("t | tam geçiş FLOP (ölçülen) | formül | kod çözme adımı FLOP (ölçülen) | formül | oran")
    for t in (64, 128, 256):
        x = torch.randint(0, V, (1, t), device=AYGIT)
        with torch.no_grad():
            with FlopCounterMode(display=False) as fc:
                m(x)
            tam = fc.get_total_flops()
            onb = onbellek_kur(m, 1, t)
            m(x[:, :t - 1], onb=onb)
            with FlopCounterMode(display=False) as fc:
                m(x[:, t - 1:], onb=onb)
            adim = fc.get_total_flops()
        formul_tam = d7.flop_sayaci(V, d, M, h_ff, t)[1]
        print(f"{t:3d} | {tam:>15,} | {formul_tam:>15,} | {adim:>12,} | {decode_flop(t):>12,} | {tam / adim:.1f}")
        dogru(f"t={t}: ölçülen = formül (tam geçiş ve kod çözme adımı)", tam == formul_tam and adim == decode_flop(t))
    print("n token üretim toplamı (1 token'lık istemden; ön doldurma 1 token):")
    for n in (128, 512, 1024):
        top_onbelleksiz = sum(d7.flop_sayaci(V, d, M, h_ff, t)[1] for t in range(1, n + 1))
        top_onbellekli = sum(decode_flop(t) for t in range(1, n + 1))
        print(f"n={n:5d}: önbelleksiz {top_onbelleksiz / 1e9:10.2f} GFLOP; önbellekli {top_onbellekli / 1e9:8.2f} GFLOP; oran {top_onbelleksiz / top_onbellekli:.1f}")
    # gerçek üretim sayacı
    ids = torch.randint(0, V, (1, 1), device=AYGIT)
    with FlopCounterMode(display=False) as fc:
        uret_onbellekli(m, ids, 128)
    olc = fc.get_total_flops()
    kuram = sum(decode_flop(t) for t in range(1, 129))
    print(f"n=128 gerçek üretim döngüsü (1 ön doldurma + 127 kod çözme): ölçülen {olc:,}; formül Σ_t=1..128 {kuram:,}")
    dogru("üretim döngüsü FLOP = formül", olc == kuram)


def bolum_hiz(m):
    baslik("5. Hız: token/s, ön doldurma ve kod çözme")
    V = m.cfg["V"]
    sonuc = {}
    for B, ns in ((1, (32, 64, 128, 256, 512, 1024)), (16, (32, 64, 128, 256, 512))):
        print(f"--- B={B}, 8 token'lık istemden n token (açgözlü, float32) ---")
        ids = torch.randint(0, V, (B, 8), device=AYGIT)
        satir = []
        for n in ns:
            t_a = zaman(lambda: uret_onbelleksiz(m, ids, n), 1)
            t_b = zaman(lambda: uret_onbellekli(m, ids, n), 2)
            satir.append((n, B * n / t_a, B * n / t_b))
            print(f"n={n:5d}: önbelleksiz {t_a:7.3f} s ({B * n / t_a:9.0f} token/s); önbellekli {t_b:7.3f} s ({B * n / t_b:9.0f} token/s); "
                  f"hızlanma {t_a / t_b:5.2f}")
        sonuc[B] = satir
    print("--- ön doldurma ve kod çözme adımı (B=1, B=32), önbellek uzunluğu 255 ---")
    for B in (1, 32):
        x = torch.randint(0, V, (B, 256), device=AYGIT)
        onb = onbellek_kur(m, B, 256)
        with torch.no_grad():
            def doldur():
                onb.uzunluk = 0
                return m(x, onb=onb)

            def bir_adim():
                onb.uzunluk = 255
                return m(x[:, 255:], onb=onb)
            t_pre = zaman(doldur, 3)
            t_dec = zaman(bir_adim, 20)
        print(f"B={B:2d}: ön doldurma 256 token {t_pre * 1e3:7.2f} ms ({B * 256 / t_pre:9.0f} token/s); "
              f"kod çözme 1 adım {t_dec * 1e3:6.2f} ms ({B / t_dec:7.0f} token/s)")
    print("Not: model küçük (11 M); kod çözme adımı çekirdek başlatma ve Python yüküyle sınırlı, bellek bant genişliğiyle değil (Bölüm 7).")
    return sonuc


def bolum_bellek(m):
    baslik("6. Önbellek belleği: formül, ölçüm, 7B ölçeği")
    c = m.cfg
    M, h, dh = c["M"], c["h"], c["d"] // c["h"]
    print("formül: bayt = 2 · M · G · d_k · T · B · bayt/eleman (2: K ve V)")
    for G in (6, 3, 2, 1):
        for T, B in ((256, 1), (256, 16)):
            onb = KVOnbellek(M, B, G, dh, T, AYGIT)
            kuram = 2 * M * G * dh * T * B * 4
            print(f"G={G} (h/G={h // G}), T={T}, B={B:2d}, float32: ölçülen {onb.bayt():>12,} B = {mib(onb.bayt()):7.2f} MiB; formül {kuram:>12,}")
            assert onb.bayt() == kuram
    dogru("ölçülen bayt = formül (8 kombinasyon)", True)
    print("--- LLaMA-7B ölçekli yapılandırma: M=32, d=4096, h=32, d_k=128, h_ff=11008, V=32000 (yaygın yapılandırma; derste varsayım) ---")
    M7, d7_, h7, dk, hff7, V7 = 32, 4096, 32, 128, 11008, 32000
    ag = M7 * (4 * d7_ * d7_ + 3 * d7_ * hff7) + 2 * V7 * d7_ + (2 * M7 + 1) * d7_
    print(f"parametre {ag:,} ({ag / 1e9:.3f} milyar); fp16 ağırlık {ag * 2:,} B = {ag * 2 / 2**30:.2f} GiB")
    for ad, G in (("MHA (G=32)", 32), ("GQA-8", 8), ("GQA-4", 4), ("MQA (G=1)", 1)):
        tok_basi = 2 * M7 * G * dk * 2
        t4k = tok_basi * 4096
        print(f"{ad:11}: token başına {tok_basi:>9,} B ({tok_basi / 1024:7.1f} KiB); T=4096, B=1: {t4k / 2**30:6.3f} GiB; "
              f"B=16: {16 * t4k / 2**30:7.2f} GiB; MHA'ya oran {32 / G:4.1f}")
    mha_seq = 2 * M7 * 32 * dk * 4096 * 2
    print(f"önbellek = ağırlık eşitliği: MHA, T=4096 için B = {ag * 2 / mha_seq:.2f} dizi; GQA-8 için B = {ag * 2 / (mha_seq // 4):.2f}")
    print("--- MLA fikri: K ve V yerine ortak gizil vektör c (boyut d_c) saklanır; K = c W_UK, V = c W_UV (çıkarımda yeniden kurulur) ---")
    for dc in (512, 1024):
        print(f"d_c={dc}: token başına {dc} eleman; MHA 2·h·d_k = {2 * 32 * dk} eleman; oran {2 * 32 * dk / dc:.1f}; GQA-8 2·8·d_k = {2 * 8 * dk}")
    print("--- küçük modelde aynı hesap (bu dersin modeli): G=6 MHA, G=2, G=1 ---")
    for G in (6, 3, 2, 1):
        print(f"G={G}: token başına {2 * M * G * dh * 4:,} B (float32); T=256: {2 * M * G * dh * 4 * 256 / 2**20:.2f} MiB")
    return ag


def bolum_yogunluk():
    baslik("7. Aritmetik yoğunluk ve bellek bant genişliği (ölçüm)")
    dev = AYGIT
    n = 8192
    a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    t = zaman(lambda: a @ b, 5)
    tflops = 2 * n**3 / t / 1e12
    del a, b
    x = torch.empty(256 * 2**20 // 2, device=dev, dtype=torch.float16)
    y = torch.empty_like(x)
    t = zaman(lambda: y.copy_(x), 10)
    bw = 2 * x.numel() * 2 / t
    del x, y
    ridge = tflops * 1e12 / bw
    print(f"matris çarpımı 8192³ bfloat16: {tflops:.1f} TFLOP/s; kopyalama (256 MiB fp16, oku+yaz): {bw / 1e9:.0f} GB/s; "
          f"köşe noktası (ridge) = {ridge:.0f} FLOP/bayt")
    print("aritmetik yoğunluk (FLOP/bayt, fp16, yalnız ağırlık ve K, V okuması):")
    print("  doğrusal katman, N token: 2·N·d² FLOP / (2·d² bayt) = N FLOP/bayt  -> ön doldurma N = B·T büyük; kod çözme N = B")
    for N in (1, 16, 64, 256, 4096):
        print(f"    N={N:5d}: {N:5d} FLOP/bayt {'< köşe: bellek sınırlı' if N < ridge else '>= köşe: hesap sınırlı'}")
    print("  kod çözme dikkati: 4·h·d_k·T FLOP / (2·G·d_k·T·2 bayt) = h/G FLOP/bayt")
    for G in (32, 8, 4, 1):
        print(f"    h=32, G={G:2d}: {32 / G:4.1f} FLOP/bayt")
    # mikro ölçüm: tek katmanın kod çözme dikkati
    print("--- kod çözme dikkati, tek katman, h=32, d_k=128, fp16, B=8, 1 sorgu ---")
    h, dk, B = 32, 128, 8
    sonuc = {}
    Ts = (1024, 2048, 4096, 8192)
    for ad, G, tur in (("MHA grup", 32, "grup"), ("GQA-8 grup", 8, "grup"), ("MQA grup", 1, "grup"),
                       ("GQA-8 sdpa(enable_gqa)", 8, "sdpa"), ("GQA-8 repeat_interleave+sdpa", 8, "tekrar")):
        satir = []
        for T in Ts:
            q = torch.randn(B, h, 1, dk, device=dev, dtype=torch.float16)
            K = torch.randn(B, G, T, dk, device=dev, dtype=torch.float16)
            V = torch.randn(B, G, T, dk, device=dev, dtype=torch.float16)
            if tur == "grup":
                f = lambda: grup_dikkat(q, K, V)                                            # noqa: E731
            elif tur == "sdpa":
                f = lambda: F.scaled_dot_product_attention(q, K, V, enable_gqa=True)        # noqa: E731
            else:
                f = lambda: F.scaled_dot_product_attention(q, K.repeat_interleave(h // G, 1), V.repeat_interleave(h // G, 1))  # noqa: E731
            sure = zaman(lambda: [f() for _ in range(20)], 3) / 20
            kv = K.numel() * 2 * 2
            satir.append((T, sure, kv))
            del q, K, V
        sonuc[ad] = satir
        print(f"{ad:30}: " + "; ".join(f"T={T}: {s * 1e6:7.1f} µs ({kv / s / 1e9:5.0f} GB/s okuma)" for T, s, kv in satir))
    for T_i, T in enumerate(Ts):
        mha, g8, mqa = sonuc["MHA grup"][T_i][1], sonuc["GQA-8 grup"][T_i][1], sonuc["MQA grup"][T_i][1]
        print(f"T={T}: süre oranı MHA/GQA-8 = {mha / g8:.2f} (bayt oranı 4), MHA/MQA = {mha / mqa:.2f} (bayt oranı 32)")
    # alt sınır modeli
    print("--- kod çözme adımı alt sınırı: (ağırlık + B · önbellek) / bant genişliği, 7B ölçeği, T=4096, fp16 ---")
    ag = 6738415616
    print(f"(bant genişliği: yukarıda ölçülen kopyalama {bw / 1e9:.0f} GB/s; ağırlık {ag * 2 / 1e9:.2f} GB; bir adım bütün ağırlığı bir kez okur)")
    for ad, G in (("MHA", 32), ("GQA-8", 8), ("MQA", 1)):
        kv = 2 * 32 * G * 128 * 4096 * 2
        for B in (1, 16, 32):
            t = (ag * 2 + B * kv) / bw
            print(f"{ad:6} B={B:2d}: adım ≥ {t * 1e3:7.2f} ms; dizi başına ≤ {1 / t:6.1f} token/s; toplam ≤ {B / t:7.1f} token/s; önbellek payı %{100 * B * kv / (ag * 2 + B * kv):4.1f}")
    return sonuc, tflops, bw, ridge


def bolum_rope(gpt, m):
    baslik("8. RoPE ile önbellek: döndürülmüş anahtar, konum ofseti, ortalamayla değişme")
    x = torch.randint(0, m.cfg["V"], (1, 64), device=AYGIT)
    with torch.no_grad():
        tam = m(x)
        onb = onbellek_kur(m, 1, 64)
        a = [m(x[:, :32], onb=onb)]
        for t in range(32, 64):
            a.append(m(x[:, t:t + 1], onb=onb))
        dogru_ofset = float((torch.cat(a, 1) - tam).abs().max())
        onb = onbellek_kur(m, 1, 64)
        b = [m(x[:, :32], onb=onb)]
        for t in range(32, 64):
            b.append(m(x[:, t:t + 1], onb=onb, ofset=0))                 # HATA: yeni token her seferinde konum 0
        yanlis = torch.cat(b, 1)
        yanlis_fark = float((yanlis[:, 32:] - tam[:, 32:]).abs().max())
    print(f"doğru konum ofseti (ofset = önbellek uzunluğu): en büyük logit farkı {dogru_ofset:.2e}")
    print(f"yanlış ofset (her kod çözme adımında 0): en büyük logit farkı {yanlis_fark:.3f}")
    dogru("doğru ofset eşit, yanlış ofset bozar", dogru_ofset < 1e-4 and yanlis_fark > 0.1)
    # anahtar saklama: dönmüş K'nın göreli konum özelliği, RoPE doğrusal -> ortalama ile değişir
    cos, sin = d7.rope_onbellek(16, 64)
    cos, sin = cos.to(AYGIT), sin.to(AYGIT)
    k1, k2 = torch.randn(1, 1, 16, 64, device=AYGIT), torch.randn(1, 1, 16, 64, device=AYGIT)
    ort_sonra = d7.rope((k1 + k2) / 2, cos, sin)
    ort_once = (d7.rope(k1, cos, sin) + d7.rope(k2, cos, sin)) / 2
    f = float((ort_sonra - ort_once).abs().max())
    print(f"RoPE doğrusal: R(ortalama(k1,k2)) ile ortalama(R k1, R k2) farkı {f:.2e}")
    dogru("başlık ortalaması ile RoPE sırası değişmez (eşik 1e-5)", f < 1e-5)


def bolum_gqa(gpt, tok, egitim, dogr):
    baslik("9. GQA: şekiller, repeat_interleave, eşdeğerlikler")
    # elle örnek: h=4, G=2, d_k=2, 2 anahtar
    print("--- elle örnek: h=4 sorgu başı, G=2 anahtar/değer başı, d_k=2, 2 anahtar, tek sorgu konumu ---")
    q = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [1., -1.]], dtype=torch.float64)[None, :, None, :]      # (1, 4, 1, 2)
    K = torch.tensor([[[1., 0.], [0., 1.]], [[1., 1.], [1., -1.]]], dtype=torch.float64)[None]               # (1, 2, 2, 2)
    V = torch.tensor([[[1., 0.], [0., 1.]], [[2., 0.], [0., 4.]]], dtype=torch.float64)[None]
    print(f"grup eşlemesi: baş i -> grup i // r, r = h/G = 2: {[i // 2 for i in range(4)]}")
    ref = []
    for i in range(4):
        gI = i // 2
        sk = (q[0, i, 0] @ K[0, gI].T) / math.sqrt(2)
        p = sk.softmax(-1)
        ref.append(p @ V[0, gI])
        print(f"baş {i}: grup {gI}; skor {[round(float(x), 4) for x in sk]}; ağırlık {[round(float(x), 4) for x in p]}; çıkış {[round(float(x), 4) for x in ref[-1]]}")
    ref = torch.stack(ref)[None, :, None, :]
    a = F.scaled_dot_product_attention(q, K.repeat_interleave(2, 1), V.repeat_interleave(2, 1))
    b = grup_dikkat(q, K, V)
    c = F.scaled_dot_product_attention(q, K, V, enable_gqa=True)
    print(f"repeat_interleave ile K'nın baş sırası (grup 0, 0, 1, 1): {K.repeat_interleave(2, 1)[0, :, 0, 0].tolist()} (K[b,:,0,0] ilk bileşen)")
    print(f"elle = repeat_interleave: {float((a - ref).abs().max()):.1e}; elle = grup einsum: {float((b - ref).abs().max()):.1e}; elle = sdpa(enable_gqa): {float((c - ref).abs().max()):.1e}")
    assert torch.allclose(a, ref) and torch.allclose(b, ref) and torch.allclose(c, ref)
    dogru("üç uygulama elle hesapla aynı", True)
    # gerçek modelde: üç genişletme yolu aynı çıkış mı
    x = torch.from_numpy(dogr[3000:3000 + 96].astype(np.int64))[None].to(AYGIT)
    with torch.no_grad():
        for G in (3, 1):
            mm = KVGPT.gptden(gpt, G).eval()
            o1, o2, o3 = (mm(x, genislet=y) for y in ("sdpa", "tekrar", "grup"))
            print(f"G={G}: sdpa(enable_gqa) / repeat_interleave / grup einsum logit farkları: {float((o1 - o2).abs().max()):.2e}, {float((o1 - o3).abs().max()):.2e}")
            assert float((o1 - o2).abs().max()) < 1e-4 and float((o1 - o3).abs().max()) < 1e-4
        # GQA(G=3) = kopyalı ağırlıklı MHA
        g3 = KVGPT.gptden(gpt, 3).eval()
        mha = KVGPT(**{k: v for k, v in g3.cfg.items() if k != "G"}, G=6, h_ff=g3.bloklar[0].ffn.W1.out_features).to(AYGIT).eval()
        mha.load_state_dict({k: v for k, v in g3.state_dict().items() if "W_k" not in k and "W_v" not in k}, strict=False)
        for a_, b_ in zip(mha.bloklar, g3.bloklar):
            for ad in ("W_k", "W_v"):
                W = getattr(b_.attn, ad).weight.view(3, 1, 64, 384).expand(3, 2, 64, 384).reshape(384, 384)
                getattr(a_.attn, ad).weight.copy_(W)
        f = float((mha(x) - g3(x)).abs().max())
    print(f"GQA-3 ile 'her grupta K, V ağırlıkları kopyalanmış MHA' logit farkı: {f:.2e}")
    dogru("GQA = ağırlıkları paylaşan MHA (eşik 1e-4)", f < 1e-4)
    print("--- parametre sayıları (W_q, W_o değişmez; W_k ve W_v küçülür) ---")
    d, M = 384, 6
    for G in (6, 3, 2, 1):
        mm = KVGPT.gptden(gpt, G)
        kv = M * 2 * d * G * 64
        beklenen = 11015040 - M * 2 * d * (6 - G) * 64
        print(f"G={G}: toplam {sayi(mm):,}; W_k+W_v {kv:,}; MHA'ya göre fark {sayi(gpt) - sayi(mm):,}")
        assert sayi(mm) == beklenen
    dogru("parametre = 11,015,040 − M·2·d·(h−G)·d_k", True)


def bolum_uptraining(gpt, egitim, dogr):
    baslik("10. MHA'dan GQA'ya dönüşüm: başlık ortalaması ve kısa uptraining")
    print("doğrulama kaybı (bfloat16 autocast, tüm doğrulama kümesi), dönüşümden hemen sonra:")
    base = gpt8.dogrulama_kaybi(gpt, dogr, T_BAG)
    print(f"MHA (G=6, özgün): {base:.4f}")
    donus = {}
    for G in (3, 2, 1):
        satir = []
        for yontem in ("ortalama", "ilk", "rastgele"):
            mm = KVGPT.gptden(gpt, G, yontem).eval()
            satir.append((yontem, gpt8.dogrulama_kaybi(mm, dogr, T_BAG)))
        donus[G] = satir
        print(f"G={G}: " + "; ".join(f"{y} {v:.4f}" for y, v in satir))
    print("--- kısa uptraining: 150 adım, B=32, T=256, lr 3e-4 -> 3e-5 (kosinüs), dropout 0.2, bfloat16; aynı veri sırası ---")
    T = T_BAG
    sonuc = {}
    for ad, G, yontem in (("MHA denetim (dönüşümsüz)", 6, "ortalama"), ("GQA-3 ortalama", 3, "ortalama"), ("MQA ortalama", 1, "ortalama"),
                          ("MQA ilk başlık", 1, "ilk")):
        mm = KVGPT.gptden(gpt, G, yontem, dropout=0.2)
        opt, _ = gpt8.optimizer_kur(mm, 3e-4, 0.1)
        gen = torch.Generator().manual_seed(1)
        kayit = []
        for a in range(151):
            if a % 25 == 0:
                kayit.append((a, gpt8.dogrulama_kaybi(mm, dogr, T)))
            if a == 150:
                break
            for pg in opt.param_groups:
                pg["lr"] = gpt8.lr_cizelge(a, 3e-4, 3e-5, 10, 150)
            x, y = gpt8.batch_al(egitim, 32, T, gen)
            with torch.autocast(AYGIT, dtype=torch.bfloat16):
                _, kayip = mm(x, y)
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(mm.parameters(), 1.0)
            opt.step()
        sonuc[ad] = kayit
        print(f"{ad:26}: " + ", ".join(f"adım {a}: {v:.4f}" for a, v in kayit) + f"; en iyi {min(v for _, v in kayit):.4f}")
    return base, donus, sonuc


def bolum_pencere(gpt, dogr):
    baslik("11. Kayan pencere: halka tamponlu önbellek")
    m = KVGPT.gptden(gpt, 6).eval()
    W = 32
    x = torch.from_numpy(dogr[4000:4000 + 128].astype(np.int64))[None].to(AYGIT)
    with torch.no_grad():
        tam = m(x, pencere=W)                                              # bant maskeli tam geçiş
        for P0 in (20, 48):                                                # ön doldurma pencereden kısa ve uzun
            onb = onbellek_kur(m, 1, 128, pencere=W)
            lg = [m(x[:, :P0], onb=onb)]
            for t in range(P0, 128):
                lg.append(m(x[:, t:t + 1], onb=onb))
            f = float((torch.cat(lg, 1) - tam).abs().max())
            print(f"pencere W={W}, ön doldurma {P0}: bant maskeli tam geçişle logit farkı {f:.2e}; önbellek {onb.bayt():,} B")
            dogru(f"halka tamponlu önbellek = bant maskeli tam geçiş (P0={P0})", f < 1e-4)
        tam_tum = onbellek_kur(m, 1, 128)
    print(f"pencereli önbellek {onb.bayt():,} B; tam önbellek (T=128) {tam_tum.bayt():,} B; oran {tam_tum.bayt() / onb.bayt():.1f}")
    print(f"pencereli önbellek T'den bağımsız: T_max=100000 verilse de {onbellek_kur(m, 1, 100000, pencere=W).bayt():,} B")
    with torch.no_grad():
        tam_dikkat = m(x)
    print(f"pencereli çıkış ile tam dikkat çıkışı farkı (model tam dikkatle eğitildi): {float((tam - tam_dikkat).abs().max()):.3f}; ilk W konumda fark {float((tam[:, :W] - tam_dikkat[:, :W]).abs().max()):.1e}")


def bolum_nicem(gpt, tok, dogr):
    baslik("12. INT8 önbellek: token ve grup başına mutlak-en-büyük ölçek")
    m = KVGPT.gptden(gpt, 6).eval()
    x = torch.from_numpy(dogr[5000:5000 + 128].astype(np.int64))[None].to(AYGIT)
    with torch.no_grad():
        tam = m(x)
        onb = onbellek_kur(m, 1, 128, nicem=True)
        lg = [m(x[:, :48], onb=onb)]
        for t in range(48, 128):
            lg.append(m(x[:, t:t + 1], onb=onb))
        lg = torch.cat(lg, 1)
    fark = float((lg - tam).abs().max())
    p = tam[:, 48:].softmax(-1)
    q = lg[:, 48:].softmax(-1)
    tv = float(0.5 * (p - q).abs().sum(-1).mean())
    kayip_tam = F.cross_entropy(tam[0, 48:127], x[0, 49:128]).item()
    kayip_nicem = F.cross_entropy(lg[0, 48:127], x[0, 49:128]).item()
    print(f"INT8 önbellek: en büyük logit farkı {fark:.3f}; konum başına ortalama toplam değişim uzaklığı {tv:.5f}")
    print(f"aynı 79 konumda NLL: tam {kayip_tam:.4f}, INT8 önbellek {kayip_nicem:.4f}")
    f32 = onbellek_kur(m, 1, 128)
    print(f"bayt (T=128, B=1): float32 {f32.bayt():,}; INT8 + float32 ölçek {onb.bayt():,}; oran {f32.bayt() / onb.bayt():.2f}; "
          f"fp16'ya göre {f32.bayt() / 2 / onb.bayt():.2f}")
    ayni, toplam = 0, 0
    for i in range(4):
        ids = torch.from_numpy(dogr[6000 + 40 * i:6000 + 40 * i + 8].astype(np.int64))[None].to(AYGIT)
        a, _ = uret_onbellekli(m, ids, 120)
        b, _ = uret_onbellekli(m, ids, 120, nicem=True)
        ayni += int((a[0, 8:] == b[0, 8:]).sum())
        toplam += 120
        ilk = int((a[0, 8:] != b[0, 8:]).nonzero()[0]) if (a != b).any() else -1
        print(f"istem {i}: 120 açgözlü token'dan {int((a[0, 8:] == b[0, 8:]).sum())} aynı; ilk ayrışma adımı {ilk}")
    print(f"toplam eşleşme {ayni}/{toplam} = %{100 * ayni / toplam:.1f}")


def bolum_dolgu():
    baslik("13. Batch'te farklı uzunluk: dolgu israfı (Ders 0016'ya köprü)")
    uz = [5, 9, 17, 30]
    T = max(uz)
    gerek, ayrilan = sum(uz), len(uz) * T
    print(f"istem uzunlukları {uz}; en uzununa dolgu T={T}; gereken önbellek konumu {gerek}, ayrılan {ayrilan}; israf %{100 * (1 - gerek / ayrilan):.1f}")
    rng = np.random.default_rng(0)
    for B in (8, 32):
        L = rng.integers(16, 2048, B)
        print(f"B={B}: rastgele uzunluklar 16-2048, ortalama {L.mean():.0f}, en uzun {L.max()}; dolgulu ayırma {B * L.max():,} konum, gereken {L.sum():,}; israf %{100 * (1 - L.sum() / (B * L.max())):.1f}")
    print("dolgu konumları: soldan dolguda konum ofseti dizi başına farklı olmalı ve dikkat maskesi dolgu anahtarlarını kapatmalı (Ders 0016'da bloklarla çözülür)")


# ================================================================ şekiller
def ciz(hiz, bellek_G, yogun, uptr):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for B, renk in ((1, "tab:blue"), (16, "tab:orange")):
        ns = [s[0] for s in hiz[B]]
        ax[0].plot(ns, [s[1] for s in hiz[B]], "o--", color=renk, label=f"önbelleksiz, B={B}")
        ax[0].plot(ns, [s[2] for s in hiz[B]], "s-", color=renk, label=f"önbellekli, B={B}")
    ax[0].set(xscale="log", yscale="log", xlabel="üretilen token sayısı n", ylabel="token/s", title="Üretim hızı (11 M model)")
    ax[0].legend(fontsize=8)
    Ts = np.array([128, 256, 512, 1024, 2048, 4096])
    for ad, G in (("MHA G=32", 32), ("GQA-8", 8), ("MQA G=1", 1)):
        ax[1].plot(Ts, 2 * 32 * G * 128 * Ts * 2 / 2**30, "o-", label=ad)
    ax[1].axhline(6738415616 * 2 / 2**30, color="gray", ls=":", label="fp16 ağırlık (7B)")
    ax[1].set(xscale="log", yscale="log", xlabel="T (token)", ylabel="GiB (B=1, fp16)", title="Önbellek belleği (7B ölçeği)")
    ax[1].legend(fontsize=8)
    for ad, satir in yogun.items():
        if ad.startswith("GQA-8 sdpa") or ad.startswith("GQA-8 repeat"):
            continue
        ax[2].plot([s[0] for s in satir], [s[1] * 1e6 for s in satir], "o-", label=ad)
    ax[2].set(xscale="log", yscale="log", xlabel="T (önbellek uzunluğu)", ylabel="µs / katman", title="Kod çözme dikkati (B=8, h=32, d_k=128)")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0013_hiz_bellek.png", dpi=110)
    plt.close(fig)
    base, donus, sonuc = uptr
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ger = [("MHA", base)] + [(f"G={G}\n{y}", v) for G in (3, 1) for y, v in donus[G] if y in ("ortalama", "ilk")]
    ax[0].bar(range(len(ger)), [v for _, v in ger], color=["gray"] + ["tab:green", "tab:red"] * 2)
    ax[0].set_xticks(range(len(ger)))
    ax[0].set_xticklabels([a for a, _ in ger], fontsize=8)
    ax[0].set(ylabel="doğrulama kaybı (nat)", title="Dönüşümden hemen sonra (eğitimsiz)")
    ax[0].set_ylim(3.0, max(v for _, v in ger) * 1.05)
    for ad, kayit in sonuc.items():
        ax[1].plot([a for a, _ in kayit], [v for _, v in kayit], "o-", label=ad)
    ax[1].set(xlabel="uptraining adımı", ylabel="doğrulama kaybı (nat)", title="Kısa uptraining (150 adım)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0013_uptraining.png", dpi=110)
    plt.close(fig)
    print("şekiller: 0013_hiz_bellek.png, 0013_uptraining.png")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    CIKTI.mkdir(exist_ok=True)
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    tok, gpt, egitim, dogr = bolum_kurulum()
    bolum_elle()
    m = bolum_dogrulama(gpt, tok, dogr)
    bolum_flop(m)
    hiz = bolum_hiz(m)
    bolum_bellek(m)
    yogun, tflops, bw, ridge = bolum_yogunluk()
    bolum_rope(gpt, m)
    bolum_gqa(gpt, tok, egitim, dogr)
    uptr = bolum_uptraining(gpt, egitim, dogr)
    bolum_pencere(gpt, dogr)
    bolum_nicem(gpt, tok, dogr)
    bolum_dolgu()
    baslik("14. Şekiller")
    ciz(hiz, None, yogun, uptr)
    print(f"\ntoplam süre {time.perf_counter() - t0:.0f} s; tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
