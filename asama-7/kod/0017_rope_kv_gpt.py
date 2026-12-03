"""Ders 0017 — Proje: RoPE ve KV önbellekli GPT.

Çalıştırma (depo kökünden, GPU kapısıyla):
    python araclar\\gpu_calistir.py asama-7\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-7\\kod\\0017_rope_kv_gpt.py > asama-7\\kod\\cikti\\0017_cikti.txt
Proje beş parça: tokenizer (Ders 0002), model, eğitim, üretim, değerlendirme. Hepsi bu tek dosyada,
aynı başlıklarla; Ders 0002, 0005, 0006, 0007, 0008, 0012, 0013 kodu içe aktarılır, yeniden yazılmaz.
Tek GPU, tohum sabit. Çıktı: kod/cikti/0017_cikti.txt, 0017_*.png, 0017_kayit.jsonl.
"""
import hashlib
import json
import math
import platform
import statistics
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
sys.path.insert(0, str(KOD))
g = import_module("0008_gpt")                 # Ders 0008 (içinde 0007 ve 0002 var)
g12 = import_module("0012_kod_cozme")         # Ders 0012: isle (sıcaklık, top-p)
torch.set_default_dtype(torch.float32)
d7 = g.d7
CIKTI = g.CIKTI
AYGIT = g.AYGIT
baslik, esik, esit = g.baslik, g.esik, g.esit

CFG = dict(V=1024, d=384, h=6, M=6)           # Ders 0008 ile aynı boyut
T_EGITIM = 256                                 # eğitim bağlam uzunluğu
T_MAX = 1024                                   # RoPE tablosunun uzunluğu (eğitimde kullanılmaz)
DROPOUT = 0.2
AYAR = dict(adim=450, B=32, birikim=2, lr=1e-3, lr_min=1e-4, wd=0.1, warm=30, klip=1.0, degerlendir=25,
            ornek_adimlari=())
TOHUMLAR = (0, 1, 2)


# ================================================================ tokenizer.py: Ders 0002'nin BPE'si
def veri_yukle():
    tok = g.tokenizer_yukle()
    yol_e, yol_d = CIKTI / "0008_egitim.bin", CIKTI / "0008_dogrulama.bin"
    if not (yol_e.exists() and yol_d.exists()):
        g.veri_hazirla(tok)
    egitim = np.memmap(yol_e, dtype=np.uint16, mode="r")
    dogr = np.memmap(yol_d, dtype=np.uint16, mode="r")
    return tok, egitim, dogr


def bayt_tok(tok, veri, T):
    """Değerlendirmede hedef olan token'ların ortalama UTF-8 bayt sayısı (bayt başına bit için)."""
    n = (len(veri) - 1) // T
    hedef = np.asarray(veri[1:n * T + 1]).tolist()
    return len(tok.decode_bayt(hedef)) / len(hedef)


def bpb(kayip, bt):
    """Bayt başına bit = (nat/token) / ln 2 / (bayt/token)."""
    return kayip / math.log(2) / bt


# ================================================================ model.py
def rope_tablosu(T, dh, b=10000.0, yontem="temel", s=1.0):
    """cos ve sin tablosu (T, dh), yarı bölünmüş düzen. theta_i = b^(-2i/dh) (RoFormer (15)).
    PI (2306.15595 (4)): konum m -> m/s. NTK-aware (2309.00071 (19)): b' = b s^(dh/(dh-2))."""
    i2 = torch.arange(0, dh, 2, dtype=torch.float64)
    if yontem == "NTK":
        b = b * s ** (dh / (dh - 2))
    theta = b ** (-i2 / dh)
    m = torch.arange(T, dtype=torch.float64)
    if yontem == "PI":
        m = m / s
    aci = m[:, None] * theta[None, :]
    aci = torch.cat([aci, aci], dim=-1)
    return aci.cos().float(), aci.sin().float()


class KVOnbellek:
    """Katman başına ön ayrılmış K ve V tamponu (B, h, kapasite, dh). Anahtar RoPE ile DÖNDÜRÜLMÜŞ saklanır."""

    def __init__(self, M, B, h, dh, kapasite, aygit, dtype=torch.float32):
        sek = (B, h, kapasite, dh)
        self.K = [torch.zeros(sek, dtype=dtype, device=aygit) for _ in range(M)]
        self.V = [torch.zeros(sek, dtype=dtype, device=aygit) for _ in range(M)]
        self.uzunluk = 0

    def bayt(self):
        return sum(t.numel() * t.element_size() for t in self.K + self.V)

    def ekle(self, l, k, v):
        P, T = self.uzunluk, k.size(2)
        self.K[l][:, :, P:P + T] = k
        self.V[l][:, :, P:P + T] = v
        return self.K[l][:, :, :P + T], self.V[l][:, :, :P + T]


class Dikkat(nn.Module):
    """Nedensel çok başlı öz-dikkat; sapma yok (4 d^2 parametre). Konum bilgisi RoPE ile Q ve K'ya girer."""

    def __init__(self, d, h):
        super().__init__()
        self.d, self.h, self.dh = d, h, d // h
        self.W_qkv = nn.Linear(d, 3 * d, bias=False)
        self.W_o = nn.Linear(d, d, bias=False)

    def forward(self, x, cs=None, onb=None, katman=0):
        B, T, d = x.shape
        q, k, v = self.W_qkv(x).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in (q, k, v))   # (B, h, T, dh)
        if cs is not None:
            q, k = d7.rope(q, *cs), d7.rope(k, *cs)
        if onb is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            P = onb.uzunluk
            K, V = onb.ekle(katman, k, v)
            assert T == 1 or P == 0, "ön doldurma boş önbelleğe yapılır"
            if T == 1:
                o = F.scaled_dot_product_attention(q, K, V)                  # tek sorgu: maske gerekmez
            else:
                o = F.scaled_dot_product_attention(q, K, V, is_causal=True)
        return self.W_o(o.transpose(1, 2).reshape(B, T, d))


class Blok(nn.Module):
    def __init__(self, d, h, h_ff):
        super().__init__()
        self.norm1, self.norm2 = d7.RMSNorm(d), d7.RMSNorm(d)
        self.attn = Dikkat(d, h)
        self.ffn = d7.SwiGLU(d, h_ff)


class GPT17(nn.Module):
    """Gömme -> M x (RMSNorm, dikkat, RMSNorm, SwiGLU) -> RMSNorm -> bağlı LM başı.
    poz='rope': konum RoPE ile; poz='mutlak': öğrenilmiş konum tablosu (T_EGITIM satır) gömmeye eklenir.
    Parametre adları Ders 0008 GPT'siyle aynıdır: 0008_gpt.pt doğrudan yüklenir."""

    def __init__(self, V, d, h, M, poz="rope", dropout=0.0, T_egitim=T_EGITIM, T_max=T_MAX):
        super().__init__()
        self.cfg = dict(V=V, d=d, h=h, M=M)
        self.poz, self.p, self.T_egitim = poz, dropout, T_egitim
        h_ff = d7.swiglu_gizli(d)
        self.emb = nn.Embedding(V, d)
        if poz == "mutlak":
            self.pos_emb = nn.Embedding(T_egitim, d)
        self.bloklar = nn.ModuleList(Blok(d, h, h_ff) for _ in range(M))
        self.son_norm = d7.RMSNorm(d)
        self.bas = nn.Linear(d, V, bias=False)
        self.bas.weight = self.emb.weight                    # ağırlık bağlama
        self.T_max = T_max
        self.rope_ayarla("temel", 1.0)
        self.gpt2_ilk()

    def rope_ayarla(self, yontem="temel", s=1.0):
        dh = self.cfg["d"] // self.cfg["h"]
        cos, sin = rope_tablosu(self.T_max, dh, 10000.0, yontem, s)
        dev = self.emb.weight.device
        self.register_buffer("cos", cos.to(dev), persistent=False)
        self.register_buffer("sin", sin.to(dev), persistent=False)

    def gpt2_ilk(self, std=0.02):
        """Ders 0008'deki gibi: matris ve gömme N(0, std^2); W_o ve W2 std/sqrt(2M) (2M artık dal)."""
        M = self.cfg["M"]
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, std)
        for b in self.bloklar:
            for w in (b.attn.W_o.weight, b.ffn.W2.weight):
                nn.init.normal_(w, 0.0, std / math.sqrt(2 * M))

    def _d(self, x):
        return F.dropout(x, self.p, self.training) if self.p > 0 else x

    def onbellek_kur(self, B, kapasite, dtype=torch.float32):
        c = self.cfg
        return KVOnbellek(c["M"], B, c["h"], c["d"] // c["h"], kapasite, self.emb.weight.device, dtype)

    def forward(self, idx, hedef=None, onb=None):
        B, T = idx.shape
        of = onb.uzunluk if onb is not None else 0            # yeni token'ların ilk konumu
        x = self.emb(idx)
        cs = None
        if self.poz == "mutlak":
            x = x + self.pos_emb(torch.arange(of, of + T, device=idx.device))
        else:
            cs = (self.cos[of:of + T], self.sin[of:of + T])
        x = self._d(x)
        for l, b in enumerate(self.bloklar):
            x = x + self._d(b.attn(b.norm1(x), cs, onb, l))
            x = x + self._d(b.ffn(b.norm2(x)))
        if onb is not None:
            onb.uzunluk += T
        logit = self.bas(self.son_norm(x))
        if hedef is None:
            return logit
        return logit, F.cross_entropy(logit.float().view(-1, logit.size(-1)), hedef.reshape(-1))


def sayi(m):
    return sum(p.numel() for p in m.parameters())


# ================================================================ generate.py
def sec(logit, mod, T, top_p, gen):
    if mod == "greedy":
        return logit.argmax(-1, keepdim=True)
    p = g12.isle(logit, T=T, top_p=top_p).float()
    return torch.multinomial(p, 1, generator=gen)


@torch.no_grad()
def uret(model, ids, n, mod="greedy", T=1.0, top_p=None, gen=None, onbellekli=True, logit_kaydi=None):
    """ids (B, L) -> (B, L+n). onbellekli=True: ön doldurma bir ileri geçiş, sonra adım başına tek token."""
    model.eval()
    if onbellekli:
        onb = model.onbellek_kur(ids.size(0), ids.size(1) + n)
        logit = model(ids, onb=onb)[:, -1].float()
    for i in range(n):
        if not onbellekli:
            logit = model(ids)[:, -1].float()
        if logit_kaydi is not None:
            logit_kaydi.append(logit.clone())
        sonraki = sec(logit, mod, T, top_p, gen)
        ids = torch.cat([ids, sonraki], dim=1)
        if onbellekli and i < n - 1:
            logit = model(sonraki, onb=onb)[:, -1].float()
    return ids


def senk():
    if AYGIT == "cuda":
        torch.cuda.synchronize()


def sure_olc(f, tekrar=3):
    f()                                                       # ısınma
    s = []
    for _ in range(tekrar):
        senk()
        t0 = time.perf_counter()
        f()
        senk()
        s.append(time.perf_counter() - t0)
    return statistics.median(s)


# ================================================================ train.py
def kos(poz, tohum, tok, egitim, dogr, sessiz=True):
    """Bir eğitim koşusu: aynı ayar, aynı token bütçesi. Döndürür: en iyi kontrol noktası yüklü model ve kayıtlar."""
    torch.manual_seed(tohum)
    model = GPT17(**CFG, poz=poz, dropout=DROPOUT).to(AYGIT)
    gen = torch.Generator().manual_seed(tohum)
    kayit, en_iyi, durum, gecen, jeton = g.egit(model, tok, egitim, dogr, AYAR, gen, sessiz)
    model.load_state_dict(durum)
    model.eval()
    with open(CIKTI / "0017_kayit.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(poz=poz, tohum=tohum, en_iyi=en_iyi, gecen=round(gecen, 1), egri=kayit)) + "\n")
    return model, kayit, en_iyi, durum, gecen, jeton


# ================================================================ eval.py
def kayip_bpb(model, tok, dogr, T):
    k = g.dogrulama_kaybi(model, dogr, T, B=16 if T > 256 else 64)
    return k, math.exp(k), bpb(k, bayt_tok(tok, dogr, T))


@torch.no_grad()
def konum_kaybi(model, dogr, T, B=16):
    """Konuma göre ortalama kayıp (T,): her pencerede konum j'nin hedefinin kaybı, pencereler üzerinde ortalama."""
    model.eval()
    n = (len(dogr) - 1) // T
    toplam, say = torch.zeros(T, device=AYGIT), 0
    for b0 in range(0, n, B):
        j = range(b0 * T, min(b0 + B, n) * T, T)
        x = torch.stack([torch.from_numpy(np.asarray(dogr[i:i + T]).astype(np.int64)) for i in j]).to(AYGIT)
        y = torch.stack([torch.from_numpy(np.asarray(dogr[i + 1:i + T + 1]).astype(np.int64)) for i in j]).to(AYGIT)
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            logit = model(x)
        k = F.cross_entropy(logit.float().reshape(-1, logit.size(-1)), y.reshape(-1), reduction="none").view(len(j), T)
        toplam += k.sum(0)
        say += len(j)
    return (toplam / say).cpu()


def ort_std(a):
    return statistics.mean(a), (statistics.stdev(a) if len(a) > 1 else 0.0)


# ================================================================ bölümler
def bolum_kurulum():
    baslik("1. Kurulum, tokenizer ve veri (Ders 0002, 0008)")
    print(f"Python {platform.python_version()}, torch {torch.__version__}, CUDA {torch.version.cuda}, aygıt {torch.cuda.get_device_name(0)}")
    tok, egitim, dogr = veri_yukle()
    print(f"BPE sözlüğü {tok.boyut()} (Ders 0002, 0002_bpe_1024.json)")
    print(f"token sayısı: eğitim {len(egitim):,}, doğrulama {len(dogr):,}; en büyük id {int(max(egitim.max(), dogr.max()))}")
    metin = g.VERI.read_text(encoding="utf-8")
    n = int(0.9 * len(metin))
    print(f"token başına bayt: eğitim {len(metin[:n].encode()) / len(egitim):.3f}, doğrulama {len(metin[n:].encode()) / len(dogr):.3f}")
    ornek = metin[:300]
    esit("encode-decode gidiş dönüş (ilk 300 karakter)", int(tok.decode(tok.encode(ornek)) == ornek), 1)
    return tok, egitim, dogr


def bolum_yapilandirma():
    baslik("2. Yapılandırma tablosu")
    V, d, h, M = CFG["V"], CFG["d"], CFG["h"], CFG["M"]
    dh, h_ff = d // h, d7.swiglu_gizli(d)
    N_rope = d7.model_formulu(V, d, M, h_ff)
    N_mut = N_rope + T_EGITIM * d
    tokb = AYAR["adim"] * AYAR["B"] * AYAR["birikim"] * T_EGITIM
    print(f"M (blok) = {M}, h (baş) = {h}, d = {d}, d_h = {dh}, SwiGLU gizli h_ff = {h_ff}, V = {V}, bağlam T = {T_EGITIM}")
    print(f"parametre (RoPE)   : V d + M(4d^2 + 3 d h_ff + 2d) + d = {N_rope:,}")
    print(f"parametre (mutlak) : + T d = {T_EGITIM} x {d} = {T_EGITIM * d:,} -> {N_mut:,}")
    print(f"token bütçesi: {AYAR['adim']} adım x {AYAR['B']} x {AYAR['birikim']} x {T_EGITIM} = {tokb:,} token/koşu")
    print(f"eğitim kümesi 411,158 token: {tokb / 411158:.1f} epoch; D/N = {tokb / N_rope:.2f} (Chinchilla önerisi ~20)")
    print(f"eniyileyici AdamW, lr {AYAR['lr']} -> {AYAR['lr_min']} kosinüs, warmup {AYAR['warm']}, wd {AYAR['wd']}, norm kırpma {AYAR['klip']}, dropout {DROPOUT}, bfloat16 autocast")
    return N_rope, N_mut


def bolum_elle():
    baslik("3. Elle örnek: RoPE ve KV önbellek (d_h = 4, 3 token)")
    dh = 4
    theta = [10000.0 ** (-2 * i / dh) for i in range(dh // 2)]
    print(f"theta_i = 10000^(-2i/{dh}), i = 0, 1: {theta[0]:.4f}, {theta[1]:.4f}; çiftler (x_0, x_2) ve (x_1, x_3)")

    def don(x, m):
        c = [math.cos(m * theta[0]), math.cos(m * theta[1])]
        s = [math.sin(m * theta[0]), math.sin(m * theta[1])]
        return [x[0] * c[0] - x[2] * s[0], x[1] * c[1] - x[3] * s[1],
                x[2] * c[0] + x[0] * s[0], x[3] * c[1] + x[1] * s[1]]

    q = [1.0, 2.0, 0.5, -1.0]
    K = [[0.5, -1.0, 2.0, 1.0], [1.0, 1.0, -0.5, 0.5], [2.0, 0.0, 1.0, 1.0]]
    V = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]
    fmt = lambda v: "[" + ", ".join(f"{x:.4f}" for x in v) + "]"      # noqa: E731
    print(f"q (konum 2) = {fmt(q)}")
    for m in range(3):
        print(f"k_{m} = {fmt(K[m])}  v_{m} = {fmt(V[m])}")
    # önbelleksiz: son adımda her şey yeniden döndürülür
    print("-- önbelleksiz (3. adım: bütün anahtarlar yeniden döndürülür; 1 + 2 + 3 = 6 anahtar dönmesi)")
    qd = don(q, 2)
    print(f"R(2) q = {fmt(qd)}")
    kd = [don(K[m], m) for m in range(3)]
    for m in range(3):
        print(f"R({m}) k_{m} = {fmt(kd[m])}")
    skor = [sum(a * b for a, b in zip(qd, kd[m])) / math.sqrt(dh) for m in range(3)]
    mx = max(skor)
    e = [math.exp(s - mx) for s in skor]
    a = [x / sum(e) for x in e]
    print(f"skor = q'.k'/sqrt(d_h) = {fmt(skor)}")
    print(f"softmax = {fmt(a)} (toplam {sum(a):.4f})")
    cikti = [sum(a[m] * V[m][j] for m in range(3)) for j in range(dh)]
    print(f"çıktı = sum a_m v_m = {fmt(cikti)}")
    # önbellekli: her anahtar bir kez döndürülür, döndürülmüş hâliyle saklanır
    print("-- önbellekli (anahtar yazıldığı adımda bir kez döndürülür, döndürülmüş saklanır; toplam 3 dönme)")
    onb = []
    for t in range(3):
        onb.append(don(K[t], t))
        print(f"adım {t}: önbelleğe R({t}) k_{t} = {fmt(onb[-1])} yazıldı; önbellek uzunluğu {len(onb)}")
    skor2 = [sum(a_ * b for a_, b in zip(qd, onb[m])) / math.sqrt(dh) for m in range(3)]
    print(f"skor (önbellekten) = {fmt(skor2)}")
    fark = max(abs(x - y) for x, y in zip(skor, skor2))
    esik("önbellekli skor - önbelleksiz skor", fark, 1e-12)
    # göreli konum: ikisini de 5 kaydır
    print("-- göreli konum (RoFormer (13), (16)): q konumu 2 -> 7, k_0 konumu 0 -> 5, fark m - n = 2 aynı")
    s_a = sum(x * y for x, y in zip(don(q, 2), don(K[0], 0)))
    s_b = sum(x * y for x, y in zip(don(q, 7), don(K[0], 5)))
    print(f"skor(2, 0) = {s_a:.6f}; skor(7, 5) = {s_b:.6f}")
    esik("kaydırılmış skor farkı", abs(s_a - s_b), 1e-12)
    # kütüphane kodu ile eşleşme
    cos, sin = rope_tablosu(4, dh)
    qt = torch.tensor(q, dtype=torch.float32)
    tq = d7.rope(qt[None, :], cos[2:3], sin[2:3])[0].tolist()
    esik("modeldeki rope() - elle R(2) q", max(abs(x - y) for x, y in zip(tq, qd)), 1e-6)
    print(f"dönme sayısı: önbelleksiz {sum(range(1, 4))}, önbellekli 3; n token için n(n+1)/2 ve n")


def bolum_dogrulama(tok, dogr):
    baslik("4. Model doğrulamaları")
    V, d, h, M = CFG["V"], CFG["d"], CFG["h"], CFG["M"]
    torch.manual_seed(0)
    m_rope = GPT17(**CFG, poz="rope").to(AYGIT).eval()
    m_mut = GPT17(**CFG, poz="mutlak").to(AYGIT).eval()
    h_ff = d7.swiglu_gizli(d)
    esit("parametre sayısı, RoPE = formül", sayi(m_rope), d7.model_formulu(V, d, M, h_ff))
    esit("parametre sayısı, mutlak = formül + T d", sayi(m_mut), d7.model_formulu(V, d, M, h_ff) + T_EGITIM * d)
    # Ders 0008 GPT'si ile aynı mı?
    gpt = g.yukle(aygit=AYGIT).eval()
    m_rope.load_state_dict(gpt.state_dict())
    x = torch.from_numpy(np.asarray(dogr[:2 * 256]).astype(np.int64)).view(2, 256).to(AYGIT)
    with torch.no_grad():
        a, b = gpt(x), m_rope(x)
    esik("bu model - Ders 0008 GPT'si (0008_gpt.pt ağırlıkları), en büyük logit farkı", (a - b).abs().max().item(), 1e-3)
    try:
        kv13 = import_module("0013_kv_onbellek")
        kv = kv13.KVGPT.gptden(gpt, G=h).eval()
        with torch.no_grad():
            c = kv(x)
        esik("bu model - Ders 0013 KVGPT (G = h, yani MHA), en büyük logit farkı", (c - b).abs().max().item(), 1e-3)
    except Exception as hata:                                  # noqa: BLE001
        print(f"Ders 0013 karşılaştırması atlandı: {type(hata).__name__}")
    # nedensellik
    x2 = x.clone()
    x2[:, 40] = (x2[:, 40] + 1) % V
    with torch.no_grad():
        fark = (m_rope(x)[:, :40] - m_rope(x2)[:, :40]).abs().max().item()
        fark_m = (m_mut(x)[:, :40] - m_mut(x2)[:, :40]).abs().max().item()
    esik("gelecek token değişince 0-39. konum logit farkı (RoPE)", fark, 1e-5)
    esik("gelecek token değişince 0-39. konum logit farkı (mutlak)", fark_m, 1e-5)
    # önbellek = önbelleksiz (rastgele ilkli model; her iki konum türü)
    for ad, m in (("RoPE", m_rope), ("mutlak", m_mut)):
        ids = x[:1, :8]
        kayit = []
        out = uret(m, ids, 10, "greedy", logit_kaydi=kayit)
        with torch.no_grad():
            tam = m(out[:, :-1]).float()
        # adım i logit'i, uzunluk 8 + i önekten gelir -> tam[:, 8 + i - 1]
        en = max((kayit[i] - tam[:, 8 + i - 1]).abs().max().item() for i in range(10))
        esik(f"önbellekli adım logit'i - tam ileri geçiş ({ad}, 10 adım)", en, 1e-4)
    return gpt


def bolum_egitim(tok, egitim, dogr):
    baslik("5. Eğitim: RoPE ve öğrenilmiş mutlak konum, aynı bütçe, 3 tohum")
    (CIKTI / "0017_kayit.jsonl").write_text("", encoding="utf-8")
    sonuc = {}
    for tohum in TOHUMLAR:
        for poz in ("rope", "mutlak"):
            t0 = time.perf_counter()
            ilk = (poz == "rope" and tohum == 0)
            if ilk:
                print(f"--- koşu: poz={poz}, tohum={tohum} (eğitim günlüğü)")
            model, kayit, en_iyi, durum, gecen, jeton = kos(poz, tohum, tok, egitim, dogr, sessiz=not ilk)
            sonuc[(poz, tohum)] = dict(model=model, kayit=kayit, en_iyi=en_iyi, durum=durum, gecen=gecen, jeton=jeton)
            print(f"koşu poz={poz}, tohum={tohum}: en iyi doğrulama {en_iyi[0]:.4f} (adım {en_iyi[1]}), son adım eğitim {kayit[-1][1]:.4f}, "
                  f"{jeton / gecen / 1e3:.0f} bin token/s, toplam {time.perf_counter() - t0:.0f} s")
    return sonuc


def bolum_sonuc(tok, dogr, sonuc):
    baslik("6. Sonuç 1: doğrulama kaybı, perplexity ve bayt başına bit (T = 256)")
    bt = bayt_tok(tok, dogr, T_EGITIM)
    print(f"hedef token'ların ortalama baytı: {bt:.4f} bayt/token; doğrulama {((len(dogr) - 1) // T_EGITIM)} pencere x {T_EGITIM}")
    tablo = {}
    for poz in ("rope", "mutlak"):
        satir = []
        for tohum in TOHUMLAR:
            k, p, b = kayip_bpb(sonuc[(poz, tohum)]["model"], tok, dogr, T_EGITIM)
            satir.append((k, p, b))
            print(f"{poz:6s} tohum {tohum}: kayıp {k:.4f} nat/token, ppl {p:.2f}, bit/bayt {b:.4f}")
        tablo[poz] = satir
        mk, sk = ort_std([s[0] for s in satir])
        mp, sp = ort_std([s[1] for s in satir])
        mb, sb = ort_std([s[2] for s in satir])
        print(f"{poz:6s} ortalama ± std: kayıp {mk:.4f} ± {sk:.4f}, ppl {mp:.2f} ± {sp:.2f}, bit/bayt {mb:.4f} ± {sb:.4f}")
    k0 = tablo["rope"][0][0]
    print(f"elle: L = {k0:.4f} nat -> {k0 / math.log(2):.4f} bit/token -> / {bt:.4f} bayt/token = {k0 / math.log(2) / bt:.4f} bit/bayt; exp(L) = {math.exp(k0):.2f}")
    tek = math.log(CFG["V"])
    print(f"karşılaştırma: tekdüze tahmin kaybı ln {CFG['V']} = {tek:.4f} (ppl {CFG['V']}), bit/bayt {bpb(tek, bt):.4f}; Ders 0008 (dropout 0,2) doğrulama kaybı 3.2828")
    return tablo, bt


def bolum_uretim(sonuc, tok):
    baslik("7. Sonuç 2: aynı tohumla greedy, sıcaklık ve top-p (KV önbellekli, RoPE, tohum 0)")
    model = sonuc[("rope", 0)]["model"]
    istem = "ROMEO:"
    ids0 = torch.tensor([tok.encode(istem)], device=AYGIT)
    print(f"istem {istem!r} = {ids0[0].tolist()}; her örnek 100 yeni token; örnekleme tohumu 1234")
    cikti = {}
    for ad, kw in (("greedy", dict(mod="greedy")),
                   ("sıcaklık 0,8", dict(mod="ornekle", T=0.8)),
                   ("top-p 0,9 (sıcaklık 1,0)", dict(mod="ornekle", T=1.0, top_p=0.9))):
        gen = torch.Generator(device=AYGIT).manual_seed(1234)
        out = uret(model, ids0, 100, gen=gen, **kw)
        cikti[ad] = out
        print(f"--- {ad}")
        print(tok.decode(out[0].tolist()).replace("\n", " | "))
    gen = torch.Generator(device=AYGIT).manual_seed(1234)
    tekrar = uret(model, ids0, 100, "ornekle", T=0.8, gen=gen)
    esit("aynı tohum, aynı çıktı (sıcaklık 0,8, ikinci çalıştırma)", int(torch.equal(tekrar, cikti["sıcaklık 0,8"])), 1)
    benzersiz = {k: len(set(v[0, ids0.size(1):].tolist())) for k, v in cikti.items()}
    print("benzersiz token sayısı (100 üzerinden): " + ", ".join(f"{k} {v}" for k, v in benzersiz.items()))


def bolum_onbellek(sonuc, tok):
    baslik("8. Sonuç 3: KV önbellekli ve önbelleksiz üretim (greedy, fp32, tohum 0 modeli)")
    model = sonuc[("rope", 0)]["model"]
    ids0 = torch.tensor([tok.encode("ROMEO:")], device=AYGIT)
    P, n = ids0.size(1), 240
    print(f"istem uzunluğu P = {P}, yeni token n = {n}, toplam {P + n} <= T = {T_EGITIM}")
    k1, k2 = [], []
    a = uret(model, ids0, n, "greedy", onbellekli=False, logit_kaydi=k1)
    b = uret(model, ids0, n, "greedy", onbellekli=True, logit_kaydi=k2)
    esit("çıktı eşitliği: eşleşen token sayısı (önbelleksiz = önbellekli)", int((a == b).sum().item()), a.numel())
    fark = max((x - y).abs().max().item() for x, y in zip(k1, k2))
    esik("adım logit'lerinin en büyük farkı", fark, 1e-4)
    print(f"işlenen token sayısı: önbelleksiz sum_(t={P})^({P + n - 1}) t = {sum(range(P, P + n)):,}; önbellekli P + (n - 1) = {P + n - 1}; oran {sum(range(P, P + n)) / (P + n - 1):.1f}")
    satirlar = []
    for B in (1, 16):
        ids = ids0.repeat(B, 1)
        s_on = sure_olc(lambda: uret(model, ids, n, "greedy", onbellekli=False), tekrar=2 if B > 1 else 3)
        s_ok = sure_olc(lambda: uret(model, ids, n, "greedy", onbellekli=True), tekrar=3)
        satirlar.append((B, B * n / s_on, B * n / s_ok))
        print(f"B = {B:2d}: önbelleksiz {s_on:.3f} s ({B * n / s_on:8.0f} token/s); önbellekli {s_ok:.3f} s ({B * n / s_ok:8.0f} token/s); hızlanma {s_on / s_ok:.1f}x")
    onb = model.onbellek_kur(1, T_EGITIM)
    c = model.cfg
    formul = 2 * c["M"] * c["h"] * (c["d"] // c["h"]) * T_EGITIM * 4
    esit("önbellek baytı (B = 1, T = 256, fp32) = 2 M h d_h T 4", onb.bayt(), formul)
    print(f"= {formul / 2**20:.2f} MiB; token başına {formul // T_EGITIM} bayt; bf16 olsaydı {formul / 2 / 2**20:.2f} MiB")
    return satirlar


def bolum_karsilastirma(tablo):
    baslik("9. Sonuç 4: RoPE ve öğrenilmiş mutlak konum (aynı bütçe)")
    for i, t in enumerate(TOHUMLAR):
        kr, km = tablo["rope"][i][0], tablo["mutlak"][i][0]
        print(f"tohum {t}: RoPE {kr:.4f}, mutlak {km:.4f}, fark (mutlak - RoPE) {km - kr:+.4f} nat/token (ppl oranı {math.exp(km - kr):.3f})")
    fark = [tablo["mutlak"][i][0] - tablo["rope"][i][0] for i in range(len(TOHUMLAR))]
    m, s = ort_std(fark)
    print(f"fark ortalama ± std: {m:+.4f} ± {s:.4f}; RoPE {sum(f > 0 for f in fark)}/{len(fark)} tohumda önde")
    print(f"mutlak konumun fazla parametresi: {T_EGITIM * CFG['d']:,} (toplamın %{100 * T_EGITIM * CFG['d'] / d7.model_formulu(CFG['V'], CFG['d'], CFG['M'], d7.swiglu_gizli(CFG['d'])):.2f})")


def bolum_uzatma(sonuc, tok, dogr):
    baslik("10. Sonuç 5: eğitim uzunluğunun 2 katında (T = 512) perplexity")
    yontemler = (("ölçeksiz RoPE", "temel", 1.0), ("PI (s = 2)", "PI", 2.0), ("NTK-aware (s = 2)", "NTK", 2.0))
    bt = {T: bayt_tok(tok, dogr, T) for T in (256, 512)}
    dh = CFG["d"] // CFG["h"]
    th = 10000.0 ** (-torch.arange(0, dh, 2, dtype=torch.float64) / dh)
    tam = int((T_EGITIM * th >= 2 * math.pi).sum())
    print(f"d_h = {dh}: theta_0 = {th[0]:.4f}, theta_12 = {th[12]:.5f}, theta_13 = {th[13]:.5f}, theta_31 = {th[31]:.6f}")
    print(f"T = 256 içinde tam tur atan çift sayısı (256 theta_i >= 2 pi): {tam} / {dh // 2}; geri kalan {dh // 2 - tam} çiftin açısı eğitimde hiç 2 pi'ye varmadı")
    b_yeni = 10000.0 * 2.0 ** (dh / (dh - 2))
    print(f"NTK-aware s = 2: b' = 10000 x 2^({dh}/{dh - 2}) = {b_yeni:.2f}; theta'_i / theta_i = s^(-2i/(d_h-2)):")
    for i in (0, 1, 16, 31):
        th2 = b_yeni ** (-2 * i / dh)
        print(f"   i = {i:2d}: {th2 / th[i].item():.4f} (formül {2.0 ** (-2 * i / (dh - 2)):.4f}); PI çarpanı 0,5")
    print(f"doğrulama pencere sayısı: T = 256 için {(len(dogr) - 1) // 256}, T = 512 için {(len(dogr) - 1) // 512}")
    # mutlak konum: tablo 256 satır; CPU'da küçük bir kopyada hatayı göster
    kucuk = GPT17(V=64, d=32, h=2, M=1, poz="mutlak", T_egitim=16)
    try:
        kucuk(torch.zeros(1, 32, dtype=torch.long))
    except IndexError as e:
        print(f"mutlak konum, bağlam 2 katı (küçük CPU kopyası, tablo 16 satır, girdi 32): IndexError: {str(e)[:40]}")
    sat = {}
    for ad, yon, s in yontemler:
        for T in (256, 512):
            degerler = []
            for tohum in TOHUMLAR:
                m = sonuc[("rope", tohum)]["model"]
                m.rope_ayarla(yon, s)
                k = g.dogrulama_kaybi(m, dogr, T, B=16 if T > 256 else 64)
                degerler.append(k)
                m.rope_ayarla("temel", 1.0)
            sat[(ad, T)] = degerler
            mk, sk = ort_std(degerler)
            print(f"{ad:18s} T = {T}: kayıp {mk:.4f} ± {sk:.4f}, ppl {math.exp(mk):8.2f}, bit/bayt {bpb(mk, bt[T]):.4f}   (tohumlar: " + ", ".join(f"{math.exp(x):.1f}" for x in degerler) + ")")
    temel256 = ort_std(sat[("ölçeksiz RoPE", 256)])[0]
    for ad, _, _ in yontemler:
        d_ = ort_std(sat[(ad, 512)])[0] - temel256
        print(f"{ad:18s}: T = 512 kaybı - ölçeksiz T = 256 kaybı = {d_:+.4f} nat/token (ppl oranı {math.exp(d_):.3f})")
    # konuma göre kayıp (tohum 0)
    print("-- konuma göre kayıp, T = 512, tohum 0 (64'lük konum dilimleri)")
    egriler = {}
    for ad, yon, s in yontemler:
        m = sonuc[("rope", 0)]["model"]
        m.rope_ayarla(yon, s)
        kk = konum_kaybi(m, dogr, 512)
        m.rope_ayarla("temel", 1.0)
        egriler[ad] = kk
        dil = [kk[i:i + 64].mean().item() for i in range(0, 512, 64)]
        print(f"{ad:18s}: " + " ".join(f"{x:6.3f}" for x in dil) + f"   | ilk yarı {kk[:256].mean():.4f}, ikinci yarı {kk[256:].mean():.4f}")
    return sat, egriler


def bolum_yeniden(tok, egitim, dogr, sonuc):
    baslik("11. Yeniden üretilebilirlik kaydı (Aşama 3, Ders 0030)")
    import transformers
    ortam = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                 cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0), os=platform.platform(),
                 numpy=np.__version__, transformers=transformers.__version__)
    print("ortam: " + json.dumps(ortam, ensure_ascii=False))
    print("yapılandırma: " + json.dumps(dict(model=CFG, T=T_EGITIM, dropout=DROPOUT, ayar={k: v for k, v in AYAR.items() if k != "ornek_adimlari"},
                                              tohumlar=list(TOHUMLAR)), ensure_ascii=False))
    karma = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]    # noqa: E731
    print(f"veri karması (sha256 ilk 16): eğitim {karma(CIKTI / '0008_egitim.bin')}, doğrulama {karma(CIKTI / '0008_dogrulama.bin')}, tokenizer {karma(CIKTI / '0002_bpe_1024.json')}")
    print("git: bu klasör git deposu değil; commit karması kaydedilemedi (kayıtta 'yok')")
    print(f"deterministik algoritma bayrağı: {torch.are_deterministic_algorithms_enabled()}; cudnn.deterministic: {torch.backends.cudnn.deterministic}")
    # aynı tohumla ikinci koşu
    t0 = time.perf_counter()
    m2, kayit2, en_iyi2, durum2, _, _ = kos("rope", 0, tok, egitim, dogr)
    a = sonuc[("rope", 0)]
    ayni = all(torch.equal(a["durum"][k], durum2[k]) for k in a["durum"])
    print(f"tohum 0 ikinci koşu ({time.perf_counter() - t0:.0f} s): en iyi doğrulama {en_iyi2[0]:.4f} (ilk koşu {a['en_iyi'][0]:.4f}); fark {abs(en_iyi2[0] - a['en_iyi'][0]):.2e}")
    en_fark = max((a["durum"][k].float() - durum2[k].float()).abs().max().item() for k in a["durum"])
    print(f"kontrol noktaları bit düzeyinde aynı mı: {'evet' if ayni else 'hayır'}; ağırlıkların en büyük farkı {en_fark:.2e}")
    print("günlük: kod/cikti/0017_kayit.jsonl (koşu başına bir satır: poz, tohum, en iyi, süre, eğri)")


def ciz(sonuc, sat, egriler):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    renk = {"rope": "tab:blue", "mutlak": "tab:orange"}
    for (poz, tohum), r in sonuc.items():
        e = np.array([[k[0], k[2]] for k in r["kayit"]])
        ax[0].plot(e[:, 0], e[:, 1], color=renk[poz], alpha=0.8, label=poz if tohum == 0 else None)
    ax[0].set_ylim(3.0, 5.5)
    ax[0].set_xlabel("adım")
    ax[0].set_ylabel("doğrulama kaybı (nat/token)")
    ax[0].set_title("RoPE ve mutlak konum, 3 tohum")
    ax[0].legend()
    for ad, kk in egriler.items():
        dil = [kk[i:i + 32].mean().item() for i in range(0, 512, 32)]
        ax[1].plot(np.arange(16) * 32 + 16, dil, marker="o", label=ad)
    ax[1].axvline(256, color="gray", ls="--")
    ax[1].set_xlabel("konum (T = 512 pencere)")
    ax[1].set_ylabel("kayıp")
    ax[1].set_title("Eğitim uzunluğunun 2 katı")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0017_kayip_ve_uzatma.png", dpi=110)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    tok, egitim, dogr = bolum_kurulum()
    bolum_yapilandirma()
    bolum_elle()
    bolum_dogrulama(tok, dogr)
    sonuc = bolum_egitim(tok, egitim, dogr)
    tablo, bt = bolum_sonuc(tok, dogr, sonuc)
    bolum_uretim(sonuc, tok)
    bolum_onbellek(sonuc, tok)
    bolum_karsilastirma(tablo)
    sat, egriler = bolum_uzatma(sonuc, tok, dogr)
    bolum_yeniden(tok, egitim, dogr, sonuc)
    ciz(sonuc, sat, egriler)
    print(f"\ntoplam süre {time.perf_counter() - t0:.0f} s; tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
