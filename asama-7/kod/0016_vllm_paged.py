"""Ders 0016 — vLLM ve PagedAttention ile sunum.

Çalıştırma (depo kökünden, GPU kapısıyla):
    python araclar\\gpu_calistir.py asama-7\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-7\\kod\\0016_vllm_paged.py > asama-7\\kod\\cikti\\0016_cikti.txt
vLLM bu makinede (Windows) kurulamaz: PagedAttention ve blok ayırıcı SIFIRDAN yazılır (blok tablosu, referans sayacı, yazınca kopyala,
ön ek önbelleği, takas/yeniden hesaplama) ve Ders 0008 GPT'sinin (Ders 0013'teki KVGPT) üstünde çalıştırılır.
Gerçek sunucu ölçümü yerine Hugging Face `generate` ile eşzamanlı batch ölçülür (Qwen2.5-0.5B-Instruct).
Tek GPU, tohum sabit, 10 dakikadan kısa. Çıktı: cikti/0016_cikti.txt, 0016_*.png.
"""
import importlib.util
import math
import platform
import random
import sys
import time
from collections import OrderedDict, deque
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
kv13 = import_module("0013_kv_onbellek")           # Ders 0013: KVGPT, KVOnbellek, uret_onbellekli (içinde 0008 ve 0007 var)
gpt8 = kv13.gpt8
d7 = kv13.d7
CIKTI = gpt8.CIKTI
AYGIT = gpt8.AYGIT
baslik = gpt8.baslik
dogru = kv13.dogru
torch.set_default_dtype(torch.float32)
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"

# vLLM kullanım örneği: Linux (ya da WSL2) gerekir; bu makinede ÇALIŞTIRILMADI, yalnız derste gösterilir.
VLLM_KULLANIM = """from vllm import LLM, SamplingParams
llm = LLM(model="Qwen/Qwen2.5-0.5B-Instruct", gpu_memory_utilization=0.5, max_model_len=2048)
cikti = llm.generate(["Merhaba"], SamplingParams(temperature=0.0, max_tokens=64))
print(cikti[0].outputs[0].text)
vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8100 --gpu-memory-utilization 0.5 --max-model-len 2048
"""


# ================================================================ blok ayırıcı (vLLM KV Cache Manager, §4.2-4.4)
class BellekDoldu(Exception):
    pass


class Dizi:
    """Bir dizi (sequence): token'lar, blok tablosu ve KV'si önbellekte olan token sayısı."""
    _sayac = 0

    def __init__(self, tokenlar):
        Dizi._sayac += 1
        self.id = Dizi._sayac
        self.tok = list(tokenlar)       # istem + üretilenler
        self.tablo = []                 # mantıksal blok j -> fiziksel blok kimliği
        self.n_onb = 0                  # KV'si yazılmış token sayısı (ilk n_onb token)
        self.istem = len(tokenlar)
        self.hedef = 0                  # üretilecek token sayısı


class BlokYoneticisi:
    """Fiziksel blokların ayırıcısı. Serbest liste KARIŞTIRILIR: bloklar bitişik olmak zorunda değildir (Şekil 6)."""

    def __init__(self, n_blok, B, tohum=0):
        self.n, self.B = n_blok, B
        sira = list(range(n_blok))
        random.Random(tohum).shuffle(sira)
        self.serbest = OrderedDict((b, None) for b in sira)
        self.ref = [0] * n_blok
        self.hash_blok, self.blok_hash = {}, {}      # ön ek önbelleği: zincir özeti <-> blok
        self.kopyalar = []                           # bekleyen yazınca-kopyala işleri (kaynak, hedef)
        self.stat = dict(cow=0, onek_blok=0)

    def bos(self):
        return len(self.serbest)

    def _al(self):
        if not self.serbest:
            raise BellekDoldu
        b, _ = self.serbest.popitem(last=False)
        h = self.blok_hash.pop(b, None)              # blok yeniden kullanılıyor: eski özetini sil
        if h is not None:
            self.hash_blok.pop(h, None)
        self.ref[b] = 1
        return b

    def _birak(self, b):
        self.ref[b] -= 1
        if self.ref[b] == 0:
            self.serbest[b] = None                   # listenin sonuna; özeti (varsa) kalır: ön ek önbelleği

    def gerekli_blok(self, dizi, hedef):
        """Dizi n_onb -> hedef token'a ilerlerken gereken YENİ fiziksel blok sayısı (yazınca kopyala dahil)."""
        B = self.B
        yeni = max(0, -(-hedef // B) - len(dizi.tablo))
        bi = dizi.n_onb // B
        if dizi.n_onb % B != 0 and bi < len(dizi.tablo) and self.ref[dizi.tablo[bi]] > 1 and dizi.n_onb < hedef:
            yeni += 1
        return yeni

    def ayir(self, dizi, hedef):
        if self.gerekli_blok(dizi, hedef) > self.bos():
            raise BellekDoldu
        B = self.B
        bi = dizi.n_onb // B
        if dizi.n_onb % B != 0 and bi < len(dizi.tablo) and self.ref[dizi.tablo[bi]] > 1 and dizi.n_onb < hedef:
            eski = dizi.tablo[bi]                    # paylaşılan, yarı dolu blok: yazmadan önce kopyala
            yeni = self._al()
            self.kopyalar.append((eski, yeni))
            self._birak(eski)
            dizi.tablo[bi] = yeni
            self.stat["cow"] += 1
        while len(dizi.tablo) < -(-hedef // B):
            dizi.tablo.append(self._al())

    def catalla(self, dizi):
        """Paralel örnekleme / ışın: tabloyu kopyala, her fiziksel blokun referans sayacını artır (veri kopyalanmaz)."""
        c = Dizi(dizi.tok)
        c.tablo, c.n_onb, c.istem, c.hedef = list(dizi.tablo), dizi.n_onb, dizi.istem, dizi.hedef
        for b in c.tablo:
            self.ref[b] += 1
        return c

    def birak(self, dizi):
        for b in dizi.tablo:
            self._birak(b)
        dizi.tablo = []

    # ---- ön ek önbelleği: tam bloğun özeti = hash(önceki blokların özeti, bu bloğun token'ları)
    def _zincir(self, onceki, tokenlar):
        return hash((onceki, tuple(tokenlar)))

    def onek_esle(self, dizi):
        B, h, n = self.B, 0, 0
        while (n + 1) * B <= len(dizi.tok) - 1:      # son token'ın logit'i gerekir: en az 1 token hesaplanmalı
            h2 = self._zincir(h, dizi.tok[n * B:(n + 1) * B])
            b = self.hash_blok.get(h2)
            if b is None:
                break
            if self.ref[b] == 0:
                del self.serbest[b]                  # serbest listedeki bloğu diriltir
            self.ref[b] += 1
            dizi.tablo.append(b)
            h, n = h2, n + 1
        dizi.n_onb = n * B
        self.stat["onek_blok"] += n
        return n * B

    def kaydet(self, dizi):
        B, h = self.B, 0
        for n in range(dizi.n_onb // B):
            h = self._zincir(h, dizi.tok[n * B:(n + 1) * B])
            b = dizi.tablo[n]
            if h not in self.hash_blok:
                self.hash_blok[h] = b
                self.blok_hash[b] = h


# ================================================================ PagedAttention (denk. (4)) ve motor
def paged_dikkat_blok(q, Kh, Vh, tablo, L, B):
    """Denk. (4): tek sorgu için blok blok skor, tüm bloklar üzerinde softmax, blok blok değer toplamı.
    q: (h, dh); Kh, Vh: (N_blok, h, B, dh) fiziksel havuz; tablo: fiziksel blok kimlikleri; L: önbellekteki token sayısı."""
    dh = q.size(-1)
    skor = []
    for j, b in enumerate(tablo):
        n = min(B, L - j * B)
        skor.append(torch.einsum("hd,hbd->hb", q, Kh[b][:, :n]) / math.sqrt(dh))
    a = torch.cat(skor, 1).softmax(-1)               # (h, L): payda TÜM bloklar üzerinden
    o = torch.zeros_like(q)
    for j, b in enumerate(tablo):
        n = min(B, L - j * B)
        o = o + torch.einsum("hb,hbd->hd", a[:, j * B:j * B + n], Vh[b][:, :n])
    return o


class PagedMotor:
    """KVGPT (G = h) için sayfalı KV önbellek: katman başına fiziksel havuz (N_blok, G, B, dh); dizi başına blok tablosu."""

    def __init__(self, model, n_blok, B, tohum=0):
        c = model.cfg
        self.m, self.B, self.M, self.G = model, B, c["M"], c["G"]
        self.h, self.dh = c["h"], c["d"] // c["h"]
        assert self.h == self.G
        sek = (n_blok, self.G, B, self.dh)
        self.K = [torch.zeros(sek, device=AYGIT) for _ in range(self.M)]
        self.V = [torch.zeros(sek, device=AYGIT) for _ in range(self.M)]
        self.yon = BlokYoneticisi(n_blok, B, tohum)
        self.islenen = 0                              # ileri geçişte hesaplanan token sayısı

    def _kopyalari_uygula(self):
        for s, d in self.yon.kopyalar:
            for l in range(self.M):
                self.K[l][d] = self.K[l][s]
                self.V[l][d] = self.V[l][s]
        self.yon.kopyalar = []

    @torch.no_grad()
    def ileri(self, isler, blok_dongusu=False):
        """isler: [(dizi, n_yeni)]. Her dizi için tok[n_onb : n_onb + n_yeni] işlenir, K ve V bloklara yazılır.
        Döner: her işin son token logiti (V,). Tek ileri geçişte ön doldurma ve kod çözme karışık olabilir."""
        m, B = self.m, self.B
        ids, pos, blk, ofs, kes = [], [], [], [], []
        for dizi, n in isler:
            self.yon.ayir(dizi, dizi.n_onb + n)
            for t in range(dizi.n_onb, dizi.n_onb + n):
                ids.append(dizi.tok[t]); pos.append(t)
                blk.append(dizi.tablo[t // B]); ofs.append(t % B)
            kes.append(len(ids))
        self._kopyalari_uygula()
        ids, pos, blk, ofs = (torch.tensor(a, device=AYGIT) for a in (ids, pos, blk, ofs))
        x = m.emb(ids)                                # (N, d)
        for l, b in enumerate(m.bloklar):
            a = b.attn
            hh = b.norm1(x)
            cos, sin = a.cos[pos][:, None, :], a.sin[pos][:, None, :]
            q = a.W_q(hh).view(-1, self.h, self.dh)
            k = a.W_k(hh).view(-1, self.G, self.dh)
            v = a.W_v(hh).view(-1, self.G, self.dh)
            q = q * cos + d7.dondur_yari(q) * sin
            k = k * cos + d7.dondur_yari(k) * sin     # anahtar RoPE ile döndürülmüş saklanır (Ders 0013)
            self.K[l][blk, :, ofs] = k
            self.V[l][blk, :, ofs] = v
            o = torch.empty_like(q)
            bas = 0
            for (dizi, n), son in zip(isler, kes):
                P = dizi.n_onb
                L = P + n
                tablo = dizi.tablo[:-(-L // B)]
                qs = q[bas:son]                       # (n, h, dh)
                if blok_dongusu and n == 1:
                    o[bas] = paged_dikkat_blok(qs[0], self.K[l], self.V[l], tablo, L, B)
                else:
                    Kg = self.K[l][tablo].permute(1, 0, 2, 3).reshape(self.G, -1, self.dh)[:, :L]
                    Vg = self.V[l][tablo].permute(1, 0, 2, 3).reshape(self.G, -1, self.dh)[:, :L]
                    maske = torch.arange(L, device=AYGIT)[None, :] <= (P + torch.arange(n, device=AYGIT))[:, None]
                    og = F.scaled_dot_product_attention(qs.transpose(0, 1)[None], Kg[None], Vg[None], attn_mask=maske)
                    o[bas:son] = og[0].transpose(0, 1)
                bas = son
            x = x + a.W_o(o.reshape(-1, self.h * self.dh))
            x = x + b.ffn(b.norm2(x))
        son_idx = torch.tensor([s - 1 for s in kes], device=AYGIT)
        logit = m.bas(m.son_norm(x[son_idx]))
        for dizi, n in isler:
            dizi.n_onb += n
            self.yon.kaydet(dizi)
        self.islenen += len(ids)
        return logit

    # ---- önleme (preemption)
    def takas_cik(self, dizi):
        veri = [(self.K[l][dizi.tablo].cpu(), self.V[l][dizi.tablo].cpu()) for l in range(self.M)]
        nb = len(dizi.tablo)
        self.yon.birak(dizi)
        return veri, nb

    def takas_gir(self, dizi, veri, nb):
        for _ in range(nb):
            dizi.tablo.append(self.yon._al())
        for l, (k, v) in enumerate(veri):
            self.K[l][dizi.tablo] = k.to(AYGIT)
            self.V[l][dizi.tablo] = v.to(AYGIT)

    def yeniden_hesaplamaya_at(self, dizi):
        self.yon.birak(dizi)
        dizi.n_onb = 0


def yeni_model(gpt):
    return kv13.KVGPT.gptden(gpt, gpt.cfg["h"]).eval()


def yaz_tablo(d):
    return f"dizi {d.id}: tablo {d.tablo}, dolu {d.n_onb}"


# ================================================================ bölümler
def bolum_kurulum():
    baslik("1. Kurulum")
    print(f"Python {platform.python_version()}, torch {torch.__version__}, aygıt {torch.cuda.get_device_name(0)}, işletim sistemi {platform.system()}")
    var = importlib.util.find_spec("vllm") is not None
    print(f"vLLM kurulu mu: {'evet' if var else 'hayır'} (Windows'ta resmî destek yok; bu derste vLLM ÇALIŞTIRILMADI)")
    gpt = gpt8.yukle(aygit=AYGIT).eval()
    m = yeni_model(gpt)
    c = m.cfg
    kv_tok = 2 * c["M"] * c["G"] * (c["d"] // c["h"]) * 4
    print(f"Ders 0008 GPT'si: V={c['V']}, d={c['d']}, h={c['h']}, d_k={c['d'] // c['h']}, M={c['M']}; fp32 KV = 2*M*h*d_k*4 = {kv_tok} bayt/token")
    return gpt, m, kv_tok


def bolum_kv_bayt():
    baslik("2. KV önbellek bayt hesabı (§3)")
    opt = 2 * 5120 * 40 * 2
    print(f"OPT-13B: 2 (K,V) * 5120 * 40 katman * 2 bayt (fp16) = {opt} bayt = {opt / 1024:.0f} KiB/token; 2048 token: {opt * 2048 / 2**30:.3f} GiB = {opt * 2048 / 1e9:.3f} GB")
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(QWEN)
    L, Hkv, Hq, d = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.num_attention_heads, cfg.hidden_size
    dh = d // Hq
    bayt = 2 * L * Hkv * dh * 2
    print(f"Qwen2.5-0.5B: M={L}, H_kv={Hkv}, H={Hq}, d_k={dh}, bf16: 2*{L}*{Hkv}*{dh}*2 = {bayt} bayt/token = {bayt / 1024:.0f} KiB; "
          f"blok (B=16) = {16 * bayt / 1024:.0f} KiB; 2048 token = {bayt * 2048 / 2**20:.0f} MiB")
    return bayt, dict(L=L, Hkv=Hkv, dh=dh)


def bolum_elle_blok():
    baslik("3. Elle örnek: blok tablosu (Şekil 6) ve yazınca kopyala (Şekil 8); B=4, havuz 8 blok")
    yon = BlokYoneticisi(8, 4, tohum=1)
    print(f"serbest liste (karışık): {list(yon.serbest)}")
    a = Dizi(range(100, 107))                        # 7 token'lık istem
    yon.ayir(a, 7)
    a.n_onb = 7
    print(f"istem 7 token: ceil(7/4) = {-(-7 // 4)} blok. {yaz_tablo(a)}; son blokta {7 - 4} dolu, {4 - 3} boş")
    for adim in (1, 2):
        a.tok.append(900 + adim)
        yon.ayir(a, a.n_onb + 1)
        a.n_onb += 1
        print(f"kod çözme adımı {adim}: {yaz_tablo(a)}; blok sayısı {len(a.tablo)}")
    dogru("7 token -> 2 blok; 8. token blok 2'de değil; 9. token yeni blok", len(a.tablo) == 3 and a.n_onb == 9)
    b = Dizi(range(200, 206))
    yon.ayir(b, 6)
    b.n_onb = 6
    print(f"ikinci istem 6 token: {yaz_tablo(b)}; serbest blok {yon.bos()}; fiziksel kimlikler bitişik değil: A={a.tablo}, B={b.tablo}")
    yon.birak(a)
    yon.birak(b)
    # yazınca kopyala: 7 token'lık istem, iki örnek
    yon2 = BlokYoneticisi(8, 4, tohum=1)
    s1 = Dizi(range(100, 107))
    yon2.ayir(s1, 7)
    s1.n_onb = 7
    s2 = yon2.catalla(s1)
    print(f"çatallama: iki örnek aynı tabloyu paylaşır: {s1.tablo} ve {s2.tablo}; referans sayaçları {[yon2.ref[x] for x in s1.tablo]}; kullanılan fiziksel blok {8 - yon2.bos()}")
    s1.tok.append(1)
    yon2.ayir(s1, 8)                                 # yarı dolu son bloğa yazacak: ref=2 -> kopyala
    print(f"örnek 1 8. token'ı yazıyor: kopya (kaynak, hedef) = {yon2.kopyalar}; s1 tablo {s1.tablo}; sayaçlar "
          f"{[yon2.ref[x] for x in s1.tablo]}; s2 tablo {s2.tablo}, sayaçlar {[yon2.ref[x] for x in s2.tablo]}")
    yon2.kopyalar = []
    s1.n_onb = 8
    s2.tok.append(2)
    yon2.ayir(s2, 8)
    print(f"örnek 2 yazıyor: kopya yok mu? {yon2.kopyalar == []}; s2 tablo {s2.tablo}; sayaç {[yon2.ref[x] for x in s2.tablo]}")
    kullanilan = 8 - yon2.bos()
    dogru("yazınca kopyala: 8 token'dan sonra 3 fiziksel blok (paylaşılmasa 4)", kullanilan == 3 and yon2.stat["cow"] == 1,
          f"kullanılan {kullanilan}, kopya {yon2.stat['cow']}")


def bolum_elle_israf():
    baslik("4. Elle örnek: bitişik ayırma ve sayfalı ayırma israfı (3 istem, en uzun uzunluk 512, B=16)")
    ist = [(7, 5, 2), (30, 50, 20), (100, 300, 100)]            # (istem, çıktı, şimdiye dek üretilen)
    Lmax, B = 512, 16
    print("istem p, çıktı o, üretilen g -> kullanılan p+g | Max rezerv | Pow2 rezerv | Oracle rezerv | sayfalı (ceil((p+g)/16)*16)")
    top = dict(k=0, mx=0, p2=0, o=0, sf=0)
    for p, o, g in ist:
        k = p + g
        mx, p2, orc, sf = Lmax, 1 << (p + o - 1).bit_length(), p + o, -(-k // B) * B
        print(f"  p={p:3d} o={o:3d} g={g:3d} -> {k:4d} | {mx:4d} | {p2:4d} | {orc:4d} | {sf:4d}")
        for a, v in zip(("k", "mx", "p2", "o", "sf"), (k, mx, p2, orc, sf)):
            top[a] += v
    print(f"toplam kullanılan {top['k']}; verim: Max {top['k'] / top['mx']:.3f}, Pow2 {top['k'] / top['p2']:.3f}, "
          f"Oracle {top['k'] / top['o']:.3f}, sayfalı {top['k'] / top['sf']:.3f}")
    dogru("sayfalı israf <= istem başına B-1 slot", top["sf"] - top["k"] <= len(ist) * (B - 1), f"{top['sf'] - top['k']} <= {len(ist) * (B - 1)}")


def bolum_elle_batch():
    baslik("4b. Elle örnek: statik batch ve sürekli batch (4 slot, 8 istek, çıktı uzunlukları verili, ön doldurma maliyeti yok)")
    o = [10, 40, 25, 100, 30, 5, 60, 20]
    S = 4
    adim_st, slot_st = 0, 0
    for k in range(0, len(o), S):
        g = o[k:k + S]
        adim_st += max(g)
        slot_st += S * max(g)
        print(f"  statik grup {g}: {max(g)} adım, {S * max(g)} slot-adım, kullanılan {sum(g)}")
    kal = list(o)
    cal = [kal.pop(0) for _ in range(S)]
    adim_s = 0
    while cal:
        adim_s += 1
        cal = [c - 1 for c in cal]
        cal = [c for c in cal if c > 0]
        while kal and len(cal) < S:
            cal.append(kal.pop(0))
    print(f"toplam token {sum(o)}; statik: {adim_st} adım, slot doluluğu {sum(o) / slot_st:.4f}; sürekli: {adim_s} adım, alt sınır ceil({sum(o)}/{S}) = {-(-sum(o) // S)}; "
          f"sürekli/statik hız {adim_st / adim_s:.2f}x")
    dogru("sürekli batch adım sayısı <= statik", adim_s <= adim_st)


def bolum_vllm_bellek():
    baslik("4c. vLLM KV havuzu boyutu: blok sayısı = KV'ye kalan bayt / blok baytı")
    kvt = 2 * 5120 * 40 * 2
    print(f"makale Tablo 1 (13B, A100 40 GB): parametre 26 GB, KV için 12 GB; 12 GiB / {kvt} bayt = {12 * 2**30 / kvt:.0f} slot (makale 15.7K); B=16 ile {12 * 2**30 / kvt / 16:.0f} blok")
    GiB = 2**30
    kvq = 2 * 24 * 2 * 64 * 2
    for util in (0.3, 0.5, 0.9):
        kalan = 16 * GiB * util - 1.0 * GiB - 1.0 * GiB                   # ağırlık ~1 GiB, etkinleştirme ve CUDA bağlamı için 1 GiB (varsayım)
        blok = int(kalan // (16 * kvq))
        print(f"Qwen2.5-0.5B, 16 GiB kart, gpu_memory_utilization={util}: (16*{util} - 1 - 1) GiB = {kalan / GiB:.2f} GiB / {16 * kvq} bayt/blok = {blok} blok = {blok * 16} token")


# ---------------------------------------------------------------- PagedAttention doğrulama
def bolum_elle_dikkat():
    baslik("4d. Elle örnek: PagedAttention, d_k=1, q=1, k=(0,1,2), v=(1,2,3), B=2 (bloklar fiziksel 3 ve 0)")
    q, k, v = 1.0, [0.0, 1.0, 2.0], [1.0, 2.0, 3.0]
    e = [math.exp(q * x) for x in k]
    Z = sum(e)
    o = sum(w * x for w, x in zip(e, v)) / Z
    print(f"skor s_j = q k_j = {k}; exp = {[round(x, 4) for x in e]}; Z = {Z:.4f}; sıradan dikkat çıkışı = {o:.4f}")
    bloklar = [(0, 2), (2, 3)]                                 # mantıksal blok 0: j=0,1; blok 1: j=2
    toplam = 0.0
    for b, (a0, a1) in enumerate(bloklar):
        z_b = sum(e[a0:a1])
        A = [x / Z for x in e[a0:a1]]
        kat = sum(w * x for w, x in zip(A, v[a0:a1]))
        toplam += kat
        print(f"  blok {b}: üstel toplamı z = {z_b:.4f}; ağırlıklar A = {[round(x, 5) for x in A]}; katkı = {kat:.4f}")
    print(f"blok katkılarının toplamı = {toplam:.4f} (payda ortak Z)")
    yanlis = 0.0
    for a0, a1 in bloklar:
        ee = e[a0:a1]
        yanlis += sum(w * x for w, x in zip(ee, v[a0:a1])) / sum(ee)
    print(f"yanlış: her blok kendi payda ile = {yanlis:.4f}")
    Kh = torch.zeros(4, 1, 2, 1, dtype=torch.float64)
    Vh = torch.zeros(4, 1, 2, 1, dtype=torch.float64)
    Kh[3, 0, :, 0], Vh[3, 0, :, 0] = torch.tensor([0.0, 1.0], dtype=torch.float64), torch.tensor([1.0, 2.0], dtype=torch.float64)
    Kh[0, 0, 0, 0], Vh[0, 0, 0, 0] = 2.0, 3.0
    pg = paged_dikkat_blok(torch.tensor([[1.0]], dtype=torch.float64), Kh, Vh, [3, 0], 3, 2)
    print(f"paged_dikkat_blok (tablo [3, 0], L=3) = {float(pg):.4f}")
    dogru("blok toplamı = sıradan dikkat = kod", abs(toplam - o) < 1e-12 and abs(float(pg) - o) < 1e-12)


def bolum_paged_sayisal():
    baslik("5. PagedAttention = sıradan dikkat (denk. (4)); bitişik olmayan bloklarda")
    g = torch.Generator().manual_seed(0)
    B, h, dh, L = 4, 3, 8, 10
    N = 12
    Kd = torch.randn(h, L, dh, generator=g, dtype=torch.float64)
    Vd = torch.randn(h, L, dh, generator=g, dtype=torch.float64)
    q = torch.randn(h, dh, generator=g, dtype=torch.float64)
    tablo = [7, 2, 9]                                           # mantıksal 0,1,2 -> fiziksel 7,2,9
    Kh = torch.randn(N, h, B, dh, generator=g, dtype=torch.float64)   # havuz çöple dolu
    Vh = torch.randn(N, h, B, dh, generator=g, dtype=torch.float64)
    for j, b in enumerate(tablo):
        n = min(B, L - j * B)
        Kh[b][:, :n] = Kd[:, j * B:j * B + n]
        Vh[b][:, :n] = Vd[:, j * B:j * B + n]
    s = torch.einsum("hd,hld->hl", q, Kd) / math.sqrt(dh)
    ref = torch.einsum("hl,hld->hd", s.softmax(-1), Vd)
    pg = paged_dikkat_blok(q, Kh, Vh, tablo, L, B)
    f = float((pg - ref).abs().max())
    print(f"L={L}, B={B}, blok tablosu {tablo} (son blokta {L - 2 * B} dolu slot); en büyük fark {f:.2e} (float64)")
    dogru("PagedAttention (blok blok) = sıradan dikkat", f < 1e-12)
    # yanlış payda: her bloğu kendi içinde normalleştirmek
    yanlis = torch.zeros_like(q)
    for j, b in enumerate(tablo):
        n = min(B, L - j * B)
        sj = (torch.einsum("hd,hbd->hb", q, Kh[b][:, :n]) / math.sqrt(dh)).softmax(-1)
        yanlis = yanlis + torch.einsum("hb,hbd->hd", sj, Vh[b][:, :n])
    print(f"yanlış (her blok kendi içinde softmax, payda ortak değil): fark {float((yanlis - ref).abs().max()):.3f}")
    # havuzdaki başka (çöp) slotlar etkilemez
    Kh2 = Kh.clone()
    Kh2[7][:, :] += 0.0
    bos = [b for b in range(N) if b not in tablo]
    Kh2[bos] = torch.randn(len(bos), h, B, dh, generator=g, dtype=torch.float64) * 100
    f2 = float((paged_dikkat_blok(q, Kh2, Vh, tablo, L, B) - ref).abs().max())
    dogru("başka blokların içeriği sonucu değiştirmez", f2 < 1e-12, f"fark {f2:.1e}")


def uret_dense(m, ids, n):
    o, _ = kv13.uret_onbellekli(m, torch.tensor([ids], device=AYGIT), n)
    return o[0].tolist()


def bolum_surekli_batch(m, dogr_veri):
    baslik("6. Gerçek model: sürekli batch + sayfalı KV önbellek; çıktı bitişik önbellekli üretimle aynı mı")
    B = 16
    uz = [5, 12, 20, 33, 9]
    hedef = [30, 10, 24, 40, 16]
    istemler = [[int(t) for t in dogr_veri[1000 + 97 * i:1000 + 97 * i + uz[i]]] for i in range(5)]
    ref = [uret_dense(m, istemler[i], hedef[i])[uz[i]:] for i in range(5)]
    sonuc = {}
    for ad, blok_d in (("gather", False), ("denk.(4) blok döngüsü", True)):
        mot = PagedMotor(m, 64, B, tohum=3)
        diziler = []
        for i in range(5):
            d = Dizi(istemler[i])
            d.hedef = hedef[i]
            diziler.append(d)
        bekleyen, calisan = deque(diziler), []
        maks, it, tepe, kayit = 3, 0, 0, []
        while bekleyen or calisan:
            while bekleyen and len(calisan) < maks:
                calisan.append(bekleyen.popleft())
            isler = [(d, len(d.tok) - d.n_onb) for d in calisan]
            lg = mot.ileri(isler, blok_dongusu=blok_d)
            kayit.append((it, [(d.id, n) for d, n in isler], mot.yon.n - mot.yon.bos()))
            for d, l in zip(calisan, lg):
                d.tok.append(int(l.argmax()))
            for d in [d for d in calisan if len(d.tok) - d.istem >= d.hedef]:
                mot.yon.birak(d)
                calisan.remove(d)
            tepe = max(tepe, mot.yon.n - mot.yon.bos())
            it += 1
        uyum = sum(diziler[i].tok[uz[i]:] == ref[i] for i in range(5))
        sonuc[ad] = (uyum, it, tepe, mot.islenen)
        dogru(f"[{ad}] 5 istemin üretimi bitişik KV önbellekli üretimle token token aynı", uyum == 5, f"{uyum}/5; {it} yineleme; tepe {tepe} blok")
        if not blok_d:
            for k in kayit[:3] + kayit[10:11]:
                print(f"  yineleme {k[0]}: (dizi, bu adımda işlenen token) {k[1]}; kullanılan blok {k[2]}")
            print(f"  hesaplanan toplam token {mot.islenen}; bitişik ayırma toplamı {sum(uz) + sum(hedef) - 5}")
    # blok tablosu bitişik değil mi?
    mot = PagedMotor(m, 64, B, tohum=3)
    d = Dizi(istemler[3])
    mot.ileri([(d, len(d.tok))])
    print(f"33 token'lık istemin blok tablosu (fiziksel): {d.tablo} (karışık serbest liste; sıralı değil)")
    return sonuc


def bolum_parcali_onDoldurma(m, dogr_veri):
    baslik("7. Parçalı ön doldurma (chunked prefill): 150 token'lık istem, parça 32")
    ids = [int(t) for t in dogr_veri[3000:3150]]
    B = 16
    mot = PagedMotor(m, 32, B)
    a = Dizi(ids)
    la = mot.ileri([(a, 150)])[0]
    mot2 = PagedMotor(m, 32, B)
    b = Dizi(ids)
    adim = 0
    while b.n_onb < 150:
        n = min(32, 150 - b.n_onb)
        lb = mot2.ileri([(b, n)])[0]
        adim += 1
    f = float((la - lb).abs().max())
    print(f"tek geçiş ve {adim} parça: son token logit farkı {f:.2e}; hesaplanan token {mot.islenen} ve {mot2.islenen}")
    dogru("parçalı ön doldurma = tek geçiş (eşik 1e-4)", f < 1e-4)
    ref = uret_dense(m, ids, 20)[150:]
    for d, mt in ((a, mot), (b, mot2)):
        out = []
        lg = la if d is a else lb
        for _ in range(20):
            t = int(lg.argmax())
            out.append(t)
            d.tok.append(t)
            lg = mt.ileri([(d, 1)])[0]
        dogru("  sonraki 20 token bitişik üretimle aynı", out == ref)


def bolum_onek_onbellegi(m, dogr_veri):
    baslik("8. Ön ek önbelleği: 48 token'lık ortak sistem istemi, B=16 (3 tam blok), 4 istek")
    B = 16
    sistem = [int(t) for t in dogr_veri[5000:5048]]
    ekler = [[int(t) for t in dogr_veri[6000 + 40 * i:6000 + 40 * i + 10 + i]] for i in range(4)]
    sonuc = {}
    for ad, acik in (("önbellek kapalı", False), ("önbellek açık", True)):
        mot = PagedMotor(m, 32, B, tohum=2)
        lgs = []
        for i in range(4):
            d = Dizi(sistem + ekler[i])
            if acik:
                mot.yon.onek_esle(d)
            n = len(d.tok) - d.n_onb
            lgs.append(mot.ileri([(d, n)])[0])
            mot.yon.birak(d)
        sonuc[ad] = (lgs, mot.islenen, mot.yon.stat["onek_blok"])
        print(f"{ad}: ön doldurmada hesaplanan token {mot.islenen}; eşleşen blok {mot.yon.stat['onek_blok']}")
    f = max(float((a - b).abs().max()) for a, b in zip(sonuc["önbellek kapalı"][0], sonuc["önbellek açık"][0]))
    kap, ac = sonuc["önbellek kapalı"][1], sonuc["önbellek açık"][1]
    toplam = sum(48 + 10 + i for i in range(4))
    print(f"toplam istem token'ı {toplam}; açıkken hesaplanan {ac} (= {toplam} - 3 istek * 48); tasarruf {1 - ac / kap:.1%}")
    dogru("ön ek önbelleği logit'i değiştirmez (eşik 1e-4)", f < 1e-4, f"fark {f:.2e}")
    dogru("tasarruf = 3 * 48 token", kap - ac == 3 * 48)
    return kap, ac


def bolum_paralel_ornekleme(m, dogr_veri):
    baslik("9. Paralel örnekleme: 21 token'lık istem, 3 örnek, sıcaklık 1.0; yazınca kopyala ve blok tasarrufu")
    B, n_ornek, n_uret = 16, 3, 20
    ids = [int(t) for t in dogr_veri[8000:8021]]
    mot = PagedMotor(m, 32, B, tohum=5)
    d0 = Dizi(ids)
    lg0 = mot.ileri([(d0, 21)])[0]
    ornekler = [d0] + [mot.yon.catalla(d0) for _ in range(n_ornek - 1)]
    print(f"çatallama sonrası: tablo {d0.tablo}, sayaçlar {[mot.yon.ref[b] for b in d0.tablo]}, kullanılan blok {mot.yon.n - mot.yon.bos()}")
    gen = [torch.Generator().manual_seed(100 + i) for i in range(n_ornek)]
    lg = [lg0] * n_ornek
    cikti = [[] for _ in range(n_ornek)]
    pik = 0
    for adim in range(n_uret):
        for i in range(n_ornek):
            t = int(torch.multinomial(lg[i].float().softmax(-1).cpu(), 1, generator=gen[i]))
            cikti[i].append(t)
            ornekler[i].tok.append(t)
        lgs = mot.ileri([(o, 1) for o in ornekler])
        lg = [lgs[i] for i in range(n_ornek)]
        pik = max(pik, mot.yon.n - mot.yon.bos())
        if adim == 0:
            print(f"ilk kod çözme adımı: yazınca kopyala sayısı {mot.yon.stat['cow']}; kullanılan blok {mot.yon.n - mot.yon.bos()}; "
                  f"tablolar {[o.tablo for o in ornekler]}")
    # referans: her örnek bağımsız, bitişik önbellek, aynı rastgele sayılar
    uyum = 0
    for i in range(n_ornek):
        g2 = torch.Generator().manual_seed(100 + i)
        onb = kv13.onbellek_kur(m, 1, 21 + n_uret)
        with torch.no_grad():
            l = m(torch.tensor([ids], device=AYGIT), onb=onb)[:, -1][0]
            out = []
            for _ in range(n_uret):
                t = int(torch.multinomial(l.float().softmax(-1).cpu(), 1, generator=g2))
                out.append(t)
                l = m(torch.tensor([[t]], device=AYGIT), onb=onb)[:, -1][0]
        uyum += out == cikti[i]
    dogru("3 örneğin token'ları bağımsız bitişik üretimle aynı (aynı rastgele sayılar)", uyum == 3, f"{uyum}/3")
    ayri = n_ornek * (-(-(21 + n_uret) // B))
    print(f"fiziksel blok: sayfalı paylaşımlı {pik}; paylaşımsız {ayri} (3 * ceil(41/16) = 3 * 3); tasarruf {1 - pik / ayri:.1%}")
    print(f"yazınca kopyala toplamı {mot.yon.stat['cow']}; tüm örneklerde hesaplanan token {mot.islenen} (istem yalnız 1 kez: 21 + 3*20 = {21 + 3 * 20})")
    dogru("istem KV'si bir kez hesaplandı", mot.islenen == 21 + n_ornek * n_uret)
    return pik, ayri


def bolum_onleme(m, dogr_veri):
    baslik("10. Önleme (preemption): takas ve yeniden hesaplama; devamın aynı olduğu")
    B = 16
    ids = [int(t) for t in dogr_veri[9000:9040]]
    ref = uret_dense(m, ids, 30)[40:]
    sonuc = {}
    for ad in ("kesintisiz", "takas", "yeniden hesaplama"):
        mot = PagedMotor(m, 16, B, tohum=4)
        d = Dizi(ids)
        lg = mot.ileri([(d, 40)])[0]
        out = []
        bayt, hesap = 0, 0
        for adim in range(30):
            t = int(lg.argmax())
            out.append(t)
            d.tok.append(t)
            if adim == 9:                                    # 10 token üretildi, bellek doldu: bu dizi önlenir
                if ad == "takas":
                    veri, nb = mot.takas_cik(d)
                    bayt = sum(k.numel() + v.numel() for k, v in veri) * 4
                    mot.takas_gir(d, veri, nb)               # yer açıldı: geri getir (başka fiziksel bloklara)
                elif ad == "yeniden hesaplama":
                    mot.yeniden_hesaplamaya_at(d)
                    hesap = len(d.tok) - 1
            n = len(d.tok) - d.n_onb
            if ad == "yeniden hesaplama" and adim == 9:
                n = len(d.tok)
            lg = mot.ileri([(d, n)])[0]
        sonuc[ad] = out
        ek = f"; {bayt} bayt takas ({bayt / 2**10:.0f} KiB), 0 token yeniden hesaplandı" if ad == "takas" else (
            f"; {hesap + 1} token tek ileri geçişte yeniden hesaplandı" if ad == "yeniden hesaplama" else "")
        dogru(f"{ad}: 30 token bitişik üretimle aynı", out == ref, ek.strip("; "))
    return sonuc


# ================================================================ benzetimler
def is_yuku(n, tohum):
    rng = np.random.default_rng(tohum)
    p = np.clip(np.round(rng.lognormal(math.log(160), 0.8, n)), 8, 1024).astype(int)
    o = np.clip(np.round(rng.lognormal(math.log(120), 0.9, n)), 4, 1024).astype(int)
    return p, o


class BitisikHavuz:
    """Bitişik KV ayırıcı: ilk uyan boşluk (first-fit). Dış parçalanma burada ölçülür."""

    def __init__(self, N):
        self.bos = [(0, N)]

    def al(self, n):
        for i, (a, l) in enumerate(self.bos):
            if l >= n:
                if l == n:
                    self.bos.pop(i)
                else:
                    self.bos[i] = (a + n, l - n)
                return a
        return None

    def birak(self, a, n):
        self.bos.append((a, n))
        self.bos.sort()
        out = [self.bos[0]]
        for s, l in self.bos[1:]:
            if out[-1][0] + out[-1][1] == s:
                out[-1] = (out[-1][0], out[-1][1] + l)
            else:
                out.append((s, l))
        self.bos = out

    def toplam(self):
        return sum(l for _, l in self.bos)


def simule_bitisik(p, o, N, rezerv):
    """Doymuş kuyruk, FCFS, her yinelemede her çalışan istek 1 token üretir. Döner: yineleme, ortalama batch, bellek payları."""
    kuy = deque(range(len(p)))
    cal = {}
    al = BitisikHavuz(N)
    it, top = 0, dict(kul=0.0, gelecek=0.0, bos_ic=0.0, dis=0.0, serbest=0.0)
    batch, n_ol = 0, 0
    while kuy or cal:
        while kuy:
            i = kuy[0]
            r = rezerv(p[i], o[i])
            a = al.al(r)
            if a is None:
                break
            kuy.popleft()
            cal[i] = [a, r, int(p[i]), 0]
        if kuy:                                              # doymuş dönem: bellek payları
            kul = sum(v[2] for v in cal.values())
            rez = sum(v[1] for v in cal.values())
            son = sum(p[i] + o[i] for i in cal)
            gel = son - kul
            top["kul"] += kul / N
            top["gelecek"] += gel / N
            top["bos_ic"] += (rez - son) / N
            r_bas = rezerv(p[kuy[0]], o[kuy[0]])
            engel = al.toplam() >= r_bas                    # toplam boş yeter ama bitişik boşluk yok: dış parçalanma
            top["dis"] += al.toplam() / N if engel else 0.0
            top["serbest"] += 0.0 if engel else al.toplam() / N
            batch += len(cal)
            n_ol += 1
        it += 1
        for i in list(cal):
            v = cal[i]
            v[2] += 1
            v[3] += 1
            if v[3] >= o[i]:
                al.birak(v[0], v[1])
                del cal[i]
    pay = {k: v / n_ol for k, v in top.items()}
    return it, batch / n_ol, pay


def simule_sayfali(p, o, N, B):
    n_blok = N // B
    serbest = n_blok
    kuy = deque((int(i), int(p[i])) for i in range(len(p)))   # (kimlik, KV'si gereken token sayısı); önlenen başa döner
    cal = []                                                   # [kimlik, uzunluk, blok sayısı, üretilen]
    it, onleme, yeniden = 0, 0, 0
    top = dict(kul=0.0, bos_ic=0.0, serbest=0.0)
    batch, n_ol = 0, 0
    while kuy or cal:
        for r in list(cal):                                    # her çalışanın sıradaki token'ı için yer
            if r not in cal:
                continue
            gerek = -(-(r[1] + 1) // B)
            while gerek > r[2]:
                if serbest == 0:
                    v = cal[-1]                                # en son kabul edilen önlenir (FCFS'in tersi)
                    cal.remove(v)
                    serbest += v[2]
                    kuy.appendleft((v[0], v[1]))
                    onleme += 1
                    yeniden += v[1]
                    if v is r:
                        break
                    continue
                serbest -= 1
                r[2] += 1
        while kuy:
            i, L = kuy[0]
            gerek = -(-(L + 1) // B)
            if gerek > serbest:
                break
            kuy.popleft()
            serbest -= gerek
            uretilen = int(L - p[i]) if L >= p[i] else 0
            cal.append([i, L, gerek, uretilen])
        if kuy:
            kul = sum(r[1] for r in cal)
            blok = sum(r[2] for r in cal) * B
            top["kul"] += kul / N
            top["bos_ic"] += (blok - kul) / N
            top["serbest"] += serbest * B / N
            batch += len(cal)
            n_ol += 1
        it += 1
        for r in list(cal):
            r[1] += 1
            r[3] += 1
            if r[3] >= o[r[0]]:
                serbest += r[2]
                cal.remove(r)
    pay = {k: v / max(n_ol, 1) for k, v in top.items()}
    return it, batch / max(n_ol, 1), pay, onleme, yeniden


def bolum_israf():
    baslik("11. Benzetim: sabit KV havuzunda bitişik ayırma ve sayfalı ayırma (doymuş kuyruk, 300 istek, havuz 15 700 slot)")
    n, N, Lmax, B = 300, 15700, 2048, 16
    p, o = is_yuku(n, 0)
    print(f"istem uzunluğu: ortanca {int(np.median(p))}, ortalama {p.mean():.0f}, en çok {p.max()}; çıktı: ortanca {int(np.median(o))}, ortalama {o.mean():.0f}, en çok {o.max()}; toplam üretilen token {int(o.sum())}")
    print(f"havuz: {N} slot (OPT-13B, Tablo 1: 15.7K slot); bitişik Max rezervi {Lmax} slot/istek -> en çok {N // Lmax} eşzamanlı istek")
    sonuc = {}
    for ad, rez in (("Max (2048 rezerv)", lambda a, b: Lmax), ("Pow2 (2^k >= p+o)", lambda a, b: 1 << int(a + b - 1).bit_length()),
                    ("Oracle (tam p+o)", lambda a, b: int(a + b))):
        it, ort, pay = simule_bitisik(p, o, N, rez)
        sonuc[ad] = (it, ort, pay)
    it, ort, pay, onl, yen = simule_sayfali(p, o, N, B)
    sonuc[f"Sayfalı (B={B})"] = (it, ort, dict(kul=pay["kul"], gelecek=0.0, bos_ic=pay["bos_ic"], dis=0.0, serbest=pay["serbest"]))
    print(f"{'şema':22s} {'yineleme':>8s} {'ort.batch':>9s} | {'kullanılan':>10s} {'rezerv(gelecek)':>15s} {'kullanılmayan iç':>16s} {'dış parçalanma':>14s} {'boş artık':>10s} (havuz payı)")
    for ad, (it, ort, pay) in sonuc.items():
        print(f"{ad:22s} {it:8d} {ort:9.1f} | {pay['kul']:10.3f} {pay['gelecek']:15.3f} {pay['bos_ic']:16.3f} {pay['dis']:14.3f} {pay['serbest']:10.3f}")
    base = sonuc["Max (2048 rezerv)"][0]
    for ad, (it, ort, pay) in sonuc.items():
        print(f"  {ad:22s}: Max'a göre verim {base / it:.2f}x (yineleme sayısı oranı; her yineleme batch kadar token üretir)")
    print(f"sayfalı: önleme {onl} kez, yeniden hesaplanan token {yen}")
    dogru("sayfalı ortalama batch > Max ortalama batch", sonuc[f"Sayfalı (B={B})"][1] > sonuc["Max (2048 rezerv)"][1])
    return sonuc, (onl, yen)


def bolum_blok_boyutu():
    baslik("12. Blok boyutu ve iç parçalanma (aynı 300 istek, son uzunluk L = p+o)")
    p, o = is_yuku(300, 0)
    L = p + o
    print(f"{'B':>4s} {'ölçülen israf':>14s} {'kuram (B-1)/2/(L+(B-1)/2)':>32s} {'ortalama blok':>14s}")
    sonuc = []
    for B in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        slot = (-(-L // B) * B)
        israf = (slot - L).sum() / slot.sum()
        ort = ((B - 1) / 2) / (L.mean() + (B - 1) / 2)
        sonuc.append((B, israf))
        print(f"{B:4d} {israf:14.4f} {ort:32.4f} {slot.mean() / B:14.1f}")
    return sonuc


def bolum_paylasim():
    baslik("13. Paylaşım ile blok tasarrufu (paralel örnekleme, n çıktı; B=16)")
    B = 16
    print(f"{'istem':>6s} {'çıktı':>6s} {'n':>3s} {'paylaşımsız blok':>17s} {'paylaşımlı blok':>16s} {'tasarruf':>9s}")
    for pl, ol, n in ((21, 20, 3), (500, 100, 4), (100, 300, 4), (2000, 50, 8)):
        ayri = n * (-(-(pl + ol) // B))
        ort = -(-pl // B) if pl % B == 0 else pl // B                 # tam istem blokları paylaşılır
        pay = ort + n * (-(-(pl + ol) // B) - ort)
        print(f"{pl:6d} {ol:6d} {n:3d} {ayri:17d} {pay:16d} {1 - pay / ayri:9.1%}")


# ---------------------------------------------------------------- gerçek ölçüm: HF generate, eşzamanlı istek
def bolum_hf_olcum(kv_bayt, dim):
    baslik("14. Ölçüm: Hugging Face generate, Qwen2.5-0.5B-Instruct, bf16, eşzamanlı istek sayısı (vLLM çalıştırılmadı)")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN)
    model = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.bfloat16).to(AYGIT).eval()
    metin = ("The key and value vectors of every previous token are kept in memory so that each new token needs only one new row of attention. "
             "A serving system that reserves the maximum length for each request wastes most of that memory. ") * 40
    tum = tok(metin, return_tensors="pt").input_ids[0]
    P, N_UR = 64, 64
    torch.cuda.reset_peak_memory_stats()
    print(f"parametre {sum(x.numel() for x in model.parameters()):,}; istem {P} token, üretim {N_UR} token (EOS kapalı: min_new_tokens), açgözlü")

    def uret(ids, n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, min_new_tokens=n, do_sample=False,
                           pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    uret(tum[:P][None].to(AYGIT), 4)                       # ısınma
    satir = []
    print(f"{'eşzamanlı':>9s} {'TTFT (ms)':>10s} {'adım (ms)':>10s} {'verim token/s':>14s} {'verim/eşz.=1':>13s} {'tepe bellek MiB':>16s}")
    t1_ref = None
    for Bt in (1, 2, 4, 8, 16, 32, 64):
        ids = torch.stack([tum[7 * i:7 * i + P] for i in range(Bt)]).to(AYGIT)
        ttft = min(uret(ids, 1) for _ in range(2))
        tam = min(uret(ids, N_UR) for _ in range(2))
        adim = (tam - ttft) / (N_UR - 1)
        verim = Bt * N_UR / tam
        t1_ref = t1_ref or verim
        satir.append((Bt, ttft * 1e3, adim * 1e3, verim))
        print(f"{Bt:9d} {ttft * 1e3:10.1f} {adim * 1e3:10.2f} {verim:14.1f} {verim / t1_ref:13.2f} {torch.cuda.max_memory_allocated() / 2**20:16.0f}")
    # doğrusal uyum: adım = t0 + a*B
    Bs = np.array([s[0] for s in satir], float)
    ad = np.array([s[2] for s in satir])
    a, t0 = np.polyfit(Bs, ad, 1)
    print(f"kod çözme adımı ~ {t0:.2f} ms + {a:.3f} ms * B (doğrusal uyum); B=64'te adım B=1'in {ad[-1] / ad[0]:.2f} katı, verim {satir[-1][3] / satir[0][3]:.1f} katı")
    # ön doldurma: token başına maliyet
    pl = []
    for L in (128, 512, 1024, 2048):
        ids = tum[:L][None].to(AYGIT) if tum.numel() >= L else tum.repeat(L // tum.numel() + 1)[:L][None].to(AYGIT)
        torch.cuda.synchronize()
        best = 1e9
        for _ in range(3):
            t0_ = time.perf_counter()
            with torch.no_grad():
                model(ids)
            torch.cuda.synchronize()
            best = min(best, time.perf_counter() - t0_)
        pl.append((L, best * 1e3))
    cp, c0 = np.polyfit([x[0] for x in pl], [x[1] for x in pl], 1)
    print("ön doldurma (tek istem, bir ileri geçiş): " + ", ".join(f"{L} token {t:.1f} ms" for L, t in pl) + f"; ~ {c0:.1f} ms + {cp * 1e3:.2f} us/token")
    # takas ve yeniden hesaplama maliyeti, Qwen boyutunda KV (512 token, B=16)
    Bk, n_tok = 16, 512
    nb = n_tok // Bk
    havuz = [torch.zeros(256, dim["Hkv"], Bk, dim["dh"], dtype=torch.bfloat16, device=AYGIT) for _ in range(2 * dim["L"])]
    tablo = torch.randperm(256)[:nb].tolist()
    cpu = [torch.empty(nb, dim["Hkv"], Bk, dim["dh"], dtype=torch.bfloat16).pin_memory() for _ in range(2 * dim["L"])]

    def blok_blok():
        for h, c in zip(havuz, cpu):
            for i, b in enumerate(tablo):
                c[i].copy_(h[b], non_blocking=True)
        torch.cuda.synchronize()

    def katman_katman():
        for h, c in zip(havuz, cpu):
            c.copy_(h[tablo], non_blocking=True)
        torch.cuda.synchronize()

    def zam(f):
        f()
        best = 1e9
        for _ in range(3):
            t0_ = time.perf_counter()
            f()
            best = min(best, time.perf_counter() - t0_)
        return best * 1e3

    t_bb, t_kk = zam(blok_blok), zam(katman_katman)
    mib = n_tok * kv_bayt / 2**20
    ids = tum[:n_tok][None].to(AYGIT)
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(3):
        t0_ = time.perf_counter()
        with torch.no_grad():
            model(ids)
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0_)
    print(f"512 token'lık KV ({mib:.1f} MiB, {nb} blok, {2 * dim['L']} tensör) GPU->CPU: blok blok {nb * 2 * dim['L']} kopya {t_bb:.1f} ms; "
          f"katman başına tek toplu kopya {2 * dim['L']} kopya {t_kk:.2f} ms")
    print(f"aynı 512 token'ı yeniden hesaplamak (ön doldurma): {best * 1e3:.1f} ms")
    print(f"tepe GPU belleği (bu bölüm): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    del model, havuz
    torch.cuda.empty_cache()
    return satir, (t0, a), (c0, cp), (t_bb, t_kk, best * 1e3)


def bolum_zamanlama(t0, a, c0, cp):
    baslik("15. Benzetim: statik batch, sürekli batch, parçalı ön doldurma (maliyet modeli HF ölçümünden)")
    # adım süresi (ms): kod çözme t0 + a*n_dec; ön doldurma token başına cp ms
    cp_ms = max(cp, 1e-4)
    print(f"maliyet modeli: adım = {t0:.2f} + {a:.3f}*n_kod_çözme + {cp_ms:.4f}*n_ön_doldurma_token  (ms)")
    rng = np.random.default_rng(1)
    n = 120
    var = np.cumsum(rng.exponential(400.0, n))
    uzun = rng.random(n) < 0.12
    p = np.where(uzun, rng.integers(3000, 6000, n), np.clip(np.round(rng.lognormal(math.log(120), 0.6, n)), 16, 800)).astype(int)
    o = np.clip(np.round(rng.lognormal(math.log(80), 0.9, n)), 8, 400).astype(int)
    print(f"{n} istek, varış ~ Poisson (ortalama aralık 400 ms); istem ortanca {int(np.median(p))} ({int(uzun.sum())} uzun istem 3000-6000); çıktı ortanca {int(np.median(o))}, ortalama {o.mean():.0f}, en çok {o.max()}")

    def olc(ttft, itl, bit, ud, israf=0.0):
        itl = np.array(itl)
        return dict(israf=israf, ttft_ort=np.mean(ttft), ttft_p95=np.percentile(ttft, 95), itl_p50=np.percentile(itl, 50), itl_p99=np.percentile(itl, 99),
                    itl_maks=itl.max(), verim=ud / (bit / 1000))

    def statik(S):
        t, sira, ttft, itl = 0.0, 0, [], []
        faydali = int(o.sum())
        slot, bos = 0, 0
        while sira < n:
            if var[sira] > t:
                t = var[sira]
            grup = [i for i in range(sira, min(sira + S, n)) if var[i] <= t]
            sira += len(grup)
            pm = max(p[i] for i in grup)
            t += t0 + cp_ms * len(grup) * pm                           # dolgulu ön doldurma: B * en uzun istem
            for i in grup:
                ttft.append(t - var[i])
            slot += len(grup) * int(max(o[i] for i in grup))
            bos += len(grup) * int(max(o[i] for i in grup)) - sum(int(o[i]) for i in grup)
            for _ in range(max(o[i] for i in grup) - 1):
                dt = t0 + a * len(grup)
                t += dt
                itl += [dt] * len(grup)
        return olc(ttft, itl, t, faydali, bos / slot)

    def surekli(butce, maks=64):
        t, bek, cal, ttft, itl = 0.0, deque(), [], [], []
        sonraki, kalan_p = 0, {}
        yapilan = {}
        while sonraki < n or bek or cal:
            if not bek and not cal and sonraki < n and var[sonraki] > t:
                t = var[sonraki]
            while sonraki < n and var[sonraki] <= t:
                bek.append(sonraki)
                kalan_p[sonraki] = p[sonraki]
                sonraki += 1
            ndec = len(cal)
            pref = 0
            bit_pref = []
            hak = (10 ** 9 if butce is None else max(butce - ndec, 0))
            while bek and len(cal) + len(bit_pref) < maks and hak > 0:
                i = bek[0]
                al = min(kalan_p[i], hak) if butce is not None else kalan_p[i]
                kalan_p[i] -= al
                pref += al
                hak -= al
                if kalan_p[i] == 0:
                    bek.popleft()
                    bit_pref.append(i)
                else:
                    break
            dt = t0 + a * ndec + cp_ms * pref
            t += dt
            itl += [dt] * ndec
            for i in cal:
                yapilan[i] += 1
            for i in bit_pref:
                ttft.append(t - var[i])
                yapilan[i] = 1
            cal = [i for i in cal + bit_pref if yapilan[i] < o[i]]
        return olc(ttft, itl, t, int(o.sum()))

    sonuc = {"statik S=8": statik(8), "statik S=32": statik(32), "sürekli (ön doldurma bütün)": surekli(None), "sürekli + parçalı (bütçe 512)": surekli(512),
             "sürekli + parçalı (bütçe 128)": surekli(128)}
    print(f"{'şema':32s} {'TTFT ort':>9s} {'TTFT p95':>9s} {'ITL p50':>8s} {'ITL p99':>8s} {'ITL maks':>9s} {'verim tok/s':>12s} {'dolgu israfı':>13s}")
    for ad, r in sonuc.items():
        print(f"{ad:32s} {r['ttft_ort']:9.0f} {r['ttft_p95']:9.0f} {r['itl_p50']:8.1f} {r['itl_p99']:8.1f} {r['itl_maks']:9.1f} {r['verim']:12.0f} {r['israf']:13.1%}")
    print("(süreler ms; ITL = iki ardışık token arası süre = adım süresi)")
    return sonuc


def bolum_onleme_maliyeti(sonuc, onl, yen, t0, a, cp):
    baslik("15b. Benzetimdeki önlemenin süre maliyeti (ölçülen ön doldurma maliyetiyle)")
    it = sonuc["Sayfalı (B=16)"][0]
    ek = yen * cp
    kod = it * (t0 + a * sonuc["Sayfalı (B=16)"][1])
    print(f"yeniden hesaplanan {yen} token * {cp * 1e3:.2f} us/token = {ek / 1e3:.2f} s; kod çözme süresi {it} yineleme * ({t0:.2f} + {a:.3f}*{sonuc['Sayfalı (B=16)'][1]:.1f}) ms = {kod / 1e3:.1f} s; "
          f"önleme eki {ek / kod:.1%}")


def ciz(israf, blok, hf, zam_s):
    baslik("16. Şekiller")
    # Şekil 1: bellek payları ve blok boyutu
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ad = list(israf)
    kul = [israf[k][2]["kul"] for k in ad]
    gel = [israf[k][2]["gelecek"] for k in ad]
    ic = [israf[k][2]["bos_ic"] for k in ad]
    dis = [israf[k][2]["dis"] for k in ad]
    sb = [israf[k][2]["serbest"] for k in ad]
    alt = np.zeros(len(ad))
    for v, e, r in ((kul, "kullanılan (token durumu)", "#2a7"), (gel, "rezerv (ileride kullanılacak)", "#e90"), (ic, "iç parçalanma (hiç kullanılmaz)", "#d33"),
                    (dis, "dış parçalanma (boş ama bitişik değil)", "#838"), (sb, "boş artık (bir isteğe yetmeyen)", "#bbb")):
        ax[0].bar(range(len(ad)), v, bottom=alt, label=e, color=r)
        alt += np.array(v)
    ax[0].set_xticks(range(len(ad)))
    ax[0].set_xticklabels([a.split(" (")[0] for a in ad], rotation=15)
    ax[0].set_ylabel("KV havuzu payı (doymuş dönem ortalaması)")
    ax[0].set_title("KV havuzu kime gidiyor")
    ax[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.18), ncol=2)
    ax[1].semilogx([b for b, _ in blok], [100 * i for _, i in blok], "o-", base=2)
    ax[1].set_xlabel("blok boyutu B (token)")
    ax[1].set_ylabel("iç parçalanma (% slot)")
    ax[1].set_title("Blok boyutu ve israf (aynı 300 istek)")
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0016_bellek_israfi.png", dpi=130)
    plt.close(fig)
    # Şekil 2: HF eşzamanlı istek ve zamanlama
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    B = [s[0] for s in hf]
    ax[0].plot(B, [s[3] for s in hf], "o-")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("eşzamanlı istek (batch)")
    ax[0].set_ylabel("verim (token/s)")
    ax[0].set_title("HF generate: verim")
    ax[0].grid(alpha=.3)
    ax[1].plot(B, [s[1] for s in hf], "o-", label="TTFT")
    ax[1].plot(B, [s[2] for s in hf], "s-", label="kod çözme adımı")
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlabel("eşzamanlı istek")
    ax[1].set_ylabel("ms")
    ax[1].legend()
    ax[1].set_title("HF generate: gecikme")
    ax[1].grid(alpha=.3)
    ks = list(zam_s)
    ax[2].bar(range(len(ks)), [zam_s[k]["itl_maks"] for k in ks], color="#58c", label="ITL en büyük")
    ax[2].bar(range(len(ks)), [zam_s[k]["itl_p99"] for k in ks], color="#27a", label="ITL p99")
    ax[2].set_xticks(range(len(ks)))
    ax[2].set_xticklabels(["statik 8", "statik 32", "sürekli", "parçalı 512", "parçalı 128"], rotation=15)
    ax[2].set_ylabel("ms")
    ax[2].legend()
    ax[2].set_title("Benzetim: token arası süre")
    fig.tight_layout()
    fig.savefig(CIKTI / "0016_esli_istek.png", dpi=130)
    plt.close(fig)
    print("kaydedildi: 0016_bellek_israfi.png, 0016_esli_istek.png")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    CIKTI.mkdir(exist_ok=True)
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    gpt, m, kv_tok = bolum_kurulum()
    dogr = np.memmap(CIKTI / "0008_dogrulama.bin", dtype=np.uint16, mode="r")
    kv_bayt, dim = bolum_kv_bayt()
    bolum_elle_blok()
    bolum_elle_israf()
    bolum_elle_batch()
    bolum_vllm_bellek()
    bolum_elle_dikkat()
    bolum_paged_sayisal()
    bolum_surekli_batch(m, dogr)
    bolum_parcali_onDoldurma(m, dogr)
    bolum_onek_onbellegi(m, dogr)
    bolum_paralel_ornekleme(m, dogr)
    bolum_onleme(m, dogr)
    israf, (onl_, yen_) = bolum_israf()
    blok = bolum_blok_boyutu()
    bolum_paylasim()
    hf, (t0_, a_), (c0_, cp_), _ = bolum_hf_olcum(kv_bayt, dim)
    zam_s = bolum_zamanlama(t0_, a_, c0_, cp_)
    bolum_onleme_maliyeti(israf, onl_, yen_, t0_, a_, cp_)
    ciz(israf, blok, hf, zam_s)
    print(f"\ntoplam süre {time.perf_counter() - t0:.0f} s; tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
