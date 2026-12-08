"""Ders 0008 — Sıfırdan GPT: model ve eğitim.

Çalıştırma (depo kökünden, GPU kapısıyla):
    python araclar\\gpu_calistir.py asama-7\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-7\\kod\\0008_gpt.py > asama-7\\kod\\cikti\\0008_cikti.txt
Tek GPU, tohum sabit. Eğitim 5 dakikadan kısa. Çıktı: kod/cikti/0008_cikti.txt, 0008_*.png, 0008_gpt.pt.
Başka derslerde içe aktarma:  from importlib import import_module; g = import_module("0008_gpt"); model = g.yukle()
"""
import math
import platform
import sys
import time
import types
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
CIKTI = KOD / "cikti"
VERI = KOD.parent / "veri" / "tinyshakespeare.txt"
sys.path.insert(0, str(KOD))


def ders0007_tanimlari():
    """Ders 0007 dosyasının tanım kısmını (RMSNorm, Block, MiniGPT, sayaçlar) içe aktarır.

    0007 bir betiktir: tanımlardan sonra kendi doğrulamalarını çalıştırır. Burada yalnız
    'print(f"Python' satırından önceki kısım çalıştırılır; 0007'nin float64 ayarı geri alınır."""
    yol = KOD / "0007_transformer_blogu.py"
    kaynak = yol.read_text(encoding="utf-8").split('print(f"Python {platform')[0]
    mod = types.ModuleType("ders0007")
    mod.__file__ = str(yol)
    exec(compile(kaynak, str(yol), "exec"), mod.__dict__)
    torch.set_default_dtype(torch.float32)
    return mod


d7 = ders0007_tanimlari()
MiniGPT, baslik, esik, esit = d7.MiniGPT, d7.baslik, d7.esik, d7.esit
numel, model_formulu, flop_sayaci, swiglu_gizli = d7.numel, d7.model_formulu, d7.flop_sayaci, d7.swiglu_gizli
bpe = import_module("0002_bpe")                       # Ders 0002: BaytBPE
BPE_JSON = CIKTI / "0002_bpe_1024.json"               # Ders 0002'nin kaydettiği 1024'lük sözlük
AYGIT = "cuda" if torch.cuda.is_available() else "cpu"


# ================================================================ model
class GPT(MiniGPT):
    """Ders 0007'nin MiniGPT'si + GPT-2 ilklendirmesi + kayıp + üretim döngüsü.

    Yapı: gömme -> M x Block (pre-norm, RoPE'li dikkat, SwiGLU) -> son RMSNorm -> LM başı.
    LM başı gömme tablosuyla bağlıdır (bagla=True)."""

    def __init__(self, V, d, h, M, bagla=True, ilk="gpt2", dropout=0.0):
        super().__init__(V, d, h, M, None, bagla)
        self.cfg = dict(V=V, d=d, h=h, M=M, bagla=bagla)
        if ilk == "gpt2":
            self.gpt2_ilk()
        self.dropout_p = dropout
        if dropout > 0:                                       # blokları değiştirmeden: çıkışlara kanca
            ac = lambda mod, girdi, cikti: F.dropout(cikti, dropout, mod.training)   # noqa: E731
            for kanca_yeri in [self.emb] + [a for b in self.bloklar for a in (b.attn, b.ffn)]:
                kanca_yeri.register_forward_hook(ac)          # gömme, dikkat ve FFN çıkışı

    def gpt2_ilk(self, std=0.02, olcek=True):
        """Bütün matris ve gömme ağırlıkları N(0, std^2); artık akışa yazan iki matris
        (dikkat W_o ve FFN W2) std/sqrt(2M) ile. Blok başına 2 artık dal, toplam 2M dal."""
        M = len(self.bloklar)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, std)
        if olcek:
            for b in self.bloklar:
                for w in (b.attn.W_o.weight, b.ffn.W2.weight):
                    nn.init.normal_(w, 0.0, std / math.sqrt(2 * M))

    def forward(self, idx, hedef=None, akis_kaydi=None):
        logit = super().forward(idx, akis_kaydi)                       # (B, T, V)
        if hedef is None:
            return logit
        kayip = F.cross_entropy(logit.float().view(-1, logit.size(-1)), hedef.reshape(-1))
        return logit, kayip

    @torch.no_grad()
    def uret(self, idx, n, sicaklik=1.0, top_k=None, gen=None):
        """KV önbelleksiz üretim: her adımda bütün önek yeniden hesaplanır, yalnız son konum kullanılır."""
        for _ in range(n):
            logit = self(idx)[:, -1, :].float() / sicaklik             # (B, V)
            if top_k is not None:
                esik_deger = logit.topk(top_k, dim=-1).values[:, -1:]
                logit = logit.masked_fill(logit < esik_deger, float("-inf"))
            sonraki = torch.multinomial(logit.softmax(-1), 1, generator=gen)
            idx = torch.cat([idx, sonraki], dim=1)
        return idx


CFG = dict(V=1024, d=384, h=6, M=6)                  # 11 milyon parametre
T_BAGLAM = 256


def yukle(yol=CIKTI / "0008_gpt.pt", aygit="cpu"):
    """Kayıtlı GPT'yi kurar (sonraki dersler için)."""
    kayit = torch.load(yol, map_location=aygit, weights_only=True)
    model = GPT(**kayit["cfg"], ilk=None).to(aygit)      # dropout yalnız eğitimde; çıkarımda etkisiz
    model.load_state_dict(kayit["durum"])
    return model


def tokenizer_yukle():
    return bpe.BaytBPE.yukle(BPE_JSON)


# ================================================================ veri
def veri_hazirla(tok):
    """Metni bir kez token'lara çevirir, uint16 dosyalara yazar (%90 eğitim, %10 doğrulama; Ders 0002 ile aynı bölme)."""
    metin = VERI.read_text(encoding="utf-8")
    n = int(0.9 * len(metin))
    for ad, parca in (("egitim", metin[:n]), ("dogrulama", metin[n:])):
        np.array(tok.encode(parca), dtype=np.uint16).tofile(CIKTI / f"0008_{ad}.bin")
    egitim = np.memmap(CIKTI / "0008_egitim.bin", dtype=np.uint16, mode="r")
    dogr = np.memmap(CIKTI / "0008_dogrulama.bin", dtype=np.uint16, mode="r")
    return metin, n, egitim, dogr


def batch_al(veri, B, T, gen):
    """B rastgele pencere: x = veri[j:j+T], y = veri[j+1:j+T+1] (bir kaydırılmış hedef)."""
    j = torch.randint(0, len(veri) - T, (B,), generator=gen).tolist()
    x = torch.stack([torch.from_numpy(veri[i:i + T].astype(np.int64)) for i in j])
    y = torch.stack([torch.from_numpy(veri[i + 1:i + T + 1].astype(np.int64)) for i in j])
    return x.to(AYGIT), y.to(AYGIT)


@torch.no_grad()
def dogrulama_kaybi(model, veri, T, B=64):
    """Doğrulama kümesinin tamamı: örtüşmesiz T uzunluklu pencereler; token ağırlıklı ortalama kayıp."""
    model.eval()
    n = (len(veri) - 1) // T
    toplam, sayi = 0.0, 0
    for b0 in range(0, n, B):
        j = range(b0 * T, min(b0 + B, n) * T, T)
        x = torch.stack([torch.from_numpy(veri[i:i + T].astype(np.int64)) for i in j]).to(AYGIT)
        y = torch.stack([torch.from_numpy(veri[i + 1:i + T + 1].astype(np.int64)) for i in j]).to(AYGIT)
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            _, kayip = model(x, y)
        toplam += kayip.item() * y.numel()
        sayi += y.numel()
    model.train()
    return toplam / sayi


# ================================================================ eğitim parçaları
def optimizer_kur(model, lr, wd, betas=(0.9, 0.95)):
    """AdamW, iki grup: matrisler ve gömme (>= 2 boyut) ağırlık sönümlü; norm kazançları sönümsüz."""
    sonumlu = [p for p in model.parameters() if p.dim() >= 2]
    sonumsuz = [p for p in model.parameters() if p.dim() < 2]
    gruplar = [{"params": sonumlu, "weight_decay": wd}, {"params": sonumsuz, "weight_decay": 0.0}]
    return torch.optim.AdamW(gruplar, lr=lr, betas=betas, fused=(AYGIT == "cuda")), (len(sonumlu), len(sonumsuz))


def lr_cizelge(adim, lr_max, lr_min, warm, toplam):
    """Doğrusal warmup (adim+1)/warm, sonra kosinüs sönümü lr_max -> lr_min."""
    if adim < warm:
        return lr_max * (adim + 1) / warm
    if adim >= toplam:
        return lr_min
    o = (adim - warm) / (toplam - warm)
    return lr_min + 0.5 * (1 + math.cos(math.pi * o)) * (lr_max - lr_min)


def ornek_yaz(model, tok, istem, n, tohum):
    gen = torch.Generator(device=AYGIT).manual_seed(tohum)
    idx = torch.tensor([tok.encode(istem)], device=AYGIT)
    with torch.autocast(AYGIT, dtype=torch.bfloat16):
        cikti = model.uret(idx, n, sicaklik=0.8, top_k=40, gen=gen)
    model.train()
    return tok.decode(cikti[0].tolist()).replace("\n", " | ")


def egit(model, tok, egitim, dogr, ayar, gen, sessiz=False):
    opt, _ = optimizer_kur(model, ayar["lr"], ayar["wd"])
    kayit, en_iyi, en_iyi_durum = [], (1e9, -1), None
    gecen, ara_kayip, ara_n, jeton = 0.0, 0.0, 0, 0
    for adim in range(ayar["adim"] + 1):
        if adim % ayar["degerlendir"] == 0 or adim == ayar["adim"]:
            val = dogrulama_kaybi(model, dogr, T_BAGLAM)
            tr = ara_kayip / max(ara_n, 1) if ara_n else float("nan")
            kayit.append((adim, tr, val))
            if val < en_iyi[0]:
                en_iyi = (val, adim)
                en_iyi_durum = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            hiz = jeton / gecen if gecen else 0.0
            if not sessiz:
                print(f"adım {adim:5d} | lr {lr_cizelge(adim, ayar['lr'], ayar['lr_min'], ayar['warm'], ayar['adim']):.2e} "
                      f"| eğitim {tr:.4f} | doğrulama {val:.4f} (ppl {math.exp(val):7.2f}) | {hiz / 1e3:6.1f} bin token/s")
            ara_kayip, ara_n = 0.0, 0
            if adim in ayar["ornek_adimlari"] and not sessiz:
                print(f"   örnek: {ornek_yaz(model, tok, 'ROMEO:', 40, 1)}")
        if adim == ayar["adim"]:
            break
        t0 = time.perf_counter()
        lr = lr_cizelge(adim, ayar["lr"], ayar["lr_min"], ayar["warm"], ayar["adim"])
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        toplam_kayip = 0.0
        for _ in range(ayar["birikim"]):
            x, y = batch_al(egitim, ayar["B"], T_BAGLAM, gen)
            with torch.autocast(AYGIT, dtype=torch.bfloat16):
                _, kayip = model(x, y)
            (kayip / ayar["birikim"]).backward()               # ortalamanın ortalaması: 1/k ile böl
            toplam_kayip += kayip.item() / ayar["birikim"]
        torch.nn.utils.clip_grad_norm_(model.parameters(), ayar["klip"])
        opt.step()
        if AYGIT == "cuda":
            torch.cuda.synchronize()
        gecen += time.perf_counter() - t0
        jeton += ayar["B"] * ayar["birikim"] * T_BAGLAM
        ara_kayip += toplam_kayip
        ara_n += 1
    return kayit, en_iyi, en_iyi_durum, gecen, jeton


# ================================================================ bölümler
def bolum_veri(tok):
    baslik("1. Veri: BPE ile bir kez token'la, uint16 sakla")
    metin, n, egitim, dogr = veri_hazirla(tok)
    ids_egitim = np.asarray(egitim)
    print(f"TinyShakespeare: {len(metin)} karakter; BPE sözlüğü {tok.boyut()} (Ders 0002)")
    print(f"eğitim {len(egitim)} token, doğrulama {len(dogr)} token (Ders 0002 doğrulama: 49420); dtype {egitim.dtype}")
    print(f"disk: eğitim {Path(egitim.filename).stat().st_size} bayt, doğrulama {Path(dogr.filename).stat().st_size} bayt (token başına 2 bayt)")
    print(f"token başına bayt: eğitim {len(metin[:n].encode()) / len(egitim):.3f}, doğrulama {len(metin[n:].encode()) / len(dogr):.3f}")
    esit("en büyük id < sözlük (uint16 yeter)", int(ids_egitim.max()) < tok.boyut() <= 65536, True)
    ilk = tok.decode(ids_egitim[:200].tolist())
    esit("ilk 200 token geri çözülünce metnin öneki", metin.startswith(ilk), True)
    return metin, n, egitim, dogr


def bolum_kaydirma(tok, dogr):
    baslik("2. Hedef kaydırma ve pencere örnekleme")
    ids = [int(t) for t in dogr[:9]]
    x, y = ids[:8], ids[1:9]
    print("x (girdi)  :", x)
    print("y (hedef)  :", y)
    print("x parçaları:", [tok.decode([t]) for t in x])
    print("y parçaları:", [tok.decode([t]) for t in y])
    esit("y[:-1] == x[1:]", y[:-1] == x[1:], True)
    gen = torch.Generator().manual_seed(0)
    xb, yb = batch_al(dogr, 4, 16, gen)
    esit("batch: y[:, :-1] == x[:, 1:]", bool((yb[:, :-1] == xb[:, 1:]).all()), True)
    # her pencere gerçekten veri içinden mi: dizi içinde ara
    yer = [bytes(np.asarray(dogr)).find(xb[i].cpu().numpy().astype(np.uint16).tobytes()) for i in range(4)]
    esit("pencereler veri içinde bulundu", all(p >= 0 and p % 2 == 0 for p in yer), True)
    # son geçerli başlangıç: j = len - T - 1 (y'nin son elemanı veri[len-1])
    j = len(dogr) - 16 - 1
    esit("son pencere sınır içinde", len(dogr[j + 1:j + 17]) == 16, True)


def bolum_elle_ornek():
    baslik("3. Elle örnek: T=3, V=4 logit'ten çapraz entropi")
    logit = torch.tensor([[2.0, 1.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0], [1.0, 3.0, 0.5, 0.5]], requires_grad=True)
    hedef = torch.tensor([0, 2, 1])
    torch.set_printoptions(precision=6, sci_mode=False)
    kayiplar = []
    for t in range(3):
        e = logit[t].detach().exp()
        lse = e.sum().log()
        k = lse - logit[t, hedef[t]].detach()
        kayiplar.append(k)
        print(f"konum {t}: exp = {[round(v, 6) for v in e.tolist()]}  toplam {e.sum():.6f}  ln(toplam) {lse:.6f}  "
              f"hedef {hedef[t].item()} logit {logit[t, hedef[t]].item():.1f}  kayıp {k:.6f}")
    ortalama = torch.stack(kayiplar).mean()
    f = F.cross_entropy(logit, hedef)
    print(f"ortalama kayıp = {ortalama:.6f}; perplexity = exp = {ortalama.exp():.6f}")
    esik("F.cross_entropy ile fark", abs(ortalama.item() - f.item()), 1e-6)
    f.backward()
    p0 = logit[0].detach().softmax(-1)
    el = (p0 - torch.tensor([1.0, 0, 0, 0])) / 3
    print(f"konum 0 softmax = {[round(v, 6) for v in p0.tolist()]}")
    print(f"konum 0 gradyan (softmax - onehot)/3 elle: {[round(v, 6) for v in el.tolist()]}")
    print(f"konum 0 gradyan autograd              : {[round(v, 6) for v in logit.grad[0].tolist()]}")
    esik("gradyan farkı", (el - logit.grad[0]).abs().max().item(), 1e-6)
    print(f"tekdüze logit (hepsi 0): kayıp = {F.cross_entropy(torch.zeros(5, 4), torch.zeros(5, dtype=torch.long)):.6f}; ln 4 = {math.log(4):.6f}")


def bolum_ilk_kayip(egitim):
    baslik("4. Başlangıç kaybı denetimi: beklenen ln V")
    V = CFG["V"]
    print(f"ln V = ln {V} = {math.log(V):.4f}; tekdüze tahminin perplexity'si = {V}")
    gen = torch.Generator().manual_seed(0)
    gruplar = [(egitim_x, egitim_y) for egitim_x, egitim_y in (batch_al(egitim, 32, T_BAGLAM, gen) for _ in range(8))]
    for ad, bagla, ilk in (("PyTorch varsayılanı, bağlı ", True, None), ("PyTorch varsayılanı, bağsız", False, None),
                           ("GPT-2 ilk. (std 0,02), bağlı ", True, "gpt2"), ("GPT-2 ilk. (std 0,02), bağsız", False, "gpt2")):
        torch.manual_seed(0)
        m = GPT(**CFG, bagla=bagla, ilk=ilk).to(AYGIT)
        with torch.no_grad():
            kayip = np.mean([m(x, y)[1].item() for x, y in gruplar])
            lg = m(gruplar[0][0])
        print(f"{ad}: ilk kayıp {kayip:7.4f} (ln V'den {kayip - math.log(V):+.4f}); logit std {lg.std().item():.4f}")
    # bağlı modelde sızıntı: x ~ E[token] olduğundan token'ın kendi logit'i büyür
    torch.manual_seed(0)
    m = GPT(**CFG).to(AYGIT)
    x, _ = gruplar[0]
    with torch.no_grad():
        lg = m(x)
    kendi = lg.gather(-1, x.unsqueeze(-1)).squeeze(-1).mean().item()
    print(f"bağlı GPT-2 ilk.: token'ın kendi logit'i ortalama {kendi:.3f}; öbür logit'lerin ortalaması {lg.mean().item():.3f}")


def bolum_akis_olcegi():
    baslik("5. İlklendirme: artık akışın büyümesi, 1/sqrt(2M) ölçeği olmadan ve ile")
    print("M blok için son bloktan sonraki akışın RMS^2 değeri (gömme RMS^2 ayrı); girdi rastgele token, B=4, T=128")
    sonuc = {}
    for M in (2, 6, 12, 24, 48):
        satir = []
        for olcek in (False, True):
            torch.manual_seed(0)
            m = GPT(CFG["V"], CFG["d"], CFG["h"], M, ilk=None).to(AYGIT)
            m.gpt2_ilk(olcek=olcek)
            idx = torch.randint(0, CFG["V"], (4, 128), device=AYGIT)
            kayit = []
            with torch.no_grad():
                m(idx, akis_kaydi=kayit)
            v = [k.pow(2).mean().item() for k in kayit]
            satir.append(v)
            sonuc[(M, olcek)] = v
            del m
        print(f"M={M:2d}: gömme {satir[0][0]:.5f} | ölçeksiz {satir[0][-1]:.5f} (gömmenin {satir[0][-1] / satir[0][0]:6.1f} katı) "
              f"| ölçekli {satir[1][-1]:.5f} (gömmenin {satir[1][-1] / satir[1][0]:6.1f} katı)")
    v = sonuc[(24, False)]
    vs = sonuc[(24, True)]
    print("M=24, blok sonrası RMS^2: " + ", ".join(f"{i}:{v[i]:.4f}" for i in (0, 1, 6, 12, 18, 24)) + "  (ölçeksiz)")
    print("M=24, blok sonrası RMS^2: " + ", ".join(f"{i}:{vs[i]:.4f}" for i in (0, 1, 6, 12, 18, 24)) + "  (ölçekli)")
    print(f"hesap: std 0,02/sqrt(2M) M=6 için {0.02 / math.sqrt(12):.6f}; M=24 için {0.02 / math.sqrt(48):.6f}")
    torch.cuda.empty_cache()


def bolum_parametre():
    baslik("6. Parametre sayısı: formül = sayım")
    V, d, h, M = CFG["V"], CFG["d"], CFG["h"], CFG["M"]
    h_ff = swiglu_gizli(d)
    m = GPT(**CFG)
    N_mat = M * (4 * d * d + 3 * d * h_ff)
    print(f"V={V}, d={d}, h={h} (d_h={d // h}), M={M}, h_ff={h_ff}, T={T_BAGLAM}")
    esit("toplam parametre = V d + M (4d^2 + 3 d h_ff + 2d) + d", numel(m), model_formulu(V, d, M, h_ff))
    print(f"matris parametresi N = {N_mat:,}; gömme V d = {V * d:,}; norm kazançları (2M+1) d = {(2 * M + 1) * d:,}")
    print(f"LM başı ayrı olsaydı: {numel(GPT(**CFG, bagla=False)):,}")
    esit("bağlı başın ağırlığı aynı nesne", m.bas.weight is m.emb.weight, True)
    esit("RoPE tabloları state_dict'te yok (kalıcı olmayan buffer)", any("cos" in k for k in m.state_dict()), False)
    _, opt_sayi = optimizer_kur(m.to(AYGIT), 1e-3, 0.1)
    n_decay = sum(p.numel() for p in m.parameters() if p.dim() >= 2)
    n_nodecay = sum(p.numel() for p in m.parameters() if p.dim() < 2)
    print(f"AdamW grupları: sönümlü {opt_sayi[0]} tensör ({n_decay:,} parametre); sönümsüz {opt_sayi[1]} tensör ({n_nodecay:,} parametre)")
    esit("iki grubun toplamı", n_decay + n_nodecay, numel(m))


def bolum_birikim():
    baslik("7. Gradyan biriktirme: 4 x 2 örnek = 8 örneklik batch (float64)")
    torch.manual_seed(0)
    m = GPT(1024, 64, 2, 2).double()
    x = torch.randint(0, 1024, (8, 32))
    y = torch.randint(0, 1024, (8, 32))
    m.zero_grad()
    m(x, y)[1].backward()
    g_tam = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    k = 4
    for i in range(k):
        (m(x[2 * i:2 * i + 2], y[2 * i:2 * i + 2])[1] / k).backward()
    fark = max((a - p.grad).abs().max().item() for a, p in zip(g_tam, m.parameters()))
    esik("1/k ile bölünmüş birikim ile tek batch gradyanı", fark, 1e-12)
    m.zero_grad()
    for i in range(k):
        m(x[2 * i:2 * i + 2], y[2 * i:2 * i + 2])[1].backward()
    oran = (m.emb.weight.grad.norm() / g_tam[0].norm()).item()
    print(f"1/k unutulursa gradyan normu tek batch'in {oran:.4f} katı (beklenen {k})")


def bolum_cizelge(ayar):
    baslik("8. Öğrenme oranı çizelgesi: warmup + kosinüs")
    lr, lo, w, T = ayar["lr"], ayar["lr_min"], ayar["warm"], ayar["adim"]
    print(f"lr_max {lr}, lr_min {lo}, warmup {w}, toplam {T} adım")
    for s in (0, w // 2 - 1, w - 1, w, w + (T - w) // 4, w + (T - w) // 2, w + 3 * (T - w) // 4, T - 1, T):
        print(f"adım {s:5d}: lr = {lr_cizelge(s, lr, lo, w, T):.6e}")
    orta = w + (T - w) // 2
    esik("orta noktada lr = (lr_max + lr_min)/2", abs(lr_cizelge(orta, lr, lo, w, T) - (lr + lo) / 2), 1e-12)
    esik("warmup sonunda lr = lr_max", abs(lr_cizelge(w - 1, lr, lo, w, T) - lr), 1e-12)


def bolum_ezber(egitim):
    baslik("9. Tek batch ezberletme testi")
    torch.manual_seed(0)
    m = GPT(**CFG).to(AYGIT)
    gen = torch.Generator().manual_seed(0)
    x, y = batch_al(egitim, 8, 64, gen)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0, betas=(0.9, 0.95))
    for s in range(301):
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            _, k = m(x, y)
        if s in (0, 25, 50, 100, 200, 300):
            print(f"adım {s:3d}: kayıp {k.item():.5f}")
        opt.zero_grad(set_to_none=True)
        k.backward()
        opt.step()
    esik("tek batch'te son kayıp", k.item(), 0.05)
    del m, opt


def dikkat_elle(q, k, v):
    """Açık dikkat: (T, T) skor matrisini bellekte kurar."""
    T = q.size(-2)
    s = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
    maske = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
    return s.masked_fill(~maske, float("-inf")).softmax(-1) @ v


def bolum_hiz():
    baslik("10. Hızlandırma: scaled_dot_product_attention ve torch.compile")
    B, h, T, dh = 8, 6, 1024, 64
    torch.manual_seed(0)
    q, k, v = (torch.randn(B, h, T, dh, device=AYGIT, requires_grad=True) for _ in range(3))
    fark = (dikkat_elle(q, k, v) - F.scaled_dot_product_attention(q, k, v, is_causal=True)).abs().max().item()
    esik("float32: açık dikkat ile SDPA farkı", fark, 1e-4)
    for ad, f in (("açık dikkat", dikkat_elle), ("SDPA       ", lambda a, b, c: F.scaled_dot_product_attention(a, b, c, is_causal=True))):
        qb, kb, vb = (t.detach().bfloat16().requires_grad_() for t in (q, k, v))
        for _ in range(3):
            f(qb, kb, vb).sum().backward()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        taban = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        for _ in range(20):
            f(qb, kb, vb).sum().backward()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 20 * 1e3
        print(f"{ad} (B={B}, h={h}, T={T}, bfloat16): ileri+geri {ms:6.2f} ms, tepe ek bellek {(torch.cuda.max_memory_allocated() - taban) / 2**20:7.1f} MiB")
    try:
        import triton  # noqa: F401
        triton_var = True
    except ImportError:
        triton_var = False
    print(f"triton kurulu mu: {triton_var}")
    m = GPT(**CFG).to(AYGIT)
    x = torch.randint(0, CFG["V"], (32, T_BAGLAM), device=AYGIT)
    try:
        mc = torch.compile(m)
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            mc(x)
        print("torch.compile: çalıştı")
    except Exception as e:  # noqa: BLE001
        satir = str(e).strip().split("\n")[0][:150]
        print(f"torch.compile (inductor) bu makinede çalışmadı: {type(e).__name__}: {satir}")
    torch._dynamo.reset()
    try:
        mc = torch.compile(m, backend="aot_eager")
        with torch.no_grad():
            fark = (mc(x) - m(x)).abs().max().item()
        print(f"torch.compile(backend='aot_eager'): çalıştı; eager ile logit farkı {fark:.2e}; çekirdek birleştirme yok, hız kazancı beklenmez")
    except Exception as e:  # noqa: BLE001
        print(f"aot_eager de çalışmadı: {type(e).__name__}")
    torch._dynamo.reset()


def bolum_sonuc(model, tok, metin, n, egitim, dogr, kayit, en_iyi, gecen, jeton, ayar):
    baslik("12. Sonuç: kayıp, perplexity, bit/bayt")
    V = CFG["V"]
    ids = np.asarray(egitim)
    sayim = np.bincount(ids, minlength=V) + 1
    p = sayim / sayim.sum()
    val = np.asarray(dogr)
    uni = -np.log(p[val]).mean()
    bayt_tok = len(metin[n:].encode()) / len(dogr)
    val_kayip = en_iyi[0]
    print(f"tekdüze:  kayıp {math.log(V):.4f}, perplexity {V}")
    print(f"unigram (eğitim sayımı, +1 yumuşatma): doğrulama kayıp {uni:.4f}, perplexity {math.exp(uni):.2f}")
    print(f"GPT en iyi doğrulama kaybı: {val_kayip:.4f} (adım {en_iyi[1]}), perplexity {math.exp(val_kayip):.2f}")
    print(f"bit/bayt: {val_kayip / math.log(2) / bayt_tok:.4f} (token başına {bayt_tok:.3f} bayt)")
    son = kayit[-1]
    print(f"son adım {son[0]}: eğitim kaybı {son[1]:.4f}, doğrulama kaybı {son[2]:.4f} -> aradaki fark {son[2] - son[1]:.4f}")
    N = sum(p_.numel() for p_ in model.parameters())
    flop_tok = 3 * sum(flop_sayaci(CFG["V"], CFG["d"], CFG["M"], swiglu_gizli(CFG["d"]), T_BAGLAM)[0].values())
    print(f"eğitim: {jeton:,} token, {gecen:.1f} s, {jeton / gecen / 1e3:.1f} bin token/s, tepe bellek {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print(f"token başına eğitim FLOP'u (3 x ileri, yoğun dikkat): {flop_tok:,.0f}; erişilen {flop_tok * jeton / gecen / 1e12:.1f} TFLOP/s")
    epoch = jeton / len(egitim)
    print(f"eğitim verisi {epoch:.1f} kez görüldü (epoch); parametre/token oranı {N / jeton:.3f}")
    esit("kayıt tutarlı: en iyi doğrulama <= unigram", val_kayip < uni, True)


def bolum_dropout(tok, egitim, dogr, ana_kayit):
    baslik("13. Dropout ablasyonu: aynı ayar, dropout 0,0 ile")
    torch.manual_seed(0)
    m = GPT(**CFG, dropout=0.0).to(AYGIT)
    kayit, en_iyi, _, _, _ = egit(m, tok, egitim, dogr, dict(AYAR), torch.Generator().manual_seed(0), sessiz=True)
    for ad, k in ((f"dropout {DROPOUT}", ana_kayit), ("dropout 0.0", kayit)):
        en = min(k, key=lambda r_: r_[2])
        print(f"{ad}: en iyi doğrulama {en[2]:.4f} (adım {en[0]}); son adım eğitim {k[-1][1]:.4f}, doğrulama {k[-1][2]:.4f}; fark {k[-1][2] - k[-1][1]:+.4f}")
    del m


def bolum_uretim(model, tok):
    baslik("14. Üretim: nedensellik, örnek, KV önbelleksiz maliyet")
    model.eval()
    torch.manual_seed(0)
    x = torch.randint(0, CFG["V"], (2, 64), device=AYGIT)
    with torch.no_grad():
        a = model(x)
        x2 = x.clone()
        x2[:, 40:] = torch.randint(0, CFG["V"], (2, 24), device=AYGIT)
        b = model(x2)
    esik("gelecek token değişince 0-39. konum logit farkı", (a[:, :40] - b[:, :40]).abs().max().item(), 1e-5)
    print(f"41. konumdan sonra fark (değişmeli): {(a[:, 40:] - b[:, 40:]).abs().max().item():.3f}")
    print("--- örnek (sıcaklık 0,8, top-k 40, 120 token) ---")
    print(ornek_yaz(model, tok, "ROMEO:", 120, 3))
    print("--- üretim maliyeti: 1 token'lık istemden n token, B=1, önek her adımda yeniden hesaplanır ---")
    V, d, M = CFG["V"], CFG["d"], CFG["M"]
    h_ff = swiglu_gizli(d)
    ns, sure, flop = [32, 64, 128, 256, 512], [], []
    ns64, sure64, flop64 = [64, 128, 256], [], []
    gen = torch.Generator(device=AYGIT).manual_seed(0)
    idx0 = torch.zeros((1, 1), dtype=torch.long, device=AYGIT)
    model.uret(idx0, 8, gen=gen)
    for n in ns:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.uret(idx0, n, top_k=40, gen=gen)
        torch.cuda.synchronize()
        sure.append(time.perf_counter() - t0)
        flop.append(sum(flop_sayaci(V, d, M, h_ff, t)[1] for t in range(1, n + 1)))
    for n, s, f in zip(ns, sure, flop):
        print(f"n={n:4d}: süre {s:6.3f} s ({s / n * 1e3:5.2f} ms/token); toplam FLOP {f / 1e9:10.2f} GFLOP; FLOP/n {f / n / 1e9:7.3f} GFLOP/token")
    idx64 = torch.zeros((64, 1), dtype=torch.long, device=AYGIT)
    for n in ns64:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.uret(idx64, n, top_k=40, gen=gen)
        torch.cuda.synchronize()
        sure64.append(time.perf_counter() - t0)
        flop64.append(sum(flop_sayaci(V, d, M, h_ff, t, B=64)[1] for t in range(1, n + 1)))
        print(f"B=64, n={n:4d}: süre {sure64[-1]:6.3f} s; toplam {flop64[-1] / 1e12:7.2f} TFLOP; erişilen {flop64[-1] / sure64[-1] / 1e12:5.1f} TFLOP/s")
    print("B=64, n 2 katına çıkınca süre oranı: " + ", ".join(f"{sure64[i + 1] / sure64[i]:.2f}" for i in range(2)))
    print(f"n 2 katına çıkınca FLOP oranı: " + ", ".join(f"{flop[i + 1] / flop[i]:.2f}" for i in range(len(ns) - 1)) + "  (n^2 için 4, n^3 için 8)")
    print(f"n 2 katına çıkınca süre oranı : " + ", ".join(f"{sure[i + 1] / sure[i]:.2f}" for i in range(len(ns) - 1)))
    # FLOP formülünü gerçek ileri geçişle doğrula
    for t in (64, 256):
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(torch.zeros((1, t), dtype=torch.long, device=AYGIT))
        esit(f"FlopCounterMode = formül, T={t}", fc.get_total_flops(), flop_sayaci(V, d, M, h_ff, t)[1])
    N = M * (4 * d * d + 3 * d * h_ff)
    kv = lambda n: sum(2 * N + 4 * M * t * d + 2 * d * V for t in range(1, n + 1))   # noqa: E731
    print(f"KV önbellekli teorik toplam (Ders 0013 konusu), n=512: {kv(512) / 1e9:.1f} GFLOP; önbelleksize oran {flop[-1] / kv(512):.1f}")
    return ns, sure, flop, ns64, sure64


def ciz(kayit, en_iyi, ayar, ns, sure, flop, ns64, sure64):
    adim = [k[0] for k in kayit]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(adim[1:], [k[1] for k in kayit[1:]], label="eğitim (aralık ortalaması)", color="#1f77b4")
    ax[0].plot(adim, [k[2] for k in kayit], label="doğrulama (tam küme)", color="#d62728")
    ax[0].axhline(math.log(CFG["V"]), color="gray", ls="--", lw=1, label=f"ln V = {math.log(CFG['V']):.2f}")
    ax[0].plot([en_iyi[1]], [en_iyi[0]], "o", color="black", label=f"en iyi doğrulama {en_iyi[0]:.3f} (adım {en_iyi[1]})")
    ax[0].set_xlabel("adım")
    ax[0].set_ylabel("kayıp (nat/token)")
    ax[0].set_ylim(1, 7.2)
    ax[0].legend(fontsize=8)
    ax[0].set_title("Eğitim ve doğrulama kaybı")
    lr = [lr_cizelge(s, ayar["lr"], ayar["lr_min"], ayar["warm"], ayar["adim"]) for s in range(ayar["adim"] + 1)]
    ax[1].plot(lr, color="#2ca02c")
    ax[1].set_xlabel("adım")
    ax[1].set_ylabel("öğrenme oranı")
    ax[1].set_title("Warmup + kosinüs")
    fig.tight_layout()
    fig.savefig(CIKTI / "0008_kayip.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].loglog(ns, [f / 1e9 for f in flop], "o-", label="toplam FLOP (formül)")
    ax[0].loglog(ns, [flop[0] / 1e9 * (n / ns[0]) ** 2 for n in ns], "k--", lw=1, label="n² eğimi")
    ax[0].loglog(ns, [flop[0] / 1e9 * (n / ns[0]) ** 3 for n in ns], "k:", lw=1, label="n³ eğimi")
    ax[0].set_xlabel("üretilen token n")
    ax[0].set_ylabel("GFLOP")
    ax[0].legend(fontsize=8)
    ax[0].set_title("KV önbelleksiz üretim: FLOP")
    ax[1].plot(ns, sure, "o-", color="#d62728", label="ölçülen süre")
    ax[1].plot(ns64, sure64, "s-", color="#1f77b4", label="ölçülen süre, B=64")
    ax[1].plot(ns, [sure[0] * n / ns[0] for n in ns], "k--", lw=1, label="doğrusal (B=1 başlangıcından)")
    ax[1].set_xlabel("üretilen token n")
    ax[1].set_ylabel("saniye")
    ax[1].legend(fontsize=8)
    ax[1].set_title("Ölçülen süre (GPU)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0008_uretim_maliyeti.png", dpi=130)
    plt.close(fig)


DROPOUT = 0.2
AYAR = dict(adim=450, B=32, birikim=2, lr=1e-3, lr_min=1e-4, wd=0.1, warm=30, klip=1.0, degerlendir=25,
            ornek_adimlari=(0, 100, 225, 450))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    CIKTI.mkdir(exist_ok=True)
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    print(f"Python {platform.python_version()}, torch {torch.__version__}, aygıt {torch.cuda.get_device_name(0)}")
    tok = tokenizer_yukle()
    metin, n, egitim, dogr = bolum_veri(tok)
    bolum_kaydirma(tok, dogr)
    bolum_elle_ornek()
    bolum_ilk_kayip(egitim)
    bolum_akis_olcegi()
    bolum_parametre()
    bolum_birikim()
    bolum_cizelge(AYAR)
    bolum_ezber(egitim)
    bolum_hiz()
    baslik("11. Eğitim")
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)
    model = GPT(**CFG, dropout=DROPOUT).to(AYGIT)
    print(f"model {numel(model):,} parametre; dropout {DROPOUT}; ayar: {AYAR['B']} x {AYAR['birikim']} birikim x T={T_BAGLAM} = "
          f"{AYAR['B'] * AYAR['birikim'] * T_BAGLAM:,} token/adım; {AYAR['adim']} adım; lr {AYAR['lr']}, wd {AYAR['wd']}, norm kırpma {AYAR['klip']}, bfloat16")
    gen = torch.Generator().manual_seed(0)
    kayit, en_iyi, en_iyi_durum, gecen, jeton = egit(model, tok, egitim, dogr, AYAR, gen)
    bolum_sonuc(model, tok, metin, n, egitim, dogr, kayit, en_iyi, gecen, jeton, AYAR)
    torch.save({"cfg": CFG, "dropout": DROPOUT, "durum": en_iyi_durum, "dogrulama_kaybi": en_iyi[0], "adim": en_iyi[1],
                "tokenizer": BPE_JSON.name, "baglam": T_BAGLAM}, CIKTI / "0008_gpt.pt")
    en_iyi_model = yukle(aygit=AYGIT)
    print(f"kaydedildi: 0008_gpt.pt ({(CIKTI / '0008_gpt.pt').stat().st_size / 2**20:.1f} MiB); yeniden yüklenen modelin doğrulama kaybı "
          f"{dogrulama_kaybi(en_iyi_model, dogr, T_BAGLAM):.4f}")
    bolum_dropout(tok, egitim, dogr, kayit)
    ns, sure, flop, ns64, sure64 = bolum_uretim(en_iyi_model, tok)
    ciz(kayit, en_iyi, AYAR, ns, sure, flop, ns64, sure64)
    print(f"\ntepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
