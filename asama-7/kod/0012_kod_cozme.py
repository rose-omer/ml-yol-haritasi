"""Ders 0012 — Kod çözme ve örnekleme stratejileri.

Çalıştırma (depo kökünden, GPU kapısıyla):
    python araclar\\gpu_calistir.py asama-7\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-7\\kod\\0012_kod_cozme.py > asama-7\\kod\\cikti\\0012_cikti.txt
Hedef model: Ders 0008 GPT'si (cikti/0008_gpt.pt). Taslak model: aynı mimari, küçük (burada eğitilir, 0012_taslak.pt).
Tek GPU, tohum sabit, 10 dakikadan kısa. Çıktı: kod/cikti/0012_cikti.txt, 0012_*.png.
"""
import json
import math
import platform
import sys
import time
from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
sys.path.insert(0, str(KOD))
g = import_module("0008_gpt")                      # Ders 0008 (içinde 0007 ve 0002 var)
torch.set_default_dtype(torch.float32)
CIKTI = g.CIKTI
AYGIT = g.AYGIT
baslik, esik, esit = g.baslik, g.esik, g.esit
EOS_YOK = -1


def yaz_dizi(a, n=4):
    return "[" + ", ".join(f"{float(x):.{n}f}" for x in a) + "]"


# ================================================================ dağılım işleme
def isle(logit, T=1.0, top_k=None, top_p=None, min_p=None):
    """logit (..., V) -> olasılık (..., V). Sıra: sıcaklık, softmax, top-k, top-p, min-p, yeniden normalleştir.
    top-p: azalan sırada, 'kendinden önceki birikimli kütle < p' olan her token kümede (en küçük küme, kütle >= p)."""
    p = torch.softmax(logit.double() / T, dim=-1)
    tut = torch.ones_like(p, dtype=torch.bool)
    sirali, idx = p.sort(dim=-1, descending=True)
    if top_k is not None:
        sira = torch.arange(p.size(-1), device=p.device).expand_as(p)
        tut &= torch.zeros_like(tut).scatter(-1, idx, sira < top_k)
    if top_p is not None:
        onceki = sirali.cumsum(-1) - sirali
        tut &= torch.zeros_like(tut).scatter(-1, idx, onceki < top_p)
    if min_p is not None:
        tut &= p >= min_p * sirali[..., :1]
    p = p * tut
    return p / p.sum(-1, keepdim=True)


def entropi(p):
    p = p[p > 0]
    return float(-(p * p.log()).sum())


def ceza_uygula(logit, gecmis, tekrar=1.0, frekans=0.0, varlik=0.0):
    """logit (B, V); gecmis (B, L) id. frekans: logit - c_f * sayı; varlık: logit - c_p * [sayı > 0];
    tekrar (HF/CTRL tanımı): görülen token için logit > 0 ise / theta, değilse * theta."""
    sayi = torch.zeros_like(logit).scatter_add_(1, gecmis, torch.ones_like(gecmis, dtype=logit.dtype))
    var = (sayi > 0)
    cikti = logit - frekans * sayi - varlik * var.to(logit.dtype)
    if tekrar != 1.0:
        cikti = torch.where(var, torch.where(cikti > 0, cikti / tekrar, cikti * tekrar), cikti)
    return cikti


# ================================================================ üretim döngüsü
@torch.no_grad()
def sonraki_logit(model, ids):
    return model(ids)[:, -1, :].float()


@torch.no_grad()
def uret(model, ids, n, mod="ornekle", T=1.0, top_k=None, top_p=None, min_p=None, ceza=None, gen=None):
    """ids (B, L) -> (B, L+n). KV önbelleksiz (Ders 0013'te eklenir). mod: 'greedy' ya da 'ornekle'."""
    for _ in range(n):
        logit = sonraki_logit(model, ids)
        if ceza:
            logit = ceza_uygula(logit, ids, **ceza)
        if mod == "greedy":
            sonraki = logit.argmax(-1, keepdim=True)
        else:
            sonraki = torch.multinomial(isle(logit, T, top_k, top_p, min_p).float(), 1, generator=gen)
        ids = torch.cat([ids, sonraki], dim=1)
    return ids


@torch.no_grad()
def uret_tek(model, tok, ids, en_cok, eos=EOS_YOK, durma=None):
    """Tek dizi, açgözlü. Durma koşulları: en çok yeni token, EOS id, durma dizesi (metinde aranır, kesilir)."""
    sebep = "en çok uzunluk"
    L0 = ids.size(1)
    for _ in range(en_cok):
        s = int(sonraki_logit(model, ids).argmax(-1))
        ids = torch.cat([ids, torch.tensor([[s]], device=ids.device)], dim=1)
        if s == eos:
            sebep = "EOS token"
            break
        if durma:
            metin = tok.decode(ids[0, L0:].tolist())
            if durma in metin:
                sebep = "durma dizesi"
                break
    yeni = ids[0, L0:].tolist()
    metin = tok.decode(yeni)
    if durma and durma in metin:
        metin = metin[:metin.index(durma)]
    return yeni, metin, sebep


@torch.no_grad()
def dizi_logp(model, ids, L0):
    """ids (B, L): ids[:, L0:] kısmının ids[:, :L0] verilmişken token başına log olasılıkları (B, L-L0)."""
    logp = torch.log_softmax(model(ids[:, :-1]).float(), -1)
    secilen = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return secilen[:, L0 - 1:]


@torch.no_grad()
def isin_ara(model, ids, n, b):
    """Işın araması, tek istem. ids (1, L). Model EOS bilmez: bütün adaylar aynı uzunlukta biter (n yeni token).
    Döner: (en iyi dizi, toplam log olasılık)."""
    diziler, puan = ids, torch.zeros(1, device=ids.device, dtype=torch.float64)
    for _ in range(n):
        logp = torch.log_softmax(sonraki_logit(model, diziler), -1).double()       # (b', V)
        V = logp.size(-1)
        aday = (puan[:, None] + logp).view(-1)
        puan, idx = aday.topk(min(b, aday.numel()))
        diziler = torch.cat([diziler[idx // V], (idx % V)[:, None]], dim=1)
    en = int(puan.argmax())
    return diziler[en:en + 1], float(puan[en])


# ================================================================ ölçütler
def ngram_orani(satirlar, n):
    """Her satır için tekrar etmeyen n-gram oranı (distinct-n); satırlar üzerinden ortalama."""
    oranlar = []
    for s in satirlar:
        gr = [tuple(s[i:i + n]) for i in range(len(s) - n + 1)]
        oranlar.append(len(set(gr)) / len(gr))
    return float(np.mean(oranlar))


def tekrar_orani(satirlar, n=3):
    """n-gram'ların, aynı satırda daha önce görülmüş olanlarının oranı."""
    oranlar = []
    for s in satirlar:
        gorulen, tekrar, say = set(), 0, 0
        for i in range(len(s) - n + 1):
            gr = tuple(s[i:i + n])
            tekrar += gr in gorulen
            gorulen.add(gr)
            say += 1
        oranlar.append(tekrar / say)
    return float(np.mean(oranlar))


@torch.no_grad()
def hedef_nll(model, ids, L0):
    """Üretilen kısmın hedef model altındaki token başına negatif log olasılığı (nat), sıcaklık 1."""
    return float(-dizi_logp(model, ids, L0).mean())


# ================================================================ spekülatif kod çözme (Algoritma 1)
def ornekle_np(p, rng):
    return int(np.searchsorted(np.cumsum(p), rng.random() * p.sum(), side="right").clip(0, len(p) - 1))


def spek_adim(q_fn, p_fn, onek, gamma, rng):
    """Leviathan ve ark. Algoritma 1 (2211.17192 §2.3). q_fn(önek) -> (V,) ; p_fn(önek, tahminler) -> gamma+1 vektör.
    Döner: (yeni token'lar, kabul edilen n, reddedildi mi)."""
    tahmin, qs = [], []
    for _ in range(gamma):
        q = q_fn(onek + tahmin)
        tahmin.append(ornekle_np(q, rng))
        qs.append(q)
    ps = p_fn(onek, tahmin)
    n = gamma
    for i in range(gamma):
        if rng.random() > ps[i][tahmin[i]] / qs[i][tahmin[i]]:        # r_i > p_i(x)/q_i(x): reddet
            n = i
            break
    if n < gamma:
        rez = np.maximum(ps[n] - qs[n], 0.0)
        t = ornekle_np(rez / rez.sum(), rng)
    else:
        t = ornekle_np(ps[gamma], rng)
    return tahmin[:n] + [t], n, n < gamma


def spek_uret(q_fn, p_fn, onek, n_yeni, gamma, rng, sayac=None):
    cikti = list(onek)
    while len(cikti) - len(onek) < n_yeni:
        yeni, n, red = spek_adim(q_fn, p_fn, cikti, gamma, rng)
        cikti += yeni
        if sayac is not None:
            sayac["iter"] += 1
            sayac["token"] += len(yeni)
            sayac["kabul"] += n
            sayac["deneme"] += n + int(red)
    return cikti[:len(onek) + n_yeni]


def model_fn(model):
    """Modeli q_fn/p_fn arayüzüne bağlar (sıcaklık 1, ham softmax)."""
    @torch.no_grad()
    def q_fn(onek):
        x = torch.tensor([onek], device=AYGIT)
        return torch.softmax(model(x)[0, -1].double(), -1).cpu().numpy()

    @torch.no_grad()
    def p_fn(onek, tahmin):
        x = torch.tensor([onek + tahmin], device=AYGIT)
        pr = torch.softmax(model(x)[0, -(len(tahmin) + 1):].double(), -1).cpu().numpy()
        return list(pr)
    return q_fn, p_fn


# ================================================================ bölümler
def bolum_kurulum():
    baslik("1. Kurulum: hedef model (Ders 0008), veri, tokenizer")
    print(f"Python {platform.python_version()}, torch {torch.__version__}, aygıt {torch.cuda.get_device_name(0)}")
    tok = g.tokenizer_yukle()
    model = g.yukle(aygit=AYGIT)
    egitim = np.memmap(CIKTI / "0008_egitim.bin", dtype=np.uint16, mode="r")
    dogr = np.memmap(CIKTI / "0008_dogrulama.bin", dtype=np.uint16, mode="r")
    print(f"hedef model: {g.numel(model):,} parametre, V={g.CFG['V']}, bağlam {g.T_BAGLAM}; "
          f"doğrulama kaybı {g.dogrulama_kaybi(model, dogr, g.T_BAGLAM):.4f}")
    print(f"BPE: sözlük {tok.boyut()}, özel token {tok.ozel}; modelin çıkış boyu {g.CFG['V']} (EOS id 1024 çıkış dışında)")
    model.eval()
    return tok, model, egitim, dogr


def bolum_elle():
    baslik("2. Elle örnek: V=6 logit, sıcaklık, top-k, top-p, min-p")
    z = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0, -2.0], dtype=torch.float64)
    ad = "abcdef"
    e = z.exp()
    print(f"z = {z.tolist()}")
    print(f"exp(z) = {yaz_dizi(e, 4)}  toplam {float(e.sum()):.4f}")
    p = e / e.sum()
    print(f"p = {yaz_dizi(p, 4)}  (softmax; entropi {entropi(p):.4f} nat, ln V = {math.log(6):.4f})")
    print(f"azalan sırada birikimli kütle = {yaz_dizi(p.cumsum(0), 4)}")
    pk = isle(z, top_k=3)
    print(f"top-k=3: küme {[ad[i] for i in range(6) if pk[i] > 0]}, kütle {float(p[:3].sum()):.4f}, yeni p = {yaz_dizi(pk, 4)}")
    for tp in (0.9, 0.8):
        pp = isle(z, top_p=tp)
        print(f"top-p={tp}: küme {[ad[i] for i in range(6) if pp[i] > 0]}, kütle {float(p[pp > 0].sum()):.4f}, yeni p = {yaz_dizi(pp, 4)}")
    for mp in (0.1, 0.15):
        pm = isle(z, min_p=mp)
        print(f"min-p={mp}: eşik {mp}*{float(p.max()):.4f} = {mp * float(p.max()):.4f}, küme {[ad[i] for i in range(6) if pm[i] > 0]}, yeni p = {yaz_dizi(pm, 4)}")
    for T in (0.5, 1.0, 2.0):
        pt = torch.softmax(z / T, 0)
        print(f"T={T}: z/T = {yaz_dizi(z / T, 2)}  p = {yaz_dizi(pt, 4)}  entropi {entropi(pt):.4f}")
    print("--- küme boyutu bağlama göre (V=6) ---")
    dagilimlar = {"sivri": [5.0, 1.0, 0.0, 0.0, -1.0, -1.0], "orta": [2.0, 1.0, 0.5, 0.0, -1.0, -2.0], "düz": [0.3, 0.2, 0.1, 0.0, -0.1, -0.2]}
    boy = lambda q: int((q > 0).sum())  # noqa: E731
    for ad_, zz in dagilimlar.items():
        zz = torch.tensor(zz, dtype=torch.float64)
        pp_ = torch.softmax(zz, 0)
        print(f"{ad_:5s}: p_max {float(pp_.max()):.4f} entropi {entropi(pp_):.3f} | top-k=3 -> {boy(isle(zz, top_k=3))} | "
              f"top-p=0.9 -> {boy(isle(zz, top_p=0.9))} | min-p=0.1 -> {boy(isle(zz, min_p=0.1))}")

    def kaba_top_p(pv, tp):
        s = np.argsort(-pv)
        for m in range(1, len(pv) + 1):
            if pv[s[:m]].sum() >= tp:
                return set(s[:m].tolist())
    rng = np.random.default_rng(0)
    ok = True
    for _ in range(2000):
        zz = torch.tensor(rng.normal(0, 2, 12))
        tp = float(rng.uniform(0.3, 0.99))
        pv = torch.softmax(zz, 0)
        ok &= set(torch.nonzero(isle(zz, top_p=tp)).flatten().tolist()) == kaba_top_p(pv.numpy(), tp)
    esit("top-p kümesi = kaba kuvvetle bulunan en küçük küme (2000 rastgele)", int(ok), 1)


def bolum_sicaklik(model, dogr):
    baslik("3. Sıcaklık: limitler ve entropi")
    z = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0, -2.0], dtype=torch.float64)
    print("T      | p_a      | entropi  | dH/dT sonlu fark | Var_p(z)/T^3")
    h = lambda t: entropi(torch.softmax(z / t, 0))  # noqa: E731
    for T in (0.05, 0.25, 0.5, 1.0, 2.0, 5.0, 50.0):
        pt = torch.softmax(z / T, 0)
        d = (h(T * 1.0001) - h(T * 0.9999)) / (T * 0.0002)
        var = float((pt * z ** 2).sum() - (pt * z).sum() ** 2)
        print(f"{T:6.2f} | {float(pt[0]):.6f} | {entropi(pt):.6f} | {d:+.6e}    | {var / T ** 3:+.6e}")
    print(f"limitler: T=0.001 -> p_a = {float(torch.softmax(z / 0.001, 0)[0]):.6f}; T=1e6 -> p = {yaz_dizi(torch.softmax(z / 1e6, 0), 6)} (1/V = {1 / 6:.6f})")
    T = 200.0
    pt = torch.softmax(z / T, 0)
    yak = 1 / 6 + (z - z.mean()) / (6 * T)
    print(f"T=200: tam p - birinci derece açılım 1/V + (z_i - zbar)/(V T), en büyük fark {float((pt - yak).abs().max()):.2e}")
    x = torch.from_numpy(dogr[1000:1016].astype(np.int64))[None].to(AYGIT)
    logit = sonraki_logit(model, x)[0]
    print("--- gerçek bağlam (doğrulama[1000:1016]), V=1024: sıcaklığa göre entropi ve en büyük olasılık ---")
    siralar = []
    for T in (0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 5.0, 20.0, 100.0):
        pt = torch.softmax(logit.double() / T, -1)
        siralar.append((T, entropi(pt), float(pt.max())))
        print(f"T={T:6.1f}: entropi {entropi(pt):.4f} nat (ln V = {math.log(1024):.4f}), p_max {float(pt.max()):.4f}, "
              f"%99 kütle için token sayısı {int((pt.sort(descending=True).values.cumsum(0) < 0.99).sum()) + 1}")
    return logit, siralar


def bolum_durma(model, tok, dogr):
    baslik("4. Üretim döngüsü ve durma koşulları")
    istem = torch.from_numpy(dogr[2000:2016].astype(np.int64))[None].to(AYGIT)
    print(f"istem: {tok.decode(istem[0].tolist())!r}")
    nn_id = [i for i in range(g.CFG["V"]) if tok.decode_bayt([i]) == b"\n\n"]
    eos_id = nn_id[0] if nn_id else [i for i in range(g.CFG["V"]) if tok.decode_bayt([i]) == b"."][0]
    print(f"deneme EOS'u: id {eos_id} = {tok.decode_bayt([eos_id])!r} (model gerçek EOS bilmez; bu bir yer tutucudur)")
    for ad, kw in (("en çok 40", dict(en_cok=40)), ("EOS", dict(en_cok=40, eos=eos_id)), ("durma dizesi '.\\n'", dict(en_cok=40, durma=".\n"))):
        yeni, metin, sebep = uret_tek(model, tok, istem, **kw)
        print(f"[{ad}] {len(yeni)} token, sebep: {sebep}; metin: {metin!r}")


def bolum_greedy_isin(model, tok, dogr):
    baslik("5. Açgözlü ve ışın araması")
    PX = {"bas": [0.5, 0.4, 0.1], 0: [0.2, 0.2, 0.6], 1: [0.1, 0.85, 0.05]}     # 0=x, 1=y, 2=EOS ($)
    UZ = 4          # en çok 4 içerik token'ı, sonra zorunlu EOS

    def adim(diz):
        if len(diz) == UZ:
            return [0.0, 0.0, 1.0]
        return PX["bas" if not diz else diz[-1]]

    yigin, biten = [([], 0.0)], []
    while yigin:
        diz, lp = yigin.pop()
        for t, pr in enumerate(adim(diz)):
            if pr > 0:
                (biten if t == 2 else yigin).append((diz + [t], lp + math.log(pr)))
    ad = "xy$"
    print(f"oyuncak: {len(biten)} tam dizi, toplam olasılık {sum(math.exp(l) for _, l in biten):.6f}")
    for alpha in (0.0, 1.0):
        en = max(biten, key=lambda s: s[1] / len(s[0]) ** alpha)
        print(f"kesin en iyi (alpha={alpha}): {''.join(ad[t] for t in en[0])} log P {en[1]:.4f} P {math.exp(en[1]):.4f} uzunluk {len(en[0])} puan {en[1] / len(en[0]) ** alpha:.4f}")
    for b in (1, 2):
        hyp, bitti = [([], 0.0)], []
        for _ in range(UZ + 1):
            aday = []
            for diz, lp in hyp:
                for t, pr in enumerate(adim(diz)):
                    if pr > 0:
                        aday.append((diz + [t], lp + math.log(pr)))
            aday = sorted(aday, key=lambda s: -s[1])[:b]
            bitti += [s for s in aday if s[0][-1] == 2]
            hyp = [s for s in aday if s[0][-1] != 2]
        for alpha in (0.0, 1.0):
            en = max(bitti, key=lambda s: s[1] / len(s[0]) ** alpha)
            print(f"ışın b={b}, alpha={alpha}: seçilen {''.join(ad[t] for t in en[0])} log P {en[1]:.4f} puan {en[1] / len(en[0]) ** alpha:.4f}; bitenler: "
                  + ", ".join(f"{''.join(ad[t] for t in s[0])}:{math.exp(s[1]):.4f}" for s in bitti))
    # gerçek model
    konumlar = (3000, 9000, 15000, 21000, 27000, 33000, 39000, 45000)
    istemler = [torch.from_numpy(dogr[i:i + 16].astype(np.int64))[None].to(AYGIT) for i in konumlar]
    N = 64
    print(f"--- gerçek model: 8 istem, {N} yeni token ---")
    topl = {"açgözlü": [], "ışın b=4": [], "ışın b=16": []}
    for ist in istemler:
        gr = uret(model, ist, N, mod="greedy")
        topl["açgözlü"].append((gr, float(dizi_logp(model, gr, 16).sum())))
        for b in (4, 16):
            d, lp = isin_ara(model, ist, N, b)
            topl[f"ışın b={b}"].append((d, lp))
    d1, lp1 = isin_ara(model, istemler[0], N, 1)
    esit("ışın b=1 = açgözlü (aynı token'lar)", int(torch.equal(d1, topl["açgözlü"][0][0])), 1)
    d4, lp4 = topl["ışın b=4"][0]
    esik("ışın puanı - teacher-forcing toplam log P (mutlak)", abs(float(dizi_logp(model, d4, 16).sum()) - lp4), 1e-3)
    for ad_, lst in topl.items():
        lps = [lp for _, lp in lst]
        print(f"{ad_:10s}: ortalama toplam log P {np.mean(lps):9.3f}  (token başına {np.mean(lps) / N:.3f}); tekrar-3gram {tekrar_orani([d[0, 16:].tolist() for d, _ in lst]):.3f}; "
              f"distinct-2 {ngram_orani([d[0, 16:].tolist() for d, _ in lst], 2):.3f}")
    print(f"istem 0: {tok.decode(istemler[0][0].tolist())!r}")
    print(f"  açgözlü  : {tok.decode(topl['açgözlü'][0][0][0, 16:].tolist())!r}")
    print(f"  ışın b=16: {tok.decode(topl['ışın b=16'][0][0][0, 16:].tolist())!r}")


def bolum_karsilastir(model, tok, dogr):
    baslik("6. Örnekleme stratejileri: aynı 8 istem x 4 örnek, 96 yeni token")
    L0, N = 16, 96
    konumlar = (3000, 9000, 15000, 21000, 27000, 33000, 39000, 45000)
    ids0 = torch.stack([torch.from_numpy(dogr[i:i + L0].astype(np.int64)) for i in konumlar for _ in range(4)]).to(AYGIT)
    gercek = torch.stack([torch.from_numpy(dogr[i:i + L0 + N].astype(np.int64)) for i in konumlar for _ in range(4)]).to(AYGIT)
    yontemler = [
        ("gerçek metin", None),
        ("açgözlü", dict(mod="greedy")),
        ("saf örnekleme T=1", dict()),
        ("T=0.7", dict(T=0.7)),
        ("top-k=40", dict(top_k=40)),
        ("top-p=0.9", dict(top_p=0.9)),
        ("top-p=0.5", dict(top_p=0.5)),
        ("min-p=0.05", dict(min_p=0.05)),
        ("min-p=0.2", dict(min_p=0.2)),
        ("açgözlü + tekrar cezası 1.3", dict(mod="greedy", ceza=dict(tekrar=1.3))),
        ("açgözlü + frekans 0.5", dict(mod="greedy", ceza=dict(frekans=0.5))),
        ("açgözlü + varlık 1.0", dict(mod="greedy", ceza=dict(varlik=1.0))),
    ]
    print(f"{'yöntem':30s} | NLL (nat) | ppl   | distinct-1 | distinct-2 | distinct-3 | tekrar-3gram")
    metinler = {}
    for ad, kw in yontemler:
        if kw is None:
            ids = gercek
        else:
            gen = torch.Generator(device=AYGIT).manual_seed(12)
            ids = uret(model, ids0, N, gen=gen, **kw)
        nll = hedef_nll(model, ids, L0)
        satir = [r[L0:].tolist() for r in ids]
        d1, d2, d3 = (ngram_orani(satir, n) for n in (1, 2, 3))
        metinler[ad] = tok.decode(ids[0, L0:L0 + 40].tolist()).replace("\n", " | ")
        print(f"{ad:30s} | {nll:9.3f} | {math.exp(nll):5.1f} | {d1:10.3f} | {d2:10.3f} | {d3:10.3f} | {tekrar_orani(satir):.3f}")
    print("--- ilk dizinin ilk 40 token'ı ---")
    for ad, m in metinler.items():
        print(f"{ad:30s}: {m}")


def bolum_ceza():
    baslik("7. Cezalar: elle örnek")
    logit = torch.tensor([[3.0, 2.0, -1.0, 0.0]])
    gecmis = torch.tensor([[0, 0, 2]])      # a iki kez, c bir kez
    print(f"logit = {logit.tolist()[0]}; geçmiş sayıları: a=2, b=0, c=1, d=0")
    print(f"frekans c_f=0.5: {ceza_uygula(logit, gecmis, frekans=0.5).tolist()[0]}   (3-0.5*2=2, 2, -1-0.5*1=-1.5, 0)")
    print(f"varlık c_p=1.0 : {ceza_uygula(logit, gecmis, varlik=1.0).tolist()[0]}   (3-1=2, 2, -1-1=-2, 0)")
    print(f"tekrar theta=1.5: {ceza_uygula(logit, gecmis, tekrar=1.5).tolist()[0]}   (3/1.5=2, 2, -1*1.5=-1.5, 0)")
    print(f"softmax önce {yaz_dizi(torch.softmax(logit[0], 0), 4)}  sonra (tekrar 1.5) {yaz_dizi(torch.softmax(ceza_uygula(logit, gecmis, tekrar=1.5)[0], 0), 4)}")


def bolum_kisitli(model, tok):
    baslik("8. Sınırlı kod çözme: DFA ile logit maskeleme")
    L1, L2 = '{"ad":"', '","n":'
    n1, n2, K, D = len(L1), len(L2), 8, 3          # ad en çok K harf, n en çok D rakam
    # durumlar: 0..n1-1 L1 ilerleme | n1+i (i=0..K): i harf yazıldı | L2_BAS.. L2 ilerleme | R0+i (i=0..D): i rakam yazıldı | SON
    L2_BAS = n1 + K + 1                # L2'nin 1 karakteri eşleşti
    R0 = L2_BAS + (n2 - 1)             # L2 tamam, ilk rakam bekler
    SON = R0 + D + 1
    NS = SON + 1
    harf = lambda c: c.isascii() and c.isalpha()  # noqa: E731
    rakam = lambda c: c.isascii() and c.isdigit()  # noqa: E731

    def gecis(s, c):
        if s < n1:
            return s + 1 if c == L1[s] else -1
        if s <= n1 + K:
            i = s - n1
            if harf(c) and i < K:
                return s + 1
            return L2_BAS if (i >= 1 and c == L2[0]) else -1
        if s < R0:
            return s + 1 if c == L2[s - L2_BAS + 1] else -1
        if s <= R0 + D:
            i = s - R0
            if rakam(c) and i < D and not (i == 0 and c == "0"):     # JSON'da öndeki sıfır yok
                return s + 1
            return SON if (i >= 1 and c == "}") else -1
        return -1

    V = g.CFG["V"]
    dizgeler = []
    for i in range(V):
        try:
            dizgeler.append(tok.decode_bayt([i]).decode("ascii"))
        except UnicodeDecodeError:
            dizgeler.append(None)
    nxt = torch.full((NS, V), -1, dtype=torch.long)
    for s in range(NS):
        for i, d in enumerate(dizgeler):
            if not d:
                continue
            c_s = s
            for c in d:
                c_s = gecis(c_s, c)
                if c_s < 0:
                    break
            nxt[s, i] = c_s
    izinli = (nxt >= 0).sum(1)
    print(f"durum sayısı {NS}; ASCII token sayısı {sum(d is not None for d in dizgeler)} / {V}")
    print(f"izinli token sayısı: başlangıç {int(izinli[0])}; ilk harf {int(izinli[n1])}; harf döngüsü {int(izinli[n1 + 1])}; sekizinci harftan sonra {int(izinli[n1 + K])}; "
          f"ilk rakam {int(izinli[R0])}; rakam döngüsü {int(izinli[R0 + 1])}; üçüncü rakamdan sonra {int(izinli[R0 + D])}")
    nxt = nxt.to(AYGIT)
    B, MAXA = 200, 40
    gen = torch.Generator(device=AYGIT).manual_seed(5)
    nl = [i for i in range(V) if tok.decode_bayt([i]) == b"\n"][0]
    ids = torch.full((B, 1), nl, device=AYGIT)
    durum = torch.zeros(B, dtype=torch.long, device=AYGIT)
    kutle = []
    for _ in range(MAXA):
        logit = sonraki_logit(model, ids)
        p = torch.softmax(logit, -1)
        aktif = durum != SON
        izin = torch.where(aktif[:, None], nxt[durum] >= 0, torch.ones_like(p, dtype=torch.bool))
        kutle.append(float((p * izin).sum(-1)[aktif].mean()))
        s = torch.multinomial(torch.softmax(logit.masked_fill(~izin, float("-inf")), -1), 1, generator=gen)
        s = torch.where(aktif[:, None], s, torch.full_like(s, nl))        # biten diziye dolgu (atılacak)
        durum = torch.where(aktif, nxt[durum, s[:, 0]], durum)
        ids = torch.cat([ids, s], dim=1)
        if not (durum != SON).any():
            break
    metinler = []
    for r in range(B):
        t = tok.decode_bayt(ids[r, 1:].tolist()).decode("ascii")
        metinler.append(t[:t.index("}") + 1] if "}" in t else t)
    gecerli = 0
    for t in metinler:
        try:
            o = json.loads(t)
            gecerli += isinstance(o, dict) and set(o) == {"ad", "n"} and isinstance(o["ad"], str) and isinstance(o["n"], int)
        except ValueError:
            pass
    print(f"kısıtlı: {B} örnekten {gecerli} tanesi json.loads ile ayrışır ve şemaya uyar; {ids.size(1) - 1} adımda bitmeyen: {int((durum != SON).sum())}")
    print(f"adım başına izinli token kütlesi (aktif dizilerde ortalama): ilk adım {kutle[0]:.4f}, ortalama {np.mean(kutle):.4f}, en küçük {min(kutle):.4f}")
    print("örnekler:", metinler[:5])
    istem = torch.tensor([tok.encode('{"ad":"')], device=AYGIT).repeat(B, 1)
    ser = uret(model, istem, 24, gen=torch.Generator(device=AYGIT).manual_seed(5))
    gec2 = 0
    for r in range(B):
        t = tok.decode(ser[r].tolist())
        try:
            json.loads(t)
            gec2 += 1
        except ValueError:
            pass
        if r == 0:
            print(f"kısıtsız örnek (istem '{{\"ad\":\"' + 24 token): {t!r}")
    print(f"kısıtsız: {B} örnekten {gec2} tanesi json.loads ile ayrışır")
    esit("kısıtlı örneklerin hepsi geçerli", gecerli, B)


def bolum_puan(model, tok, dogr):
    baslik("9. Dizi log olasılığı ile yanıt puanlama")
    j0 = 5000
    istem = torch.from_numpy(dogr[j0:j0 + 16].astype(np.int64))[None].to(AYGIT)
    gercek = torch.from_numpy(dogr[j0 + 16:j0 + 28].astype(np.int64))[None].to(AYGIT)
    kisa = gercek[:, :4]
    gen_ = uret(model, istem, 12, mod="greedy")[:, 16:]
    rng = np.random.default_rng(0)
    kar = gercek[:, torch.from_numpy(rng.permutation(12)).to(AYGIT)]
    print(f"istem: {tok.decode(istem[0].tolist())!r}")
    adaylar = [("gerçek devam (12 token)", gercek), ("gerçek devamın ilk 4 token'ı", kisa), ("açgözlü devam (12)", gen_), ("gerçeğin karıştırılmışı (12)", kar)]
    print(f"{'aday':30s} | n  | toplam log P | token başına | ppl")
    puanlar = []
    for ad, a in adaylar:
        lp = dizi_logp(model, torch.cat([istem, a], dim=1), 16)
        puanlar.append((ad, float(lp.sum()), float(lp.mean())))
        print(f"{ad:30s} | {a.size(1):2d} | {float(lp.sum()):12.3f} | {float(lp.mean()):12.3f} | {math.exp(-float(lp.mean())):6.2f}")
    print(f"toplam log P'ye göre sıra: {[p[0] for p in sorted(puanlar, key=lambda p: -p[1])]}")
    print(f"token başına log P'ye göre sıra: {[p[0] for p in sorted(puanlar, key=lambda p: -p[2])]}")
    ids = torch.cat([istem, gercek], dim=1)
    adim_adim = 0.0
    for t in range(12):
        lg = torch.log_softmax(sonraki_logit(model, ids[:, :16 + t]), -1)
        adim_adim += float(lg[0, ids[0, 16 + t]])
    esik("adım adım toplam - tek geçiş toplam (mutlak)", abs(adim_adim - float(dizi_logp(model, ids, 16).sum())), 1e-3)


def taslak_egit(egitim, dogr):
    baslik("10a. Taslak model: aynı mimari, küçük (d=128, h=4, M=2); aynı veri ve BPE")
    CFG = dict(V=g.CFG["V"], d=128, h=4, M=2)
    torch.manual_seed(0)
    model = g.GPT(**CFG, dropout=0.1).to(AYGIT)
    print(f"taslak: {g.numel(model):,} parametre (hedef {g.numel(g.yukle()):,}); oran {g.numel(model) / g.numel(g.yukle()):.3f}")
    ayar = dict(adim=1200, B=64, lr=3e-3, lr_min=3e-4, wd=0.1, warm=50, klip=1.0)
    opt, _ = g.optimizer_kur(model, ayar["lr"], ayar["wd"])
    gen = torch.Generator().manual_seed(0)
    en_iyi, durum = (1e9, -1), None
    t0 = time.perf_counter()
    for adim in range(ayar["adim"] + 1):
        if adim % 100 == 0:
            val = g.dogrulama_kaybi(model, dogr, g.T_BAGLAM)
            if val < en_iyi[0]:
                en_iyi, durum = (val, adim), {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"adım {adim:5d} | doğrulama {val:.4f} (ppl {math.exp(val):.2f})")
        if adim == ayar["adim"]:
            break
        for gr in opt.param_groups:
            gr["lr"] = g.lr_cizelge(adim, ayar["lr"], ayar["lr_min"], ayar["warm"], ayar["adim"])
        x, y = g.batch_al(egitim, ayar["B"], g.T_BAGLAM, gen)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            _, kayip = model(x, y)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), ayar["klip"])
        opt.step()
    model.load_state_dict(durum)
    model.eval()
    torch.save({"cfg": CFG, "durum": durum, "dogrulama_kaybi": en_iyi[0]}, CIKTI / "0012_taslak.pt")
    print(f"en iyi taslak doğrulama kaybı {en_iyi[0]:.4f} (adım {en_iyi[1]}); eğitim {time.perf_counter() - t0:.0f} s")
    return model


def bolum_spekulatif(hedef, taslak, tok, dogr):
    baslik("10. Spekülatif kod çözme")
    rng = np.random.default_rng(0)
    # --- 10.1 oyuncak: V=4, kesin sayım
    p = np.array([0.4, 0.4, 0.15, 0.05])
    q = np.array([0.2, 0.5, 0.1, 0.2])
    mn = np.minimum(p, q)
    beta = mn.sum()
    rez = np.maximum(p - q, 0)
    rez_n = rez / rez.sum()
    print("--- 10.1 oyuncak, V=4 ---")
    print(f"p = {yaz_dizi(p, 2)}, q = {yaz_dizi(q, 2)}")
    print(f"min(p,q) = {yaz_dizi(mn, 2)}; beta = sum min = {beta:.2f}; D_LK = 1 - beta = {1 - beta:.2f}")
    print(f"min(1, p/q) = {yaz_dizi(np.minimum(1, p / q), 4)}")
    print(f"(p-q)+ = {yaz_dizi(rez, 2)}, toplam {rez.sum():.2f} = 1 - beta; p' = {yaz_dizi(rez_n, 2)}")
    kabul_k = q * np.minimum(1, p / q)
    cikis = kabul_k + (1 - beta) * rez_n
    print(f"kabul kütlesi q min(1,p/q) = {yaz_dizi(kabul_k, 4)}; ret kütlesi (1-beta) p' = {yaz_dizi((1 - beta) * rez_n, 4)}")
    print(f"toplam P(x) = {yaz_dizi(cikis, 4)}  (p ile aynı mı: {np.allclose(cikis, p)})")
    esik("kesin: |çıktı dağılımı - p|_max", float(np.abs(cikis - p).max()), 1e-12)
    N = 200000
    ornek = np.empty(N, dtype=int)
    for i in range(N):
        x = ornekle_np(q, rng)
        ornek[i] = x if rng.random() <= p[x] / q[x] else ornekle_np(rez_n, rng)
    emp = np.bincount(ornek, minlength=4) / N
    print(f"deneysel ({N:,} örnek) = {yaz_dizi(emp, 4)}; en büyük sapma {np.abs(emp - p).max():.4f}; 3 sigma bandı ~ {3 * math.sqrt(0.25 / N):.4f}")
    # --- 10.2 oyuncak: ardışık, gamma=3, ilk iki token'ın ortak dağılımı
    VV, gam = 5, 3
    R = np.random.default_rng(3)
    PT = R.dirichlet(np.ones(VV) * 2.0, size=VV + 1)      # satır VV: başlangıç bağlamı
    QT = 0.5 * PT + 0.5 * R.dirichlet(np.ones(VV) * 2.0, size=VV + 1)
    son = lambda on: VV if not on else on[-1]  # noqa: E731
    q_fn = lambda on: QT[son(on)]  # noqa: E731
    p_fn = lambda on, th: [PT[son(on + th[:i])] for i in range(len(th) + 1)]  # noqa: E731
    M = 40000
    sayac = dict(iter=0, token=0, kabul=0, deneme=0)
    sayim = np.zeros((VV, VV))
    for _ in range(M):
        c = spek_uret(q_fn, p_fn, [], 2, gam, rng, sayac)
        sayim[c[0], c[1]] += 1
    beklenen = PT[VV][:, None] * PT[:VV]
    kare = ((sayim - M * beklenen) ** 2 / (M * beklenen)).sum()
    dof = VV * VV - 1
    z = (kare - dof) / math.sqrt(2 * dof)
    print(f"--- 10.2 oyuncak, V=5, gamma=3: {M:,} deneme, ilk iki token ortak dağılımı ---")
    print(f"ki-kare {kare:.1f}, serbestlik {dof}, z = (ki-kare - dof)/sqrt(2 dof) = {z:+.2f}  (|z| < 3 beklenir)")
    q_ort = QT[VV][:, None] * QT[:VV]
    kare_q = ((sayim - M * q_ort) ** 2 / (M * q_ort)).sum()
    print(f"aynı sayımın taslak dağılımına ki-karesi {kare_q:.1f} (reddedilir)")
    esik("ortak dağılım: |z|", abs(z), 3.0)
    # --- 10.3 gerçek modeller: bir bağlamda tek adım histogramı
    print("--- 10.3 gerçek modeller: tek bağlamda dağılım eşliği ---")
    onek = dogr[7000:7016].astype(np.int64).tolist()
    q_g, p_g = model_fn(taslak)[0], model_fn(hedef)[1]
    qv = q_g(onek)
    pv = p_g(onek, [])[0]
    tv_pq = 0.5 * np.abs(pv - qv).sum()
    beta_g = np.minimum(pv, qv).sum()
    print(f"bu bağlamda: beta = sum min(p,q) = {beta_g:.4f}, TV(p,q) = {tv_pq:.4f}, 1 - TV = {1 - tv_pq:.4f}")
    N = 500000
    gen = np.random.default_rng(1)
    x = gen.choice(len(qv), size=N, p=qv / qv.sum())
    r = gen.random(N)
    kabul = r <= pv[x] / qv[x]
    rez = np.maximum(pv - qv, 0)
    rez /= rez.sum()
    y = x.copy()
    y[~kabul] = gen.choice(len(qv), size=int((~kabul).sum()), p=rez)
    dogrudan = gen.choice(len(pv), size=N, p=pv / pv.sum())
    taslak_ornek = gen.choice(len(qv), size=N, p=qv / qv.sum())

    def ki_kare(o):
        sayim = np.bincount(o, minlength=len(pv)).astype(float)
        beklenen = N * pv
        kum = beklenen >= 5
        c = np.append(sayim[kum], sayim[~kum].sum())
        e = np.append(beklenen[kum], beklenen[~kum].sum())
        e_ok = e > 0
        return ((c - e)[e_ok] ** 2 / e[e_ok]).sum(), int(e_ok.sum()) - 1
    print(f"N = {N:,}; kabul oranı {kabul.mean():.4f} (beklenen beta {beta_g:.4f})")
    hist = {}
    for ad, o in (("spekülatif", y), ("hedeften doğrudan", dogrudan), ("yalnız taslak", taslak_ornek)):
        k, d = ki_kare(o)
        emp = np.bincount(o, minlength=len(pv)) / N
        hist[ad] = emp
        print(f"{ad:20s}: ki-kare {k:10.1f}, serbestlik {d}, z = {(k - d) / math.sqrt(2 * d):+8.2f}; TV(ampirik, p) = {0.5 * np.abs(emp - pv).sum():.5f}")
    # --- 10.4 gerçek sıralı üretim: alpha, gamma, hız
    print("--- 10.4 Algoritma 1, gerçek modeller: kabul oranı, token/yineleme, hız ---")
    ornekler = np.array([dogr[i:i + 16].astype(np.int64) for i in range(2000, 2000 + 16 * 200, 200)])
    betas = []
    for i in range(0, 12000, 120):
        pencere = dogr[i:i + 64].astype(np.int64).tolist()
        betas.append(np.minimum(p_g(pencere, [])[0], q_g(pencere)).sum())
    alpha_dogr = float(np.mean(betas))
    print(f"gerçek metin bağlamlarında (100 bağlam) E[beta] = {alpha_dogr:.4f} (std {np.std(betas):.3f})")
    n_yeni, nd = 64, 6
    kayit = {}
    for gamma in (1, 2, 4, 8):
        sayac = dict(iter=0, token=0, kabul=0, deneme=0)
        rng_g = np.random.default_rng(100 + gamma)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for on in ornekler[:nd]:
            spek_uret(q_g, p_g, on.tolist(), n_yeni, gamma, rng_g, sayac)
        torch.cuda.synchronize()
        sure = time.perf_counter() - t0
        a_hat = sayac["kabul"] / sayac["deneme"]
        tok_it = sayac["token"] / sayac["iter"]
        formul = (1 - a_hat ** (gamma + 1)) / (1 - a_hat)
        kayit[gamma] = (a_hat, tok_it, formul, sure)
        print(f"gamma={gamma}: alpha_hat {a_hat:.4f}; token/yineleme ölçülen {tok_it:.3f}, formül (1-a^(g+1))/(1-a) = {formul:.3f}; "
              f"hedef çağrısı {sayac['iter']} (üretilen {sayac['token']} token); {sure:.1f} s")
    x = torch.tensor([ornekler[0].tolist() + [5] * 48], device=AYGIT)

    def ort_sure(m, tekrar=60):
        with torch.no_grad():
            m(x)
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(tekrar):
                m(x)
            torch.cuda.synchronize()
        return (time.perf_counter() - t) / tekrar
    t_p, t_q = ort_sure(hedef), ort_sure(taslak)
    c = t_q / t_p
    print(f"tek ileri geçiş (B=1, T=64): hedef {t_p * 1e3:.2f} ms, taslak {t_q * 1e3:.2f} ms; c = {c:.3f}")
    rng_t = np.random.default_rng(9)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for on in ornekler[:nd]:                       # sade yöntem: aynı p_fn, aynı numpy örnekleyici, her token için bir hedef çağrısı
        c_ = on.tolist()
        for _ in range(n_yeni):
            c_.append(ornekle_np(p_g(c_, [])[0], rng_t))
    torch.cuda.synchronize()
    sade = time.perf_counter() - t0
    print(f"sade hedef örneklemesi: {nd} x {n_yeni} token, {sade:.1f} s = {nd * n_yeni / sade:.1f} token/s")
    teori = {}
    for gamma, (a_hat, tok_it, formul, sure) in kayit.items():
        teori[gamma] = (1 - a_hat ** (gamma + 1)) / ((1 - a_hat) * (gamma * c + 1))
        print(f"gamma={gamma}: ölçülen {nd * n_yeni / sure:6.1f} token/s -> hızlanma {sade / sure:.2f}x | Teorem 3.8 (alpha_hat ve ölçülen c ile) {teori[gamma]:.2f}x")
    en_g = max(teori, key=teori.get)
    print(f"Teorem 3.8'e göre en iyi gamma = {en_g} ({teori[en_g]:.2f}x); alpha > c koşulu: {kayit[en_g][0]:.3f} > {c:.3f}: {kayit[en_g][0] > c}")
    # --- 10.5 üretilen metnin hedef altında NLL'si
    print("--- 10.5 üretilen metnin hedef altında token başına NLL'si (T=1), 16 dizi x 96 token ---")
    L0, N = 16, 96
    ist4 = torch.tensor(ornekler[:8].tolist(), device=AYGIT).repeat_interleave(2, dim=0)
    sonuclar = {}
    sonuclar["hedeften doğrudan"] = uret(hedef, ist4, N, gen=torch.Generator(device=AYGIT).manual_seed(21))
    sonuclar["yalnız taslak"] = uret(taslak, ist4, N, gen=torch.Generator(device=AYGIT).manual_seed(22))
    rng_s = np.random.default_rng(23)
    sonuclar["spekülatif (gamma=4)"] = torch.tensor([spek_uret(q_g, p_g, r.tolist(), N, 4, rng_s) for r in ist4.cpu().numpy()], device=AYGIT)
    for ad, ids in sonuclar.items():
        per = (-dizi_logp(hedef, ids, L0)).mean(1).cpu().numpy()
        print(f"{ad:22s}: NLL {per.mean():.4f} nat (std hatası {per.std(ddof=1) / math.sqrt(len(per)):.4f}); distinct-2 {ngram_orani([r[L0:].tolist() for r in ids], 2):.3f}")
    return dict(p=pv, q=qv, hist=hist, kayit=kayit, c=c, alpha=alpha_dogr, teori=teori, sade=sade)


def ciz_hepsi(logit, siralar, sp):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    p = torch.softmax(logit.double(), -1)
    sirali = p.sort(descending=True).values.cpu().numpy()
    ax[0].bar(range(40), sirali[:40], color="#4c78a8")
    ax[0].set_title("Sıralı olasılıklar (ilk 40)")
    ax[0].set_xlabel("sıra")
    ax[0].set_ylabel("p")
    cum = np.cumsum(sirali)
    ax[1].plot(range(1, 101), cum[:100], color="#4c78a8")
    for tp, col in ((0.5, "#54a24b"), (0.9, "#f58518")):
        k = int(np.searchsorted(cum, tp) + 1)
        ax[1].axhline(tp, color=col, ls=":", lw=1)
        ax[1].axvline(k, color=col, ls="--", lw=1)
        ax[1].text(k + 1, tp - 0.08, f"top-p={tp}: k={k}", color=col, fontsize=8)
    ax[1].set_title("Birikimli kütle")
    ax[1].set_xlabel("küme boyutu")
    ax[2].semilogx([s[0] for s in siralar], [s[1] for s in siralar], "o-", color="#e45756", label="entropi")
    ax[2].axhline(math.log(1024), color="gray", ls=":", label="ln V")
    ax[2].set_title("Sıcaklık ve entropi")
    ax[2].set_xlabel("T")
    ax[2].set_ylabel("nat")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0012_kesme_ve_sicaklik.png", dpi=130)
    plt.close(fig)
    p, q = sp["p"], sp["q"]
    en = np.argsort(-p)[:30]
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    w = 0.28
    x = np.arange(len(en))
    ax[0].bar(x - w, p[en], w, label="hedef p", color="#4c78a8")
    ax[0].bar(x, sp["hist"]["spekülatif"][en], w, label="spekülatif", color="#54a24b")
    ax[0].bar(x + w, q[en], w, label="taslak q", color="#f58518")
    ax[0].set_title("Tek bağlamda sonraki token (p'nin en olası 30 token'ı)")
    ax[0].set_xlabel("p'ye göre sıra")
    ax[0].legend()
    ax[1].bar(x, np.minimum(p, q)[en], color="#54a24b", label="min(p,q): kabul")
    ax[1].bar(x, np.maximum(p - q, 0)[en], bottom=np.minimum(p, q)[en], color="#e45756", label="(p-q)+: artık")
    ax[1].set_title("p'nin ayrışımı: kabul + artık")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0012_spekulatif_histogram.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    a = np.linspace(0.3, 0.95, 100)
    for gam in (1, 2, 4, 8):
        ax[0].plot(a, (1 - a ** (gam + 1)) / (1 - a), label=f"gamma={gam}")
    for gam, (a_hat, tok_it, _, _) in sp["kayit"].items():
        ax[0].plot([a_hat], [tok_it], "ko")
    ax[0].set_xlabel("alpha")
    ax[0].set_ylabel("token / yineleme")
    ax[0].set_title("Denklem (1) ve ölçümler (siyah)")
    ax[0].legend()
    for c in (0.05, sp["c"]):
        ax[1].plot(a, (1 - a ** 5) / ((1 - a) * (4 * c + 1)), label=f"gamma=4, c={c:.2f}")
    ax[1].axhline(1.0, color="gray", ls=":")
    ax[1].set_xlabel("alpha")
    ax[1].set_ylabel("duvar saati hızlanması")
    ax[1].set_title("Teorem 3.8")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0012_hizlanma.png", dpi=130)
    plt.close(fig)
    print("PNG: 0012_kesme_ve_sicaklik.png 0012_spekulatif_histogram.png 0012_hizlanma.png")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    tok, hedef, egitim, dogr = bolum_kurulum()
    bolum_elle()
    logit, siralar = bolum_sicaklik(hedef, dogr)
    bolum_durma(hedef, tok, dogr)
    bolum_greedy_isin(hedef, tok, dogr)
    bolum_karsilastir(hedef, tok, dogr)
    bolum_ceza()
    bolum_kisitli(hedef, tok)
    bolum_puan(hedef, tok, dogr)
    taslak = taslak_egit(egitim, dogr)
    sp = bolum_spekulatif(hedef, taslak, tok, dogr)
    ciz_hepsi(logit, siralar, sp)
    print(f"\ntoplam süre {time.perf_counter() - t0:.0f} s; tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
