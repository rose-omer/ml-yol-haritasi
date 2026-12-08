"""Ders 0018 — Denetimli ince ayar (SFT).

Bölüm A (sıfırdan): Ders 0008'in GPT'si (Ders 0017 projesindeki modelle aynı arayüz) küçük bir
soru-cevap şablonuyla, kayıp maskeli olarak ince ayarlanır. Bölüm B: Qwen2.5-0.5B-Instruct'ı
TRL SFTTrainer ile ince ayarlar ve şablonu denetler.

Çalıştırma (GPU kapısıyla):
  python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe asama-7/kod/0018_sft.py > asama-7/kod/cikti/0018_cikti.txt
Tek bölüm için argüman: A ya da B. Tohum sabit; tek çalıştırma < 10 dk.
"""
import math
import platform
import random
import re
import sys
import time
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
GECICI = KOD / "tmp0018"
sys.path.insert(0, str(KOD))
g = import_module("0008_gpt")                      # Ders 0008: GPT, yukle, optimizer_kur, lr_cizelge
AYGIT = g.AYGIT
baslik = g.baslik
SISTEM = "You are a helpful assistant."
OZEL = ["<|sistem|>", "<|kullanici|>", "<|asistan|>", "<|son|>"]


def kontrol(ad, kosul):
    print(f"{ad}: {'GEÇTİ' if kosul else 'KALDI'}")
    assert kosul, ad


# ================================================================ A1. Şablon, token'lar, maske
def sablon(soru, cevap=None, sistem=SISTEM):
    """Sohbet şablonu (dizge). cevap=None ise üretim istemi: '<|asistan|>' ile biter."""
    s = f"<|sistem|>{sistem}<|son|><|kullanici|>{soru}<|son|><|asistan|>"
    return s if cevap is None else s + f"{cevap}<|son|>"


def tokenizer_kur():
    tok = g.tokenizer_yukle()
    for ad in OZEL:
        tok.ozel_ekle(ad)
    return tok


def kodla(tok, soru, cevap):
    """(ids, etiket). Etiket: asistan başlığına kadar -100; cevap ve <|son|> kendi kimliği."""
    ids = tok.encode(sablon(soru, cevap))
    a = ids.index(tok.ozel["<|asistan|>"])
    return ids, [-100] * (a + 1) + ids[a + 1:]


def veri_kur(tok):
    """Toplama (a + b, 0..9) ve sözcük tekrarı. Eğitim ve sınama havuzları ayrık."""
    metin = g.VERI.read_text(encoding="utf-8")[: int(0.9 * len(g.VERI.read_text(encoding="utf-8")))]
    sayac = {}
    for w in re.findall(r"[a-z]{4,8}", metin.lower()):
        sayac[w] = sayac.get(w, 0) + 1
    kelimeler = [w for w, c in sorted(sayac.items(), key=lambda x: (-x[1], x[0])) if c >= 8][:1500]
    r = random.Random(0)
    r.shuffle(kelimeler)
    k_test, k_egit = kelimeler[:40], kelimeler[40:]
    ciftler = [(a, b) for a in range(10) for b in range(10)]
    r.shuffle(ciftler)
    c_test, c_egit = ciftler[:25], ciftler[25:]

    def topla(a, b):
        return (f"What is {a} plus {b}?", str(a + b), "topla")

    def tekrar(w):
        return (f"Repeat:\n{w}", w, "tekrar")

    egit = [topla(a, b) for a, b in c_egit] + [tekrar(w) for w in k_egit]
    test = [topla(a, b) for a, b in c_test] + [tekrar(w) for w in k_test]
    return egit, test


def ornekleri_kodla(tok, liste):
    return [dict(ids=i, lab=l, tur=t, soru=s, cevap=c) for (s, c, t) in liste for i, l in [kodla(tok, s, c)]]


# ================================================================ A2. Model ve eğitim
def sft_modeli(tok):
    """Ders 0008'in önceden eğitilmiş GPT'si; yeni özel token'lar için gömme tablosu büyütülür.
    Yeni satırlar = mevcut satırların ortalaması + N(0, 0.02^2) gürültü (özdeş satırları ayırmak için)."""
    taban = g.yukle()
    V = max(tok.ozel.values()) + 1
    sd = taban.state_dict()
    gen = torch.Generator().manual_seed(0)
    eski = sd["emb.weight"]
    yeni = eski.mean(0, keepdim=True).repeat(V - eski.shape[0], 1) + 0.02 * torch.randn(V - eski.shape[0], eski.shape[1], generator=gen)
    w = torch.cat([eski, yeni])
    sd["emb.weight"], sd["bas.weight"] = w, w
    m = g.GPT(V=V, d=g.CFG["d"], h=g.CFG["h"], M=g.CFG["M"], ilk=None)
    m.load_state_dict(sd)
    return m.to(AYGIT)


def toplu(ornekler, idx, maske=True, pad=0):
    """Sağa dolgulu batch: x = ids[:-1], y = etiket[1:] (maskesizde y = ids[1:]); dolgu y'de -100."""
    secili = [ornekler[i] for i in idx]
    L = max(len(o["ids"]) for o in secili) - 1
    x = torch.full((len(secili), L), pad, dtype=torch.long)
    y = torch.full((len(secili), L), -100, dtype=torch.long)
    for i, o in enumerate(secili):
        n = len(o["ids"]) - 1
        x[i, :n] = torch.tensor(o["ids"][:-1])
        y[i, :n] = torch.tensor((o["lab"] if maske else o["ids"])[1:])
    return x.to(AYGIT), y.to(AYGIT)


@torch.no_grad()
def cevap_kaybi(model, ornekler, B=64):
    """Yalnız cevap token'larında (maskeli) token ağırlıklı ortalama kayıp; sınama ölçüsü."""
    model.eval()
    toplam, sayi = 0.0, 0
    for b in range(0, len(ornekler), B):
        x, y = toplu(ornekler, range(b, min(b + B, len(ornekler))))
        logit = model(x)
        toplam += F.cross_entropy(logit.float().view(-1, logit.size(-1)), y.view(-1), ignore_index=-100, reduction="sum").item()
        sayi += (y != -100).sum().item()
    model.train()
    return toplam / sayi


def sft_egit(model, egit, adim, B=16, lr=3e-4, maske=True, tohum=0, epoch_kaydi=None, test=None):
    """AdamW (Ders 0008'in iki gruplu kurulumu, wd=0), 10 adım warmup + kosinüs, norm kırpma 1,0, bf16 autocast."""
    opt, _ = g.optimizer_kur(model, lr, 0.0)
    gen = torch.Generator().manual_seed(tohum)
    sira, kayit = [], []
    model.train()
    for a in range(adim):
        if len(sira) < B:
            sira += torch.randperm(len(egit), generator=gen).tolist()
        idx, sira = sira[:B], sira[B:]
        for grup in opt.param_groups:
            grup["lr"] = g.lr_cizelge(a, lr, 0.1 * lr, 10, adim)
        x, y = toplu(egit, idx, maske)
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            _, kayip = model(x, y)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        kayit.append((kayip.item(), gn))
        if epoch_kaydi is not None and (a + 1) % math.ceil(len(egit) / B) == 0:
            epoch_kaydi.append((cevap_kaybi(model, egit), cevap_kaybi(model, test)))
    return kayit


@torch.no_grad()
def uret_ac(model, tok, soru, max_yeni=14):
    """Açgözlü üretim; <|son|> görülünce durur. (üretilen metin, durdu mu)"""
    son = tok.ozel["<|son|>"]
    idx = torch.tensor([tok.encode(sablon(soru))], device=AYGIT)
    cikti = []
    for _ in range(max_yeni):
        s = model(idx)[0, -1].float().argmax().item()
        if s == son:
            return tok.decode(cikti), True
        cikti.append(s)
        idx = torch.cat([idx, torch.tensor([[s]], device=AYGIT)], 1)
    return tok.decode(cikti), False


def degerlendir(model, tok, test, dogr):
    model.eval()
    dogru = {"topla": [0, 0], "tekrar": [0, 0]}
    durdu = 0
    for o in test:
        metin, bitti = uret_ac(model, tok, o["soru"])
        dogru[o["tur"]][0] += int(metin == o["cevap"])
        dogru[o["tur"]][1] += 1
        durdu += int(bitti)
    model.train()
    return dict(topla=dogru["topla"][0] / dogru["topla"][1], tekrar=dogru["tekrar"][0] / dogru["tekrar"][1],
                durdu=durdu / len(test), cevap_kaybi=cevap_kaybi(model, test),
                shak=g.dogrulama_kaybi(model, dogr, g.T_BAGLAM))


def ozet(ad, r):
    print(f"{ad:<34s} toplama {r['topla']:.2f} | tekrar {r['tekrar']:.2f} | durdu {r['durdu']:.2f} | "
          f"sınama cevap kaybı {r['cevap_kaybi']:.3f} | Shakespeare doğrulama kaybı {r['shak']:.4f}")


# ================================================================ A bölümleri
def a_sablon(tok, egit):
    baslik("1. Şablon, özel token'lar ve ilk örneğin maskesi (hata ayıklama)")
    print("özel token'lar ve kimlikleri:", {k: v for k, v in tok.ozel.items()})
    soru, cevap, _ = ("What is 3 plus 4?", "7", "topla")
    dizge = sablon(soru, cevap)
    print("şablon dizgisi:", repr(dizge))
    ids, lab = kodla(tok, soru, cevap)
    parcali = []
    for p in (["<|sistem|>", SISTEM, "<|son|>", "<|kullanici|>", soru, "<|son|>", "<|asistan|>", cevap, "<|son|>"]):
        parcali += tok.encode(p)
    kontrol("bütün dizgeyi kodlamak = parça parça kodlamak", ids == parcali)
    print(f"{'konum':>5} {'id':>5}  {'token':<14} {'etiket (sonraki token)':<22}")
    for i in range(len(ids)):
        sonraki = lab[i + 1] if i + 1 < len(ids) else "-"
        parca = tok.decode([ids[i]]).replace("\n", "\\n")
        print(f"{i:5d} {ids[i]:5d}  {parca:<14} {str(sonraki):<22}")
    n_cevap = sum(1 for v in lab if v != -100)
    print(f"{len(ids)} token; kayıba giren {n_cevap} (cevap + <|son|>); maske oranı {1 - n_cevap / len(ids):.2f}")
    uz = [len(o["ids"]) for o in egit]
    kay = [sum(1 for v in o["lab"] if v != -100) for o in egit]
    print(f"eğitim kümesi: {len(egit)} örnek; ortalama uzunluk {np.mean(uz):.1f} token (en çok {max(uz)}); "
          f"kayıba giren {np.mean(kay):.2f} token/örnek = %{100 * sum(kay) / sum(uz):.1f}")
    # şablon uyuşmazlığı: soru-cevap biçimi bozulursa model asistan başlığını görmez
    yanlis = tok.encode(f"<|kullanici|>{soru}<|son|>")           # <|asistan|> başlığı yok
    print("uyuşmazlık: <|asistan|> eksik istemde son token:", repr(tok.decode(yanlis[-1:])), "(üretim bu başlıksız başlar)")


def a_elle_maske():
    baslik("2. Elle örnek: -100 etiketi ve ortalama")
    rng = np.random.default_rng(0)
    L = [rng.integers(-2, 3, (5, 3)).astype(float) for _ in range(2)]
    lab_tam = [np.array([0, 2, 1, 0, 2]), np.array([1, 0, 2, 2, 1])]
    lab_mas = [np.array([-100, -100, 1, 0, 2]), np.array([-100, -100, -100, -100, 1])]

    def pozisyon_kaybi(logit, e):
        lse = np.log(np.exp(logit).sum(1))
        return lse - logit[np.arange(len(e)), np.where(e < 0, 0, e)]

    k = [pozisyon_kaybi(L[i], lab_tam[i]) for i in range(2)]
    for i in range(2):
        print(f"dizi {'AB'[i]}: konum başına kayıp = {np.round(k[i], 4).tolist()}  maske = {lab_mas[i].tolist()}")
    gecerli = [lab_mas[i] != -100 for i in range(2)]
    ust = sum(k[i][gecerli[i]].sum() for i in range(2))
    n = sum(gecerli[i].sum() for i in range(2))
    print(f"maskesiz ortalama (10 konum)        = {sum(k[0]) / 1 / 10 + sum(k[1]) / 10:.6f}")
    print(f"maskeli toplam = {ust:.6f}; geçerli token {n} (A: {gecerli[0].sum()}, B: {gecerli[1].sum()})")
    token_ort = ust / n
    dizi_ort = np.mean([k[i][gecerli[i]].mean() for i in range(2)])
    print(f"token ortalaması = {ust:.6f} / {n} = {token_ort:.6f}")
    print(f"dizi ortalamasının ortalaması = ({k[0][gecerli[0]].mean():.6f} + {k[1][gecerli[1]].mean():.6f}) / 2 = {dizi_ort:.6f}")
    lg = torch.tensor(np.concatenate(L), dtype=torch.float64)
    et = torch.tensor(np.concatenate(lab_mas))
    f = F.cross_entropy(lg, et, ignore_index=-100).item()
    print(f"F.cross_entropy(ignore_index=-100) = {f:.6f}; fark {abs(f - token_ort):.1e}")
    kontrol("maskeli token ortalaması = F.cross_entropy", abs(f - token_ort) < 1e-9)
    # gradyan: maskeli konumların logit gradyanı sıfır
    lg.requires_grad_(True)
    F.cross_entropy(lg, et, ignore_index=-100).backward()
    gs = lg.grad.abs().sum(1)
    print("konum başına |gradyan| toplamı:", np.round(gs.numpy(), 4).tolist())
    kontrol("maskeli konumların gradyanı tam sıfır", bool((gs[et == -100] == 0).all()))
    t = F.cross_entropy(torch.zeros(2, 3), torch.tensor([-100, -100]), ignore_index=-100).item()
    print(f"tüm etiketler -100 ise ortalama = {t} (0/0)")


def a_bellek(model, tok):
    baslik("3. Tam ince ayarın bellek hesabı: parametre başına bayt")
    m = g.GPT(V=model.cfg["V"], d=384, h=6, M=6, ilk=None).to(AYGIT)
    n = g.numel(m)
    torch.cuda.synchronize()
    a0 = torch.cuda.memory_allocated()
    opt, _ = g.optimizer_kur(m, 1e-4, 0.0)
    x = torch.randint(0, 1000, (4, 32), device=AYGIT)
    with torch.autocast(AYGIT, dtype=torch.bfloat16):
        _, kayip = m(x, x)
    kayip.backward()
    opt.step()
    torch.cuda.synchronize()
    agirlik = sum(p.numel() * p.element_size() for p in m.parameters())
    grad = sum(p.grad.numel() * p.grad.element_size() for p in m.parameters())
    durum = sum(t.numel() * t.element_size() for s in opt.state.values() for k, t in s.items() if k in ("exp_avg", "exp_avg_sq"))
    print(f"parametre {n:,}; ağırlık {agirlik:,} B ({agirlik / n:.2f} B/param); gradyan {grad:,} B ({grad / n:.2f}); "
          f"AdamW m ve v {durum:,} B ({durum / n:.2f})")
    print(f"toplam {agirlik + grad + durum:,} B = {(agirlik + grad + durum) / n:.2f} B/param")
    kontrol("ağırlık + gradyan + m + v = 16 B/param (fp32 ağırlık, fp32 AdamW)", (agirlik + grad + durum) == 16 * n)
    print("ayrıca: bfloat16 ağırlık 2 + bfloat16 gradyan 2 + fp32 ana ağırlık 4 + m 4 + v 4 = 16 B/param (karışık duyarlık)")
    print(f"{'model':<22}{'parametre':>14}{'16 B/param':>14}{'+ etkinleştirmeler':>20}")
    tablo = [("bu ders GPT", n), ("Qwen2.5-0.5B", 494_032_768), ("Qwen2.5-1.5B", 1_543_714_304),
             ("7B sınıfı", 7_000_000_000), ("70B sınıfı", 70_000_000_000)]
    for ad, p in tablo:
        print(f"{ad:<22}{p:>14,}{p * 16 / 2**30:>11.2f} GiB{'(bu sayıya girmez)':>22}")
    kontrol("Qwen2.5-0.5B tam ince ayarı 6 GiB sınırını aşar (7,4 GiB > 6)", 494_032_768 * 16 / 2**30 > 6)
    del m, opt
    torch.cuda.empty_cache()
    return tablo


@contextmanager
def blok_maskesi(maske):
    """Dikkate (T, T) bool maske verir: True = bakabilir. Ders 0007'nin is_causal=True çağrısını geçici değiştirir."""
    asil = F.scaled_dot_product_attention

    def yeni(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
        return asil(q, k, v, attn_mask=maske, dropout_p=dropout_p, **kw)

    F.scaled_dot_product_attention = yeni
    try:
        yield
    finally:
        F.scaled_dot_product_attention = asil


def a_paketleme(model, tok, egit):
    baslik("4. Dizi paketleme ve belge sınırı maskesi")
    T = 128
    uz = [len(o["ids"]) for o in egit]
    # dolgulu batch (B=16, rastgele sıra) ve paketleme: gerçek token oranı
    gen = torch.Generator().manual_seed(0)
    p = torch.randperm(len(egit), generator=gen).tolist()
    dolgulu_gercek = dolgulu_toplam = 0
    for b in range(0, len(p) - 15, 16):
        l = [uz[i] for i in p[b:b + 16]]
        dolgulu_gercek += sum(l)
        dolgulu_toplam += 16 * max(l)
    paket_blok = math.ceil(sum(uz) / T)
    print(f"dolgulu batch (B=16): gerçek token oranı {dolgulu_gercek / dolgulu_toplam:.3f}")
    print(f"paketleme (T={T}): {sum(uz)} token -> {paket_blok} blok; gerçek token oranı {sum(uz) / (paket_blok * T):.3f}")
    model.eval()
    d1 = egit[0]["ids"]
    d2 = egit[1]["ids"]
    d1b = egit[2]["ids"]
    n1, n2 = len(d1), len(d2)
    belge = torch.tensor([0] * n1 + [1] * n2)
    ust = torch.tril(torch.ones(n1 + n2, n1 + n2, dtype=torch.bool))
    blok = ust & (belge[:, None] == belge[None, :])
    print(f"belge uzunlukları {n1} ve {n2}; blok-nedensel maskede izinli göz sayısı {int(blok.sum())} / {int(ust.sum())} (düz nedensel)")
    print("belge 2'nin ilk satırı, belge 1 sütunları (düz nedensel / blok):",
          ust[n1, :n1].int().tolist()[:6], "... /", blok[n1, :n1].int().tolist()[:6], "...")
    with torch.no_grad():
        tek = model(torch.tensor([d2], device=AYGIT)).float()[0]
        paket = torch.tensor([d1 + d2], device=AYGIT)
        duz = model(paket).float()[0, n1:]
        with blok_maskesi(blok.to(AYGIT)):
            blokla = model(paket).float()[0, n1:]
        paket_b = torch.tensor([d1b[:n1] + d2] if len(d1b) >= n1 else [d1b + [0] * (n1 - len(d1b)) + d2], device=AYGIT)
        duz_b = model(paket_b).float()[0, n1:]
        with blok_maskesi(blok.to(AYGIT)):
            blokla_b = model(paket_b).float()[0, n1:]
    print(f"belge 2 logitleri, tek başına ile düz nedensel paket farkı : {(tek - duz).abs().max().item():.3e}")
    print(f"belge 2 logitleri, tek başına ile blok maskeli paket farkı : {(tek - blokla).abs().max().item():.3e}")
    print(f"belge 1 değişince belge 2 logiti, düz nedensel: {(duz - duz_b).abs().max().item():.3e}; blok maskeli: {(blokla - blokla_b).abs().max().item():.3e}")
    kontrol("blok maskeli paket = ayrı ayrı çalıştırma (fark < 1e-4)", (tek - blokla).abs().max().item() < 1e-4)
    kontrol("düz nedensel pakette belge 1 belge 2'yi etkiler (fark > 1e-3)", (tek - duz).abs().max().item() > 1e-3)
    model.train()
    return dolgulu_gercek / dolgulu_toplam, sum(uz) / (paket_blok * T)


def a_deneyler(tok, egit, test, dogr):
    baslik("5. SFT deneyleri (11 milyon parametreli GPT, 500 adım, B=16)")
    sonuc = {}
    t0 = time.time()
    m0 = sft_modeli(tok)
    r0 = degerlendir(m0, tok, test, dogr)
    ozet("SFT öncesi (gömme büyütülmüş taban)", r0)
    for soru in ("What is 3 plus 4?", "Repeat:\nlove"):
        metin, bitti = uret_ac(m0, tok, soru, 14)
        print(f"  taban, istem {soru!r}: {metin!r} (durdu: {bitti})")
    print(f"  not: Ders 0008 taban modelinin Shakespeare doğrulama kaybı 3.2828 (1024'lük gömme); {m0.cfg['V']} satıra büyütünce {r0['shak']:.4f}")
    sonuc["taban"] = r0
    adim = 500
    for ad, maske in (("SFT, maskeli kayıp (lr 3e-4)", True), ("SFT, maskesiz kayıp (lr 3e-4)", False)):
        torch.manual_seed(0)
        m = sft_modeli(tok)
        kayit = sft_egit(m, egit, adim, maske=maske)
        r = degerlendir(m, tok, test, dogr)
        r["kayit"] = kayit
        ozet(ad, r)
        sonuc[ad] = r
        gn = np.mean([k[1] for k in kayit[:20]])
        print(f"  ilk 20 adımda ortalama gradyan normu (kırpma öncesi) {gn:.3f}; son adım kaybı {kayit[-1][0]:.3f}")
        if maske:
            gor = [o for o in egit if o["tur"] == "topla"][:25] + [o for o in egit if o["tur"] == "tekrar"][:40]
            rg = degerlendir(m, tok, gor, dogr)
            print(f"  eğitimde görülen 25 toplama + 40 tekrar: toplama {rg['topla']:.2f} | tekrar {rg['tekrar']:.2f} (ezber denetimi)")
            print("  örnek çıktılar:", [uret_ac(m, tok, s)[0] for s in ("What is 3 plus 4?", "What is 9 plus 9?", "Repeat:\nlove", "Repeat:\n" + test[-1]["cevap"])])
            ana = m
        else:
            print(f"  maskesiz: ilk adım kaybı {kayit[0][0]:.3f}, son adım {kayit[-1][0]:.3f}; maskeli ilk adım {sonuc['SFT, maskeli kayıp (lr 3e-4)']['kayit'][0][0]:.3f}")
    kontrol("maskeli SFT toplama+tekrar doğruluğu maskesizden yüksek ya da eşit", (sonuc["SFT, maskeli kayıp (lr 3e-4)"]["topla"] + sonuc["SFT, maskeli kayıp (lr 3e-4)"]["tekrar"])
            >= (sonuc["SFT, maskesiz kayıp (lr 3e-4)"]["topla"] + sonuc["SFT, maskesiz kayıp (lr 3e-4)"]["tekrar"]))

    print("\n--- öğrenme oranı taraması (maskeli, 500 adım): öğrenme ve unutma ---")
    lrler = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3]
    tarama = []
    for lr in lrler:
        torch.manual_seed(0)
        m = sft_modeli(tok)
        sft_egit(m, egit, adim, lr=lr)
        r = degerlendir(m, tok, test, dogr)
        r["dtheta"] = math.sqrt(sum(((p.detach() - q.detach()) ** 2).sum().item() for p, q in zip(m.parameters(), m0.parameters())))
        ozet(f"lr {lr:.0e}", r)
        print(f"{'':<34s} ||theta - theta_0|| = {r['dtheta']:.3f}; Shakespeare kaybı artışı {r['shak'] - r0['shak']:+.4f}; "
              f"artış / ||.||^2 = {(r['shak'] - r0['shak']) / r['dtheta'] ** 2:.5f}")
        tarama.append((lr, r))
    print("  Shakespeare kaybındaki artış (unutma), taban", f"{r0['shak']:.4f}:",
          [f"{lr:.0e}: {r['shak'] - r0['shak']:+.3f}" for lr, r in tarama])

    print("\n--- aşırı öğrenme: 60 örnek, 40 epoch (lr 3e-4) ---")
    alt = [o for o in egit if o["tur"] == "topla"][:20] + [o for o in egit if o["tur"] == "tekrar"][:40]
    torch.manual_seed(0)
    m = sft_modeli(tok)
    ep = []
    sft_egit(m, alt, 40 * math.ceil(len(alt) / 12), B=12, epoch_kaydi=ep, test=test)
    for e in (0, 1, 2, 4, 9, 19, 39):
        print(f"  epoch {e + 1:2d}: eğitim cevap kaybı {ep[e][0]:.3f} | sınama cevap kaybı {ep[e][1]:.3f}")
    en_iyi = int(np.argmin([e[1] for e in ep]))
    print(f"  sınama kaybı en düşük epoch {en_iyi + 1} ({ep[en_iyi][1]:.3f}); son epoch {ep[-1][1]:.3f}")
    r_alt = degerlendir(m, tok, test, dogr)
    ozet("60 örnek, 40 epoch sonu", r_alt)

    print("\n--- veri kalitesi ve miktarı (500 adım, lr 3e-4) ---")
    r = random.Random(1)
    bozuk = []
    for o in egit:
        o = dict(o)
        if r.random() < 0.3:
            yanlis = str((int(o["cevap"]) + r.randint(1, 5)) % 19) if o["tur"] == "topla" else r.choice(egit)["cevap"]
            o["cevap"] = yanlis
            o["ids"], o["lab"] = kodla(tok, o["soru"], yanlis)
        bozuk.append(o)
    yar = random.Random(2).sample(egit, 150)
    n_boz = sum(1 for a, b in zip(egit, bozuk) if a["cevap"] != b["cevap"])
    kalite = {}
    for ad, veri in ((f"temiz, {len(yar)} örnek", yar), (f"temiz, {len(egit)} örnek", egit), (f"%{100 * n_boz / len(egit):.0f} yanlış cevap, {len(egit)} örnek", bozuk)):
        torch.manual_seed(0)
        m = sft_modeli(tok)
        sft_egit(m, veri, adim)
        rr = degerlendir(m, tok, test, dogr)
        ozet(ad, rr)
        kalite[ad] = rr
    print(f"A bölümü süresi: {time.time() - t0:.0f} s")
    return sonuc, tarama, ep, kalite


def a_ciz(sonuc, tarama, ep, kalite, tablo, paket):
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
    e = np.arange(1, len(ep) + 1)
    ax[0].plot(e, [x[0] for x in ep], label="eğitim (60 örnek)")
    ax[0].plot(e, [x[1] for x in ep], label="sınama")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("cevap kaybı"); ax[0].set_title("Aşırı öğrenme"); ax[0].legend()
    for lr, r in tarama:
        ax[1].scatter(r["shak"], r["topla"] * 0.5 + r["tekrar"] * 0.5)
        ax[1].annotate(f"{lr:.0e}", (r["shak"], r["topla"] * 0.5 + r["tekrar"] * 0.5), textcoords="offset points", xytext=(4, 4))
    ax[1].set_xlabel("Shakespeare doğrulama kaybı (unutma)"); ax[1].set_ylabel("sınama doğruluğu"); ax[1].set_title("Öğrenme oranı")
    ad = list(kalite)
    ax[2].bar(range(3), [(kalite[a]["topla"] + kalite[a]["tekrar"]) / 2 for a in ad])
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels([a.replace(", ", "\n") for a in ad], fontsize=8);ax[2].set_title("Veri kalitesi ve miktarı")
    ax[2].set_ylabel("sınama doğruluğu")
    bay = [4, 4, 8]
    adlar = ["ağırlık", "gradyan", "AdamW m, v"]
    tbl = tablo[1:]
    alt = np.zeros(len(tbl))
    for b, a in zip(bay, adlar):
        h = np.array([p * b / 2**30 for _, p in tbl])
        ax[3].bar(range(len(tbl)), h, bottom=alt, label=a)
        alt += h
    ax[3].set_yscale("log"); ax[3].set_xticks(range(len(tbl))); ax[3].set_xticklabels([a.replace(" ", "\n") for a, _ in tbl], fontsize=8)
    ax[3].axhline(6, color="k", ls="--", lw=1); ax[3].text(0, 7, "6 GiB sınırı", fontsize=8)
    ax[3].set_ylabel("GiB (etkinleştirmeler hariç)"); ax[3].set_title("Tam ince ayar: 16 B/param"); ax[3].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(CIKTI / "0018_olcumler.png", dpi=120)
    plt.close(fig)
    print("şekil: 0018_olcumler.png")


# ================================================================ B: Qwen + TRL
def b_bolumu():
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer
    import peft, transformers, trl

    baslik("B1. Qwen2.5-0.5B-Instruct: sohbet şablonu")
    print(f"transformers {transformers.__version__}, trl {trl.__version__}, peft {peft.__version__}")
    ad = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(ad)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(ad, dtype=torch.bfloat16).to("cuda")
    torch.cuda.reset_peak_memory_stats()
    print(f"parametre: {sum(p.numel() for p in model.parameters()):,}; eos {tok.eos_token!r}, pad {tok.pad_token!r}")
    mesaj = [{"role": "user", "content": "What is 2 + 3?"}, {"role": "assistant", "content": "ANSWER: 5"}]
    dizge = tok.apply_chat_template(mesaj, tokenize=False)
    print("şablonlu dizge:", repr(dizge))
    ids = tok(dizge, add_special_tokens=False)["input_ids"]
    print("özel token'lar:", {t: tok.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")})
    print("ilk 8 token:", [tok.decode([i]).replace("\n", "\\n") for i in ids[:8]], f"... toplam {len(ids)}")
    print("üretim istemi sonu:", repr(tok.apply_chat_template(mesaj[:1], tokenize=False, add_generation_prompt=True)[-30:]))

    # --- veri
    r = random.Random(0)
    havuz = set()
    while len(havuz) < 420:
        op = r.choice("+-*")
        a, b = (r.randint(10, 99), r.randint(10, 99)) if op != "*" else (r.randint(2, 19), r.randint(2, 19))
        havuz.add((a, op, b))
    havuz = sorted(havuz)
    r.shuffle(havuz)

    def kayit(t):
        a, op, b = t
        return dict(soru=f"What is {a} {op} {b}?", cevap=str(eval(f"{a}{op}{b}")))

    egit_l, test_l = [kayit(t) for t in havuz[:300]], [kayit(t) for t in havuz[300:400]]

    @torch.no_grad()
    def uret(m, istemler, max_yeni=40):
        m.eval()
        cikti = []
        for b in range(0, len(istemler), 25):
            enc = tok(istemler[b:b + 25], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            o = m.generate(**enc, max_new_tokens=max_yeni, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            cikti += tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return cikti

    def istem(soru):
        return tok.apply_chat_template([{"role": "user", "content": soru}], tokenize=False, add_generation_prompt=True)

    def olc(m, ad_):
        yan = uret(m, [istem(o["soru"]) for o in test_l])
        biçim = sum(bool(re.fullmatch(r"ANSWER: -?\d+", y.strip())) for y in yan)
        dogru = sum(bool((s := re.findall(r"-?\d+", y.replace(",", ""))) and s[-1] == o["cevap"]) for y, o in zip(yan, test_l))
        print(f"{ad_}: biçim uyumu {biçim}/100, sayısal doğruluk {dogru}/100; ilk üç çıktı: {[y.strip()[:60] for y in yan[:3]]}")
        return biçim, dogru, yan

    # --- şablon uyuşmazlığı
    baslik("B2. Şablon uyuşmazlığı: aynı model, aynı cevap, farklı şablon")
    sor = [o["soru"] for o in test_l[:40]]
    dogru_istem = [istem(s) for s in sor]
    hedef = uret(model, dogru_istem, 24)                      # modelin kendi (açgözlü) cevabı
    sablonlar = {
        "doğru (apply_chat_template)": dogru_istem,
        "sistem satırı yok": [f"<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n" for s in sor],
        "asistan başlığı yok": [tok.apply_chat_template([{"role": "user", "content": s}], tokenize=False) for s in sor],
        "Llama-2 biçimi [INST]": [f"[INST] {s} [/INST]" for s in sor],
        "düz metin Soru/Cevap": [f"Question: {s}\nAnswer:" for s in sor],
    }
    print(f"{'şablon':<30}{'cevap kaybı':>13}{"çıktı aynı":>13}")
    sonuc_sablon = {}
    for ad_, ist in sablonlar.items():
        top, say, ayni = 0.0, 0, 0
        for i, (p, h) in enumerate(zip(ist, hedef)):
            p_ids = tok(p, add_special_tokens=False)["input_ids"]
            h_ids = tok(h, add_special_tokens=False)["input_ids"]
            x = torch.tensor([p_ids + h_ids], device="cuda")
            with torch.no_grad():
                lg = model(x).logits[0, len(p_ids) - 1:-1].float()
            top += F.cross_entropy(lg, torch.tensor(h_ids, device="cuda"), reduction="sum").item()
            say += len(h_ids)
        yan = uret(model, ist, 24)
        ayni = sum(a.strip() == b.strip() for a, b in zip(yan, hedef))
        sonuc_sablon[ad_] = (top / say, ayni)
        print(f"{ad_:<30}{top / say:>13.3f}{ayni:>10d}/40")
    kontrol("doğru şablonda cevap kaybı en düşük", min(sonuc_sablon, key=lambda k: sonuc_sablon[k][0]) == "doğru (apply_chat_template)")

    # --- SFT öncesi
    baslik("B3. TRL SFTTrainer: SFT öncesi ölçüm")
    pre = olc(model, "SFT öncesi")
    peft_bellek_oncesi = torch.cuda.max_memory_allocated() / 2**30

    baslik("B4. TRL SFTTrainer: eğitim")
    veri = Dataset.from_list([dict(prompt=[{"role": "user", "content": o["soru"]}],
                                   completion=[{"role": "assistant", "content": f"ANSWER: {o['cevap']}"}]) for o in egit_l])
    torch.manual_seed(0)
    cfg = SFTConfig(output_dir=str(GECICI / "sft0018"), per_device_train_batch_size=8, num_train_epochs=2, learning_rate=2e-4,
                    lr_scheduler_type="cosine", warmup_steps=5, logging_steps=10, save_strategy="no", report_to="none",
                    bf16=True, max_length=256, seed=0, data_seed=0, disable_tqdm=True)
    lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", lora_dropout=0.0, task_type="CAUSAL_LM")
    tr = SFTTrainer(model=model, args=cfg, train_dataset=veri, processing_class=tok, peft_config=lora)
    egitilebilir = sum(p.numel() for p in tr.model.parameters() if p.requires_grad)
    toplam = sum(p.numel() for p in tr.model.parameters())
    print(f"eğitilebilir parametre {egitilebilir:,} / {toplam:,} = %{100 * egitilebilir / toplam:.2f} (LoRA; Ders 0019'da türetilir)")
    print(f"completion_only_loss = {tr.args.completion_only_loss} (prompt-completion verisinde varsayılan: yalnız tamamlama)")
    b = next(iter(tr.get_train_dataloader()))
    ids0, lab0, mask0 = b["input_ids"][0], b["labels"][0], b["attention_mask"][0]
    gercek = mask0.bool()
    print("ilk örnek, giriş (özel token'larla):", repr(tok.decode(ids0[gercek])))
    print("ilk örnek, kayıba giren token'lar :", repr(tok.decode(lab0[lab0 != -100])))
    n_kay = int((lab0 != -100).sum())
    print(f"ilk örnek: {int(gercek.sum())} token, kayıba giren {n_kay}; batch'te -100 oranı {(b['labels'] == -100).float().mean().item():.3f}")
    kontrol("kayıp yalnız 'ANSWER: n<|im_end|>' üzerinde", re.fullmatch(r"ANSWER: -?\d+<\|im_end\|>\n?", tok.decode(lab0[lab0 != -100])) is not None)
    shak = g.VERI.read_text(encoding="utf-8")
    shak = shak[int(0.9 * len(shak)):]
    sid = tok(shak, add_special_tokens=False)["input_ids"][:512 * 24]
    pencere = torch.tensor(sid).view(24, 512).to("cuda")

    @torch.no_grad()
    def shak_kaybi(m):
        m.eval()
        top = 0.0
        for i in range(0, 24, 2):
            x = pencere[i:i + 2]
            lg = m(x).logits[:, :-1].float()
            top += F.cross_entropy(lg.reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item()
        return top / (24 * 511)

    unut0 = shak_kaybi(tr.model)
    t0 = time.time()
    tr.train()
    sure = time.time() - t0
    kayip_logu = [(h["step"], h["loss"]) for h in tr.state.log_history if "loss" in h]
    print("eğitim kaybı (adım, kayıp):", [(s, round(l, 3)) for s, l in kayip_logu])
    print(f"eğitim süresi {sure:.0f} s; tepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    baslik("B5. SFT sonrası ölçüm ve unutma")
    sonra = olc(tr.model, "SFT sonrası")
    unut1 = shak_kaybi(tr.model)
    print(f"Shakespeare (genel metin) kaybı: SFT öncesi {unut0:.4f} -> sonrası {unut1:.4f} (fark {unut1 - unut0:+.4f})")
    print(f"sayısal doğruluk: öncesi {pre[1]}/100 -> sonrası {sonra[1]}/100; biçim uyumu {pre[0]}/100 -> {sonra[0]}/100")
    for o, y in list(zip(test_l, sonra[2]))[:3]:
        print(f"  {o['soru']} -> {y.strip()!r} (doğru {o['cevap']})")
    kontrol("SFT biçim uyumunu artırdı", sonra[0] > pre[0])
    print(f"tepe GPU belleği (B bölümü): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    CIKTI.mkdir(exist_ok=True)
    GECICI.mkdir(exist_ok=True)
    torch.manual_seed(0)
    parca = sys.argv[1] if len(sys.argv) > 1 else "AB"
    print(f"Python {platform.python_version()}, torch {torch.__version__}, aygıt {torch.cuda.get_device_name(0)}")
    if "A" in parca:
        tok = tokenizer_kur()
        egit_l, test_l = veri_kur(tok)
        egit, test = ornekleri_kodla(tok, egit_l), ornekleri_kodla(tok, test_l)
        dogr = np.memmap(CIKTI / "0008_dogrulama.bin", dtype=np.uint16, mode="r")
        print(f"eğitim {len(egit)} örnek, sınama {len(test)} örnek (eğitimde görülmeyen toplama çiftleri ve sözcükler)")
        a_sablon(tok, egit)
        a_elle_maske()
        m = sft_modeli(tok)
        tablo = a_bellek(m, tok)
        a_paketleme(m, tok, egit)
        del m
        sonuc, tarama, ep, kalite = a_deneyler(tok, egit, test, dogr)
        a_ciz(sonuc, tarama, ep, kalite, tablo, None)
        torch.cuda.empty_cache()
    if "B" in parca:
        b_bolumu()
    print(f"\ntepe GPU belleği (süreç): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
