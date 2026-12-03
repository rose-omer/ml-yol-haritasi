"""Ders 0024 — Proje: BPE tokenizer ve QLoRA ince ayarı.

Bölüm A (CPU): Türkçe Vikipedi derleminde bayt düzeyi BPE eğitimi (Ders 0002'deki BaytBPE sınıfı içe
aktarılır; yalnız eğitim döngüsü artımlı sayımla hızlandırılır ve BaytBPE.egit ile aynı kuralları
verdiği doğrulanır). Sözlük boyutu taraması (1k, 4k, 16k), bayt/token oranı, Qwen2.5 ve GPT-2
belirteçleyicileriyle aynı ayrılmış test metninde karşılaştırma.
Bölüm B (GPU): Qwen2.5-0.5B-Instruct üzerinde QLoRA (NF4 + çift nicemleme + LoRA, r = 8, 16, 64),
kodda üretilen Türkçe talimat kümesi (dört görev), ayrılmış test bölümü, tam eşleşme + Wilson aralığı +
eşli bootstrap + perplexity, hata sınıflandırması, adaptörü birleştirme, kayıt dosyası.
İstatistik işlevleri Ders 0023'ten (0023_degerlendirme.py) içe aktarılır.

Çalıştırma: python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 -u
            asama-7/kod/0024_proje_bpe_qlora.py > asama-7/kod/cikti/0024_cikti.txt
(Yalnız A için: ... 0024_proje_bpe_qlora.py A)
"""
import gc
import hashlib
import heapq
import importlib.util
import json
import math
import platform
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
KOK = KOD.parent
CIKTI = KOD / "cikti"
VERI = KOK / "veri"
CIKTI.mkdir(exist_ok=True)
TUR = sys.argv[1] if len(sys.argv) > 1 else "AB"
TOHUM = 24
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
HEDEFLER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SISTEM = "Türkçe, kısa ve doğru yanıt ver."
AYGIT = "cuda"
ZIRVE = [0.0]                                              # süreç boyunca en yüksek ayrılan GPU belleği (GiB)


def ice_aktar(ad, dosya):
    """Önceki dersin dosyasını içe aktarır (dosya adı rakamla başladığı için importlib)."""
    spec = importlib.util.spec_from_file_location(ad, KOD / dosya)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[ad] = mod
    spec.loader.exec_module(mod)
    return mod


bpe = ice_aktar("ders0002", "0002_bpe.py")            # BaytBPE, birlestir, GPT2_DESENI
ist = ice_aktar("ders0023", "0023_degerlendirme.py")  # wilson, se_fark_eslesmis, eslesmis_bootstrap


def baslik(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


def kontrol(ad, kosul, ayrinti=""):
    print(f"{ad}{': ' + ayrinti if ayrinti else ''} {'GEÇTİ' if kosul else 'KALDI'}")
    assert kosul, ad


def tr_kucuk(s):
    """Türkçe küçük harf: I -> ı, İ -> i (Python'un varsayılanı İ'yi iki kod noktasına açar)."""
    return s.replace("I", "ı").replace("İ", "i").lower()


def wilson_str(x, n):
    a, b = ist.wilson(x, n)
    return f"{x / n:.4f} [{a:.4f}, {b:.4f}]"


# ======================================================================
# Bölüm A: BPE
# ======================================================================
def hizli_egit(metin, sozluk_boyutu, kayit=None, desen=bpe.GPT2_DESENI):
    """BaytBPE.egit ile aynı kuralları öğrenir; her adımda yalnız etkilenen sözcükleri günceller.

    sayac: ikili -> ağırlıklı sayı; yer: ikili -> o ikiliyi içerebilen sözcük numaraları;
    yığın: (-sayı, ikili) girdileri, bayat girdiler tembel silinir. Seçim ölçütü BaytBPE.egit ile
    aynıdır: en büyük sayı, eşitlikte en küçük (sol, sağ) çifti.
    """
    tok = bpe.BaytBPE(desen)
    parca_sayisi = Counter(tok.on_bol(metin))
    kelimeler = [list(p.encode("utf-8")) for p in parca_sayisi]
    frek = list(parca_sayisi.values())
    sayac, yer = {}, defaultdict(set)
    for i, (ids, f) in enumerate(zip(kelimeler, frek)):
        for c in zip(ids, ids[1:]):
            sayac[c] = sayac.get(c, 0) + f
            yer[c].add(i)
    yigin = [(-n, c) for c, n in sayac.items()]
    heapq.heapify(yigin)
    for k in range(sozluk_boyutu - 256):
        cift = None
        while yigin:
            n, c = heapq.heappop(yigin)
            if sayac.get(c, 0) == -n:
                cift, sayi = c, -n
                break
        if cift is None:
            break
        yeni = 256 + k
        degisen = set()
        for i in yer.pop(cift):
            ids = kelimeler[i]
            if cift not in set(zip(ids, ids[1:])):
                continue                                           # bayat kayıt
            f = frek[i]
            for p in zip(ids, ids[1:]):
                sayac[p] -= f
                degisen.add(p)
            ids = bpe.birlestir(ids, cift, yeni)
            kelimeler[i] = ids
            for p in zip(ids, ids[1:]):
                sayac[p] = sayac.get(p, 0) + f
                yer[p].add(i)
                degisen.add(p)
        for p in degisen:
            n = sayac.get(p, 0)
            if n <= 0:
                sayac.pop(p, None)
            else:
                heapq.heappush(yigin, (-n, p))
        tok.birlesmeler[cift] = yeni
        tok.sozluk[yeni] = tok.sozluk[cift[0]] + tok.sozluk[cift[1]]
        if kayit is not None:
            kayit.append((cift, sayi))
    return tok


def bayt_token(tok, metin):
    """(token sayısı, bayt/token) — belirteçleyici tok.encode ya da HF tokenizer."""
    n_bayt = len(metin.encode("utf-8"))
    if hasattr(tok, "birlesmeler"):
        n = len(tok.encode(metin))
    else:
        n = len(tok(metin, add_special_tokens=False)["input_ids"])
    return n, n_bayt / n


def a_elle_ornek():
    baslik("A1. Elle örnek: ön bölme, ikili sayımı, eşitlikte küçük çift")
    metin = " ev ev ev ev evde evde evler evler"
    tok = bpe.BaytBPE()
    print("ön bölme:", dict(Counter(tok.on_bol(metin))))
    for p in Counter(tok.on_bol(metin)):
        print(f"  {p!r}: baytlar {list(p.encode('utf-8'))}")
    kayit = []
    h = hizli_egit(metin, 256 + 5, kayit)
    for k, (c, n) in enumerate(kayit):
        print(f"birleşme {k + 1}: {c} = {h.sozluk[c[0]]!r}+{h.sozluk[c[1]]!r} -> {256 + k} = {h.sozluk[256 + k]!r}, sayı {n}")
    ref = bpe.BaytBPE().egit(metin, 256 + 5)
    kontrol("hizli_egit kuralları BaytBPE.egit ile aynı (elle örnek)", h.birlesmeler == ref.birlesmeler)
    print("encode(' evlerde') =", h.encode(" evlerde"), [h.sozluk[i] for i in h.encode(" evlerde")])
    return h


def a_veri():
    metin = (VERI / "0001_trwiki.txt").read_text(encoding="utf-8")
    kes = int(len(metin) * 0.8)
    kes = metin.rfind("\n", 0, kes) + 1 or kes             # satır sınırından böl
    egitim, test = metin[:kes], metin[kes:]
    baslik("A2. Derlem: Türkçe Vikipedi (20231101.tr), ayrılmış test bölümü")
    print(f"toplam {len(metin):,} karakter, {len(metin.encode('utf-8')):,} bayt; sözcük (boşlukla) {len(metin.split()):,}")
    print(f"eğitim {len(egitim):,} karakter ({len(egitim.encode('utf-8')):,} bayt); test {len(test):,} karakter ({len(test.encode('utf-8')):,} bayt)")
    print(f"test sözcük sayısı {len(test.split()):,}; eğitimde hiç görülmeyen test sözcüğü oranı: ", end="")
    egit_s = set(egitim.split())
    ts = test.split()
    print(f"{sum(w not in egit_s for w in ts) / len(ts):.4f}")
    return egitim, test


def a_egitim(egitim, test):
    baslik("A3. BPE eğitimi (bayt düzeyi, GPT-2 ön bölme deseni), 16 384 sözcük boyutu")
    # doğrulama: hızlı eğitici = BaytBPE.egit (300 birleşme, 60 000 karakter)
    t0 = time.time()
    kucuk = egitim[:60_000]
    a = bpe.BaytBPE().egit(kucuk, 256 + 300)
    t_ref = time.time() - t0
    t0 = time.time()
    b = hizli_egit(kucuk, 256 + 300)
    t_hizli = time.time() - t0
    kontrol("hizli_egit = BaytBPE.egit (300 birleşme, 60 000 karakter)", a.birlesmeler == b.birlesmeler,
            f"BaytBPE {t_ref:.1f} sn, artımlı {t_hizli:.1f} sn")
    t0 = time.time()
    kayit = []
    tok = hizli_egit(egitim, 16384, kayit)
    sure = time.time() - t0
    print(f"eğitim: {len(tok.birlesmeler)} birleşme, sözlük {len(tok.sozluk)}, süre {sure:.1f} sn")
    for k in (0, 1, 2, 9, 99, 999, 4095, 16127):
        c, n = kayit[k]
        print(f"  birleşme {k + 1:>5}: {tok.sozluk[256 + k]!r:<22} sayı {n}")
    tok.kaydet(CIKTI / "0024_bpe_16384.json")
    y = bpe.BaytBPE.yukle(CIKTI / "0024_bpe_16384.json")
    ornek = test[:20000]
    kontrol("kaydet/yükle: aynı kodlama", y.encode(ornek) == tok.encode(ornek))
    kontrol("gidiş-dönüş: decode(encode(test)) = test", tok.decode(tok.encode(test)) == test, f"{len(test):,} karakter")
    return tok, kayit


def a_tarama(tok, egitim, test):
    from transformers import AutoTokenizer
    baslik("A4. Sözlük boyutu taraması: bayt/token (ayrılmış test metni)")
    qw = AutoTokenizer.from_pretrained(QWEN)
    g2 = AutoTokenizer.from_pretrained("gpt2")
    n_sozcuk = len(test.split())
    n_bayt = len(test.encode("utf-8"))
    print(f"test: {n_bayt:,} bayt, {len(test):,} karakter, {n_sozcuk:,} sözcük (boşlukla)")
    print(f"{'belirteçleyici':<22}{'sözlük':>8}{'token':>10}{'bayt/token':>12}{'token/sözcük':>14}{'eğitimde bayt/token':>21}")
    sonuc = {}
    for ad, k in (("kendi BPE 1k", 768), ("kendi BPE 4k", 3840), ("kendi BPE 16k", 16128)):
        t = tok.kesik(k)
        n, bt = bayt_token(t, test)
        n_e, bt_e = bayt_token(t, egitim)
        sonuc[ad] = dict(sozluk=256 + k, token=n, bt=bt, bt_egitim=bt_e)
        print(f"{ad:<22}{256 + k:>8}{n:>10,}{bt:>12.3f}{n / n_sozcuk:>14.3f}{bt_e:>21.3f}")
    for ad, t, v in (("GPT-2 (50k)", g2, len(g2)), ("Qwen2.5 (152k)", qw, len(qw))):
        n, bt = bayt_token(t, test)
        n_e, bt_e = bayt_token(t, egitim)
        sonuc[ad] = dict(sozluk=v, token=n, bt=bt, bt_egitim=bt_e)
        print(f"{ad:<22}{v:>8}{n:>10,}{bt:>12.3f}{n / n_sozcuk:>14.3f}{bt_e:>21.3f}")
    ham = n_bayt
    print(f"bayt düzeyi (sözlük 256): token = bayt sayısı {ham:,}, bayt/token 1.000")

    # eğri
    ks = [0, 100, 250, 500, 768, 1000, 2000, 3840, 6000, 9000, 12000, 16128]
    egri = []
    for k in ks:
        t = tok.kesik(k)
        egri.append((256 + k, bayt_token(t, test)[1], bayt_token(t, egitim)[1]))
    print("eğri (sözlük, test bayt/token, eğitim bayt/token):", [(a, round(b, 3), round(c, 3)) for a, b, c in egri])
    marj = [(egri[i + 1][1] - egri[i][1]) / (egri[i + 1][0] - egri[i][0]) * 1000 for i in range(len(egri) - 1)]
    print("1000 sözlük girdisi başına bayt/token kazancı (ardışık noktalar arasında):", [round(m, 3) for m in marj])

    # sözlük kullanımı ve gömme maliyeti
    kul = Counter(tok.encode(test))
    print(f"\n16k sözlükte test metninde en az bir kez görülen token: {len(kul)}/{len(tok.sozluk)} ({len(kul) / len(tok.sozluk):.3f}); 5'ten az görülen: {sum(v < 5 for v in kul.values())}; hiç görülmeyen: {len(tok.sozluk) - len(kul)}")
    d = 896
    for ad, V in (("1k", 768 + 256), ("4k", 4096), ("16k", 16384), ("Qwen2.5", 151936)):
        print(f"gömme tablosu V x d (d = {d}, Qwen2.5-0.5B gizli boyutu): {ad:<8} V = {V:>7,}: {V * d / 1e6:7.2f} milyon parametre")

    # aynı cümle
    cumle = "Türkçe ekler kelimenin sonuna art arda eklenir; evlerimizdekilerden bahsettik."
    print(f"\ncümle: {cumle!r} ({len(cumle.encode('utf-8'))} bayt)")
    for ad, k in (("kendi 1k", 768), ("kendi 4k", 3840), ("kendi 16k", 16128)):
        t = tok.kesik(k)
        ids = t.encode(cumle)
        print(f"  {ad:<10}: {len(ids):>2} token: {[t.sozluk[i].decode('utf-8', 'replace') for i in ids]}")
    ids = qw(cumle, add_special_tokens=False)["input_ids"]
    print(f"  {'Qwen2.5':<10}: {len(ids):>2} token: {[qw.decode([i]) for i in ids]}")
    for w in ("kitap", "evlerimizdekilerden", "çocukluğumuzun"):
        ids = qw(w, add_special_tokens=False)["input_ids"]
        print(f"  Qwen2.5 '{w}': {[qw.decode([i]) for i in ids]}")
    return sonuc, egri, qw


def a_derlem_boyutu(egitim, test):
    baslik("A5. Eğitim derlemi boyutu: 16 384 sözlük, aynı test metni")
    print(f"{'eğitim karakteri':>18}{'eğitim bayt/token':>20}{'test bayt/token':>18}{'fark':>8}{'test token':>12}")
    sat = []
    for oran in (0.25, 0.5, 1.0):
        parca = egitim[:int(len(egitim) * oran)]
        t = hizli_egit(parca, 16384)
        n_e, e = bayt_token(t, parca)
        n_t, bt = bayt_token(t, test)
        sat.append((len(parca), e, bt))
        print(f"{len(parca):>18,}{e:>20.3f}{bt:>18.3f}{e - bt:>8.3f}{n_t:>12,}   (öğrenilen birleşme {len(t.birlesmeler)})")
    return sat


def a_ciz(egri, sonuc):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    v = [e[0] for e in egri]
    ax[0].plot(v, [e[1] for e in egri], "o-", label="test (ayrılmış)")
    ax[0].plot(v, [e[2] for e in egri], "s--", label="eğitim")
    for ad, st in (("Qwen2.5 (152k)", "C3"), ("GPT-2 (50k)", "C2")):
        ax[0].axhline(sonuc[ad]["bt"], color=st, ls=":", label=f"{ad} (test)")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("sözlük boyutu (log)")
    ax[0].set_ylabel("bayt / token")
    ax[0].set_title("Kendi BPE'm: sözlük boyutu taraması")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    adlar = ["kendi BPE 1k", "kendi BPE 4k", "kendi BPE 16k", "GPT-2 (50k)", "Qwen2.5 (152k)"]
    ax[1].bar(range(5), [sonuc[a]["bt"] for a in adlar], color=["C0", "C0", "C0", "C2", "C3"])
    ax[1].set_xticks(range(5))
    ax[1].set_xticklabels(["1k", "4k", "16k", "GPT-2\n50k", "Qwen2.5\n152k"])
    ax[1].set_ylabel("bayt / token (test)")
    ax[1].set_title("Aynı Türkçe test metni")
    for i, a in enumerate(adlar):
        ax[1].text(i, sonuc[a]["bt"] + 0.03, f"{sonuc[a]['bt']:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(CIKTI / "0024_bpe_tarama.png", dpi=110)
    plt.close()


# ======================================================================
# Bölüm B: veri, QLoRA, değerlendirme
# ======================================================================
GUNLER = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
BIRLER = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
ONLAR = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
KONULAR = ["Film", "Yemek", "Otel", "Kargo", "Konser", "Kitap", "Servis", "Uygulama", "Ders", "Telefon", "Müze", "Kahve"]
OLUMLU = ["{K} harikaydı.", "{K} çok güzeldi.", "{K} tam beklediğim gibiydi.", "{K} için verdiğim paraya değdi.",
          "{K} sayesinde günüm güzel geçti.", "{K} kötü değildi, hatta çok iyiydi.", "{K} fena değildi.",
          "{K} bence mükemmeldi.", "{K} beni çok memnun etti."]
OLUMSUZ = ["{K} berbattı.", "{K} çok kötüydü.", "{K} için verdiğim yazık oldu.", "{K} beni hayal kırıklığına uğrattı.",
           "{K} hiç iyi değildi.", "{K} güzel değildi.", "{K} beklediğim gibi değildi.",
           "{K} tam bir zaman kaybıydı.", "{K} beni hiç memnun etmedi."]
ONEKLER = ["", "Bence ", "Açıkçası, ", "Dün denedim; "]


def yaziyla(n):
    if n == 0:
        return "sıfır"
    s = []
    y, k = divmod(n, 100)
    if y:
        s += ([BIRLER[y]] if y > 1 else []) + ["yüz"]
    o, b = divmod(k, 10)
    if o:
        s.append(ONLAR[o])
    if b:
        s.append(BIRLER[b])
    return " ".join(s)


def sayiya(yazi):
    """yaziyla'nın tersi; çözülemezse None."""
    toplam, gecerli = 0, True
    for t in yazi.split():
        if t == "sıfır":
            continue
        elif t == "yüz":
            toplam = (toplam if toplam else 1) * 100
        elif t in BIRLER[1:]:
            toplam += BIRLER.index(t)
        elif t in ONLAR[1:]:
            toplam += 10 * ONLAR.index(t)
        else:
            gecerli = False
    return toplam if gecerli and yazi.strip() else None


def veri_uret(egitim_metni):
    """Dört görev. Her görevde 80 test, 500 eğitim örneği; test girdileri eğitimde yoktur."""
    rng = random.Random(TOHUM)
    gorev = {}
    gorev["gün"] = [(f"Bugün {g}. {n} gün sonra hangi gün olur? Yalnızca günün adını yaz.", GUNLER[(i + n) % 7])
                    for i, g in enumerate(GUNLER) for n in range(1, 61)]
    duygu = []
    for on in ONEKLER:
        for K in KONULAR:
            for kal in OLUMLU + OLUMSUZ:
                cumle = on + kal.format(K=K if not on else K.lower())
                etiket = "olumlu" if kal in OLUMLU else "olumsuz"
                duygu.append((f"Şu yorumun duygusu olumlu mu olumsuz mu? Yorum: {cumle} Yalnızca 'olumlu' ya da 'olumsuz' yaz.", etiket))
    gorev["duygu"] = duygu
    sozcukler = Counter(re.findall(r"[a-zçğıöşü]{4,9}", tr_kucuk(egitim_metni)))
    liste = sorted(w for w, c in sozcukler.items() if c >= 3)
    rng.shuffle(liste)
    gorev["ters"] = [(f"'{w}' kelimesini harf harf tersten yaz. Yalnızca ters yazılmış kelimeyi yaz.", w[::-1]) for w in liste[:700]]
    gorev["sayı"] = [(f"{n} sayısını yazıyla yaz. Yalnızca yazıyı yaz.", yaziyla(n)) for n in range(1000)]
    egit, test = [], []
    for ad, hepsi in gorev.items():
        hepsi = list(hepsi)
        rng.shuffle(hepsi)
        test += [(ad, s, c) for s, c in hepsi[:80]]
        egit += [(ad, s, c) for s, c in hepsi[80:580]]
    rng.shuffle(egit)
    return gorev, egit, test


def sohbet(tok, soru, ornekler=()):
    mesaj = [{"role": "system", "content": SISTEM}]
    for s, c in ornekler:
        mesaj += [{"role": "user", "content": s}, {"role": "assistant", "content": c}]
    mesaj.append({"role": "user", "content": soru})
    return tok.apply_chat_template(mesaj, add_generation_prompt=True, tokenize=False)


def kodla_egit(tok, ornekler):
    """(girdi_ids, etiket_ids): istem token'larında etiket -100; yanıt + <|im_end|> öğrenilir."""
    cikti = []
    for ad, s, c in ornekler:
        p = tok(sohbet(tok, s), add_special_tokens=False)["input_ids"]
        a = tok(c + "<|im_end|>", add_special_tokens=False)["input_ids"]
        cikti.append((p + a, [-100] * len(p) + a))
    return cikti


def topla(tok, kodlu, idx):
    uz = max(len(kodlu[i][0]) for i in idx)
    ids = torch.full((len(idx), uz), tok.pad_token_id, dtype=torch.long)
    lab = torch.full((len(idx), uz), -100, dtype=torch.long)
    msk = torch.zeros((len(idx), uz), dtype=torch.long)
    for j, i in enumerate(idx):
        x, y = kodlu[i]
        ids[j, :len(x)] = torch.tensor(x)
        lab[j, :len(y)] = torch.tensor(y)
        msk[j, :len(x)] = 1
    return ids.to(AYGIT), lab.to(AYGIT), msk.to(AYGIT)


@torch.no_grad()
def nll_toplam(model, tok, kodlu, B=16):
    """Etiketli (yanıt) token'ların toplam negatif log olasılığı ve sayısı."""
    model.eval()
    top, say = 0.0, 0
    for i in range(0, len(kodlu), B):
        ids, lab, msk = topla(tok, kodlu, list(range(i, min(i + B, len(kodlu)))))
        lg = model(input_ids=ids, attention_mask=msk).logits[:, :-1].float()
        y = lab[:, 1:]
        l = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), ignore_index=-100, reduction="sum")
        top += l.item()
        say += int((y != -100).sum())
        del lg
    return top, say


def wiki_pencereleri(tok, test_metni, sayi=40, T=256):
    ids = tok(test_metni, add_special_tokens=False)["input_ids"]
    return [(ids[i * T:(i + 1) * T], ids[i * T:(i + 1) * T]) for i in range(sayi)]


@torch.no_grad()
def uret(model, tok, metinler, B=40, max_yeni=24):
    model.eval()
    tok.padding_side = "left"
    cikti = []
    for i in range(0, len(metinler), B):
        enc = tok(metinler[i:i + B], return_tensors="pt", padding=True, add_special_tokens=False).to(AYGIT)
        out = model.generate(**enc, max_new_tokens=max_yeni, do_sample=False, temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id)
        cikti += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return cikti


def norm(s):
    s = tr_kucuk(s.strip().split("\n")[0]) if s.strip() else ""
    return s.strip().strip("'\"“”‘’.").strip()


def lev(a, b):
    onceki = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        simdiki = [i]
        for j, y in enumerate(b, 1):
            simdiki.append(min(onceki[j] + 1, simdiki[-1] + 1, onceki[j - 1] + (x != y)))
        onceki = simdiki
    return onceki[-1]


def hata_sinifi(gorev, tahmin, hedef):
    p, h = norm(tahmin), norm(hedef)
    if not p or len(p) > 4 * max(len(h), 4) or "\n" in tahmin.strip():
        return "biçim dışı"
    if gorev == "gün":
        gl = [tr_kucuk(g) for g in GUNLER]
        if p not in gl:
            return "biçim dışı"
        return "bir gün kaymış" if (gl.index(p) - gl.index(h)) % 7 in (1, 6) else "başka gün"
    if gorev == "duygu":
        return "zıt etiket" if p in ("olumlu", "olumsuz") else "biçim dışı"
    if gorev == "sayı":
        v, vh = sayiya(p), sayiya(h)
        if v is None or v > 999:
            return "biçim dışı"
        fark = sum(a != b for a, b in zip(f"{v:03d}", f"{vh:03d}"))
        return "tek basamak yanlış" if fark == 1 else "birden çok basamak yanlış"
    if sorted(p) == sorted(h):
        return "harfler doğru, sıra yanlış"
    d = lev(p, h)
    return "1 harf hatası" if d == 1 else ("2-3 harf hatası" if d <= 3 else "uzak yanlış")


def skorla(test, tahminler):
    return np.array([norm(t) == norm(c) for (_, _, c), t in zip(test, tahminler)], float)


def tablo_yaz(ad, dogru, test):
    gor = [g for g, _, _ in test]
    s = f"{ad:<28}"
    for g in ("gün", "duygu", "ters", "sayı"):
        m = [i for i, x in enumerate(gor) if x == g]
        s += f" {g}: {dogru[m].mean():.3f}"
    k = int(dogru.sum())
    s += f" | toplam {wilson_str(k, len(dogru))}"
    print(s)


# ---------------------------------------------------------------- model yükleme
def yukle_nf4():
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(QWEN, quantization_config=cfg, dtype=torch.bfloat16, device_map={"": 0})


def yukle_bf16():
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.bfloat16, device_map={"": 0})


def temizle():
    gc.collect()
    torch.cuda.synchronize()
    ZIRVE[0] = max(ZIRVE[0], torch.cuda.max_memory_allocated() / 2**30)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def lora_formulu(cfg, r):
    """Katman başına r (d_giriş + d_çıkış) toplamı."""
    d, f, L = cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers
    kv = cfg.num_key_value_heads * (d // cfg.num_attention_heads)
    cift = [(d, d), (d, kv), (d, kv), (d, d), (d, f), (d, f), (f, d)]
    return L * r * sum(a + b for a, b in cift)


def yanit_kaybi(pm, ids, lab, msk):
    """HF kaybıyla aynı (yanıt token'larında ortalama çapraz entropi); lm_head yalnız yanıt konumlarında
    çalışır, bu yüzden (B x T x 151936) logit tensörü kurulmaz."""
    h = pm.base_model.model.model(input_ids=ids, attention_mask=msk).last_hidden_state[:, :-1]
    y = lab[:, 1:]
    m = y != -100
    lg = pm.base_model.model.lm_head(h[m]).float()
    return torch.nn.functional.cross_entropy(lg, y[m])


def egit_adaptor(r, tok, egit_kodlu, adim=300, B=16, lr=2e-4):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(TOHUM)
    model = yukle_nf4()
    yuk = model.get_memory_footprint() / 2**30
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, target_modules=HEDEFLER, task_type="CAUSAL_LM")
    pm = get_peft_model(model, cfg)
    params = [p for p in pm.parameters() if p.requires_grad]
    n_egit = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(TOHUM)                                         # her rütbede aynı sıra
    sira = np.concatenate([rng.permutation(len(egit_kodlu)) for _ in range(math.ceil(adim * B / len(egit_kodlu)))])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    kayip = []
    for s in range(adim):
        pm.train()
        ids, lab, msk = topla(tok, egit_kodlu, sira[s * B:(s + 1) * B].tolist())
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (s + 1) / 10)
        loss = yanit_kaybi(pm, ids, lab, msk)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.3)
        opt.step()
        opt.zero_grad(set_to_none=True)
        kayip.append(loss.item())
    torch.cuda.synchronize()
    ms = (time.time() - t0) / adim * 1000
    tepe = torch.cuda.max_memory_allocated() / 2**30
    return pm, dict(r=r, alpha=2 * r, n_egit=n_egit, yuk=yuk, tepe=tepe, ms=ms, kayip=kayip)


def sha(yol):
    h = hashlib.sha256()
    h.update(Path(yol).read_bytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- ana akış B
def bolum_b(wiki_test):
    import peft
    import transformers
    from transformers import AutoTokenizer
    baslik("B1. Veri: Türkçe talimat kümesi (kodda üretilir), eğitim ve test bölümü")
    egitim_metni = (VERI / "0001_trwiki.txt").read_text(encoding="utf-8")
    kes = int(len(egitim_metni) * 0.8)
    kes = egitim_metni.rfind("\n", 0, kes) + 1 or kes
    gorev, egit, test = veri_uret(egitim_metni[:kes])
    for ad, h in gorev.items():
        print(f"görev {ad:<6}: {len(h)} benzersiz girdi; eğitim {sum(g == ad for g, _, _ in egit)}, test {sum(g == ad for g, _, _ in test)}")
    kontrol("test girdileri eğitimde yok", not ({s for _, s, _ in test} & {s for _, s, _ in egit}))
    kontrol("yaziyla/sayiya gidiş-dönüş (0-999)", all(sayiya(yaziyla(n)) == n for n in range(1000)))
    for ad in ("gün", "duygu", "ters", "sayı"):
        g, s, c = next(x for x in egit if x[0] == ad)
        print(f"örnek [{ad}]: {s} -> {c}")
    veri_ozeti = hashlib.sha256(json.dumps(egit + test, ensure_ascii=False).encode()).hexdigest()[:16]
    print(f"veri karması (eğitim+test, sha256 ilk 16): {veri_ozeti}")

    tok = AutoTokenizer.from_pretrained(QWEN)
    sablon_ornek = sohbet(tok, "SORU")
    print("sohbet şablonu (istem):", repr(sablon_ornek))
    egit_k = kodla_egit(tok, egit)
    test_k = kodla_egit(tok, test)
    uz = [len(x[0]) for x in egit_k]
    ans_tok = [sum(y != -100 for y in x[1]) for x in egit_k]
    print(f"eğitim dizisi uzunluğu (Qwen token): ortalama {np.mean(uz):.1f}, en çok {max(uz)}; yanıt token'ı ortalama {np.mean(ans_tok):.1f}")
    for ad in ("gün", "duygu", "ters", "sayı"):
        m = [i for i, x in enumerate(egit) if x[0] == ad]
        print(f"  {ad:<6}: yanıt token'ı ortalama {np.mean([ans_tok[i] for i in m]):.2f}")
    # eğitim kümesi, kendi BPE'm ve Qwen: bayt/token (tek metin)
    tum = " ".join(s + " " + c for _, s, c in egit)
    print(f"talimat kümesi metni: {len(tum.encode()):,} bayt, Qwen bayt/token {bayt_token(tok, tum)[1]:.3f}")

    baslik("B2. Taban model: bellek ve sıfır/üç örnekli değerlendirme")
    bf = yukle_bf16()
    cfg_m = bf.config
    n_param = sum(p.numel() for p in bf.parameters())
    bf_gib = bf.get_memory_footprint() / 2**30
    print(f"bf16 yükleme: {bf_gib:.3f} GiB; parametre {n_param:,}")
    wiki = wiki_pencereleri(tok, wiki_test)
    top, say = nll_toplam(bf, tok, wiki, B=8)
    ppl_bf16 = math.exp(top / say)
    print(f"bf16 taban, ayrılmış Vikipedi {len(wiki)}x256 token: perplexity {ppl_bf16:.3f}")
    top, say = nll_toplam(bf, tok, test_k)
    ans_bf16 = math.exp(top / say)
    print(f"bf16 taban, test yanıtı perplexity {ans_bf16:.3f} ({say} token)")
    del bf
    temizle()
    model = yukle_nf4()
    print(f"NF4 + çift nicemleme yükleme: {model.get_memory_footprint() / 2**30:.3f} GiB (bf16'nın {model.get_memory_footprint() / 2**30 / bf_gib:.3f} katı)")
    nf4_gib = model.get_memory_footprint() / 2**30
    d, f, L = cfg_m.hidden_size, cfg_m.intermediate_size, cfg_m.num_hidden_layers
    kv = cfg_m.num_key_value_heads * (d // cfg_m.num_attention_heads)
    gom = cfg_m.vocab_size * d
    dog = L * (2 * d * d + 2 * d * kv + 3 * d * f)
    kucuk = (2 * L + 1) * d + L * (d + 2 * kv)
    print(f"bellek bütçesi: gömme (bağlı lm_head) {gom:,} x 2 bayt; nicemlenen doğrusal ağırlık {dog:,} x 0,5 bayt; norm+bias {kucuk:,} x 2 bayt")
    beklenen = (2 * gom + dog / 2 + 2 * kucuk) / 2**30
    print(f"  beklenen {beklenen:.4f} GiB, ölçülen (get_memory_footprint) {nf4_gib:.4f} GiB; nicemleme sabitleri ek olarak {dog * (8 / 64 + 32 / (64 * 256)) / 8 / 2**20:.2f} MiB (0,127 bit/parametre) ve ölçüme girmez")
    kontrol("NF4 bellek ölçümü = 4-bit paketli ağırlık + bf16 gömme + norm/bias", abs(beklenen - nf4_gib) < 0.001)
    sonuc = {}
    top, say = nll_toplam(model, tok, wiki, B=8)
    ppl_nf4 = math.exp(top / say)
    print(f"NF4 taban, ayrılmış Vikipedi perplexity {ppl_nf4:.3f}")
    top, say = nll_toplam(model, tok, test_k)
    ans_nf4 = math.exp(top / say)
    print(f"NF4 taban, test yanıtı perplexity {ans_nf4:.3f}")
    ornek3 = {g: [(s, c) for gg, s, c in egit if gg == g][:3] for g in ("gün", "duygu", "ters", "sayı")}
    t0 = time.time()
    t0_pred = uret(model, tok, [sohbet(tok, s) for g, s, c in test])
    t3_pred = uret(model, tok, [sohbet(tok, s, ornek3[g]) for g, s, c in test])
    print(f"taban üretimi (sıfır ve üç örnek) {time.time() - t0:.0f} sn")
    sonuc["taban sıfır örnek"] = dict(dogru=skorla(test, t0_pred), tahmin=t0_pred)
    sonuc["taban üç örnek"] = dict(dogru=skorla(test, t3_pred), tahmin=t3_pred)
    print("\ntam eşleşme (görev: doğruluk) ve toplam Wilson aralığı:")
    print("rastgele tahmin tabanı: gün 1/7 = 0.1429, duygu 1/2 = 0.5000, ters ve sayı ~0")
    for ad in ("taban sıfır örnek", "taban üç örnek"):
        tablo_yaz(ad, sonuc[ad]["dogru"], test)
    for g in ("gün", "duygu", "ters", "sayı"):
        i = next(i for i, x in enumerate(test) if x[0] == g)
        print(f"  taban sıfır örnek [{g}] hedef {test[i][2]!r} üretim {t0_pred[i]!r}")
    uzun = np.mean([len(x.strip()) > 3 * max(len(c), 4) or "\n" in x.strip() for x, (_, _, c) in zip(t0_pred, test)])
    print(f"taban sıfır örnek: biçim dışı (çok uzun ya da çok satırlı) oranı {uzun:.3f}")
    del model
    temizle()

    baslik("B3. QLoRA eğitimi: NF4 + çift nicemleme, bf16 hesap, LoRA her doğrusal katmanda; r = 8, 16, 64")
    ADIM, BATCH, LR = 240, 16, 2e-4
    print(f"adım {ADIM}, batch {BATCH} ({ADIM * BATCH / len(egit_k):.2f} epoch), lr {LR} (10 adım ısınma, sonra sabit), AdamW, grad kırpma 0.3, alpha = 2r (ölçek s = 2), dropout 0.05, tohum {TOHUM}")
    adapt = {}
    for r in (8, 16, 64):
        pm, bilgi = egit_adaptor(r, tok, egit_k, ADIM, BATCH, LR)
        formul = lora_formulu(cfg_m, r)
        kontrol(f"r={r}: eğitilebilir parametre = r x 549 888 (formül)", bilgi["n_egit"] == formul == r * 549_888, f"{bilgi['n_egit']:,}")
        kb = bilgi["kayip"]
        print(f"      eğitilebilir durum: ağırlık fp32 + gradyan fp32 + Adam (2 x fp32) = 16 bayt x {bilgi['n_egit']:,} = {16 * bilgi['n_egit'] / 2**20:.0f} MiB")
        print(f"r={r:>2}: yüklü bellek {bilgi['yuk']:.3f} GiB, eğitim tepe bellek {bilgi['tepe']:.2f} GiB, adım {bilgi['ms']:.0f} ms, kayıp ilk10 {np.mean(kb[:10]):.3f} -> son10 {np.mean(kb[-10:]):.3f}")
        yol = VERI / f"0024_adaptor_r{r}"
        pm.save_pretrained(yol)
        bilgi["sha"] = sha(yol / "adapter_model.safetensors")
        bilgi["boyut_mb"] = (yol / "adapter_model.safetensors").stat().st_size / 2**20
        top, say = nll_toplam(pm, tok, test_k)
        bilgi["ans_ppl"] = math.exp(top / say)
        top, say = nll_toplam(pm, tok, wiki, B=8)
        bilgi["wiki_ppl"] = math.exp(top / say)
        tahmin = uret(pm, tok, [sohbet(tok, s) for g, s, c in test])
        sonuc[f"QLoRA r={r}"] = dict(dogru=skorla(test, tahmin), tahmin=tahmin)
        tablo_yaz(f"QLoRA r={r}", sonuc[f"QLoRA r={r}"]["dogru"], test)
        print(f"      test yanıtı perplexity {bilgi['ans_ppl']:.3f}; Vikipedi perplexity {bilgi['wiki_ppl']:.3f}; adaptör dosyası {bilgi['boyut_mb']:.1f} MiB, sha256 {bilgi['sha']}")
        adapt[r] = bilgi
        del pm
        temizle()

    baslik("B4. Değerlendirme tablosu: tam eşleşme, Wilson %95, eşli fark, perplexity")
    print(f"test: 4 görev x 80 = {len(test)} örnek. EM = normalleştirilmiş tam eşleşme (küçük harf, tırnak ve son nokta atılır, ilk satır).")
    print(f"{'sistem':<20}{'EM':>8}{'Wilson %95':>20}{'yanıt PPL':>11}{'Vikipedi PPL':>14}")
    ppl_tab = {"taban sıfır örnek": (ans_nf4, ppl_nf4), "taban üç örnek": (None, ppl_nf4)}
    for r in (8, 16, 64):
        ppl_tab[f"QLoRA r={r}"] = (adapt[r]["ans_ppl"], adapt[r]["wiki_ppl"])
    for ad in sonuc:
        d = sonuc[ad]["dogru"]
        a, b = ist.wilson(int(d.sum()), len(d))
        pa, pw = ppl_tab[ad]
        print(f"{ad:<20}{d.mean():>8.4f}{f'[{a:.4f}, {b:.4f}]':>20}{(f'{pa:.3f}' if pa else '-'):>11}{pw:>14.3f}")
    print(f"(bf16 taban: yanıt PPL {ans_bf16:.3f}, Vikipedi PPL {ppl_bf16:.3f}; NF4 taban: {ans_nf4:.3f} ve {ppl_nf4:.3f})")
    print("\nGörev düzeyinde Wilson aralığı (n = 80):")
    gor = np.array([g for g, _, _ in test])
    for ad in sonuc:
        s = f"{ad:<20}"
        for g in ("gün", "duygu", "ters", "sayı"):
            d = sonuc[ad]["dogru"][gor == g]
            s += f" {g} {wilson_str(int(d.sum()), len(d))}"
        print(s)

    print("\nEşli karşılaştırma (aynı 320 soru): fark = A - B")
    def esli(a, b):
        da, db = sonuc[a]["dogru"], sonuc[b]["dogru"]
        n10, n01 = int(((da == 1) & (db == 0)).sum()), int(((da == 0) & (db == 1)).sum())
        fark, (lo, hi) = ist.eslesmis_bootstrap(da, db, B=10000, seed=0)
        se = ist.se_fark_eslesmis(da, db)
        print(f"  {a} - {b}: fark {da.mean() - db.mean():+.4f}, n10 = {n10}, n01 = {n01}, eşli SE {se:.4f}, bootstrap %95 [{lo:+.4f}, {hi:+.4f}]")
    esli("QLoRA r=16", "taban üç örnek")
    esli("QLoRA r=16", "taban sıfır örnek")
    esli("QLoRA r=8", "QLoRA r=64")
    esli("QLoRA r=16", "QLoRA r=64")
    esli("QLoRA r=8", "QLoRA r=16")
    print(f"güç: bu 320 soruda eşli fark SE'si yaklaşık 0,02-0,03; ±0,05'ten küçük rütbe farkları ayırt edilemez (Ders 0023, Bölüm 8)")

    baslik("B5. Hata sınıflandırması (görev düzeyinde): taban üç örnek ve QLoRA r=16")
    for ad in ("taban üç örnek", "QLoRA r=16"):
        yanlis = [(g, s, c, t) for (g, s, c), t, d in zip(test, sonuc[ad]["tahmin"], sonuc[ad]["dogru"]) if d == 0]
        print(f"\n{ad}: {len(yanlis)} yanlış / {len(test)}")
        sayim = Counter((g, hata_sinifi(g, t, c)) for g, s, c, t in yanlis)
        for (g, k), v in sorted(sayim.items()):
            print(f"  {g:<6} {k:<28}{v:>4}")
        goster = {}
        for g, s, c, t in yanlis:
            if goster.get(g, 0) < 2:
                goster[g] = goster.get(g, 0) + 1
                print(f"  örnek [{g}] hedef {c!r}, üretim {t!r} -> {hata_sinifi(g, t, c)}")

    baslik("B6. Adaptörü kaydet, yeniden yükle, birleştir (r = 16)")
    from peft import PeftModel
    yol = VERI / "0024_adaptor_r16"
    model = yukle_nf4()
    pm = PeftModel.from_pretrained(model, yol)
    tahmin = uret(pm, tok, [sohbet(tok, s) for g, s, c in test])
    ayni = sum(a == b for a, b in zip(tahmin, sonuc["QLoRA r=16"]["tahmin"]))
    print(f"adaptör diskten yeniden yüklendi (NF4 taban): {ayni}/{len(test)} üretim önceki çalıştırmayla aynı")
    del pm, model
    temizle()
    bf = yukle_bf16()
    pm = PeftModel.from_pretrained(bf, yol)
    birlesik = pm.merge_and_unload()
    yol_b = VERI / "0024_birlesik_r16"
    birlesik.save_pretrained(yol_b)
    tok.save_pretrained(yol_b)
    boyut = sum(f.stat().st_size for f in yol_b.glob("*.safetensors")) / 2**20
    print(f"birleşik bf16 model kaydedildi: {boyut:.0f} MiB (adaptör {adapt[16]['boyut_mb']:.1f} MiB)")
    tb = uret(birlesik, tok, [sohbet(tok, s) for g, s, c in test])
    sonuc["birleşik bf16 r=16"] = dict(dogru=skorla(test, tb), tahmin=tb)
    tablo_yaz("birleşik bf16 (r=16)", sonuc["birleşik bf16 r=16"]["dogru"], test)
    top, say = nll_toplam(birlesik, tok, test_k)
    birlesik_ppl = math.exp(top / say)
    top, say = nll_toplam(birlesik, tok, wiki, B=8)
    birlesik_wiki = math.exp(top / say)
    print(f"birleşik: yanıt PPL {birlesik_ppl:.3f}, Vikipedi PPL {birlesik_wiki:.3f} (NF4 üstünde adaptör: {adapt[16]['ans_ppl']:.3f} ve {adapt[16]['wiki_ppl']:.3f})")
    ayni_b = sum(norm(a) == norm(b) for a, b in zip(tb, sonuc["QLoRA r=16"]["tahmin"]))
    print(f"birleşik model ile NF4+adaptör çıktısı aynı: {ayni_b}/{len(test)}")
    da, db = sonuc["birleşik bf16 r=16"]["dogru"], sonuc["QLoRA r=16"]["dogru"]
    print(f"EM farkı (birleşik - NF4+adaptör) {da.mean() - db.mean():+.4f}; n10 = {int(((da == 1) & (db == 0)).sum())}, n01 = {int(((da == 0) & (db == 1)).sum())}")
    del birlesik, pm, bf
    temizle()

    baslik("B7. Yeniden üretilebilirlik kaydı")
    import bitsandbytes
    hf_ham = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct" / "refs" / "main"
    rev = hf_ham.read_text().strip() if hf_ham.exists() else "bilinmiyor"
    kayit = dict(
        ders=24, model=QWEN, model_revizyon=rev, tohum=TOHUM,
        surum=dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
                   peft=peft.__version__, bitsandbytes=bitsandbytes.__version__, numpy=np.__version__,
                   gpu=torch.cuda.get_device_name(0)),
        nicemleme=dict(tur="nf4", cift_nicemleme=True, hesap="bfloat16", blok=64),
        lora=dict(rutbeler=[8, 16, 64], alpha="2r", dropout=0.05, hedef=HEDEFLER),
        egitim=dict(adim=ADIM, batch=BATCH, lr=LR, isinma=10, optimizer="AdamW", grad_kirpma=0.3),
        veri=dict(egitim=len(egit), test=len(test), karma=veri_ozeti),
        adaptor={f"r{r}": dict(sha256_ilk16=adapt[r]["sha"], egitilebilir=adapt[r]["n_egit"], tepe_gib=round(adapt[r]["tepe"], 3)) for r in adapt},
        sonuc={ad: dict(em=float(v["dogru"].mean()), n=int(len(v["dogru"]))) for ad, v in sonuc.items()},
    )
    (CIKTI / "0024_kayit.json").write_text(json.dumps(kayit, ensure_ascii=False, indent=1), encoding="utf-8")
    for k in ("model", "model_revizyon", "tohum", "surum", "nicemleme", "egitim", "veri"):
        print(f"{k}: {kayit[k]}")
    print("kayıt dosyası: cikti/0024_kayit.json")
    return sonuc, adapt, test, dict(ans_nf4=ans_nf4, ppl_nf4=ppl_nf4)


def b_ciz(sonuc, adapt, test):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    adlar = ["taban sıfır örnek", "taban üç örnek", "QLoRA r=8", "QLoRA r=16", "QLoRA r=64", "birleşik bf16 r=16"]
    for i, a in enumerate(adlar):
        d = sonuc[a]["dogru"]
        lo, hi = ist.wilson(int(d.sum()), len(d))
        ax[0].bar(i, d.mean(), color="C0" if "taban" in a else "C1", yerr=[[d.mean() - lo], [hi - d.mean()]], capsize=4)
        ax[0].text(i, hi + 0.02, f"{d.mean():.2f}", ha="center", fontsize=9)
    ax[0].set_xticks(range(len(adlar)))
    ax[0].set_xticklabels(["taban\n0 örnek", "taban\n3 örnek", "r=8", "r=16", "r=64", "birleşik\nr=16"], fontsize=8)
    ax[0].set_ylim(0, 1.1)
    ax[0].set_ylabel("tam eşleşme (320 soru)")
    ax[0].set_title("Test: doğruluk ve %95 Wilson aralığı")
    ax[0].grid(alpha=0.3, axis="y")
    for r in (8, 16, 64):
        k = np.array(adapt[r]["kayip"])
        k = np.convolve(k, np.ones(10) / 10, mode="valid")
        ax[1].plot(range(10, len(k) + 10), k, label=f"r={r}")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("adım")
    ax[1].set_ylabel("eğitim kaybı (10 adım ortalaması)")
    ax[1].set_title("QLoRA eğitim kaybı")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(CIKTI / "0024_qlora_sonuc.png", dpi=110)
    plt.close()


def main():
    random.seed(TOHUM)
    np.random.seed(TOHUM)
    print(f"Python {platform.python_version()}, numpy {np.__version__}")
    egitim = test = None
    if "A" in TUR:
        a_elle_ornek()
        egitim, test = a_veri()
        tok, kayit = a_egitim(egitim, test)
        sonuc, egri, qw = a_tarama(tok, egitim, test)
        a_ciz(egri, sonuc)
        a_derlem_boyutu(egitim, test)
    if "B" in TUR:
        import transformers
        import peft
        import bitsandbytes
        torch.manual_seed(TOHUM)
        print(f"torch {torch.__version__}, transformers {transformers.__version__}, peft {peft.__version__}, bitsandbytes {bitsandbytes.__version__}, GPU {torch.cuda.get_device_name(0)}")
        metin = (VERI / "0001_trwiki.txt").read_text(encoding="utf-8")
        kes = int(len(metin) * 0.8)
        kes = metin.rfind("\n", 0, kes) + 1 or kes
        sonuc_b, adapt, test_b, ppl = bolum_b(metin[kes:])
        b_ciz(sonuc_b, adapt, test_b)
        temizle()
        print(f"\ntepe GPU belleği (süreç, ayrılan): {ZIRVE[0]:.2f} GiB")
        kontrol("tepe bellek 6 GiB altında", ZIRVE[0] < 6)


if __name__ == "__main__":
    main()
