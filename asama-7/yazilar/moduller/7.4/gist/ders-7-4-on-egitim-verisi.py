"""Ders 0009 — Ön eğitim verisi ve veri hattı.

Çalıştırma (depo kökünden, GPU kapısıyla):
    python araclar\\gpu_calistir.py asama-7\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-7\\kod\\0009_veri_hatti.py > asama-7\\kod\\cikti\\0009_cikti.txt
Tohum sabit; tek çalıştırma 10 dakikadan kısa. Çıktı: kod/cikti/0009_cikti.txt, 0009_*.png, 0009_parca/ (token'lanmış parçalar).
Ders 0008'in GPT'sini ve Ders 0002'nin BPE'sini içe aktarır; Ders 0004'ten belge sınırı maskesini alır.
"""
import ast
import hashlib
import html
import itertools
import json
import math
import platform
import re
import shutil
import sys
import time
import zlib
from collections import Counter, defaultdict
from html.parser import HTMLParser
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
VERI = KOD.parent / "veri"
PARCA = CIKTI / "0009_parca"
sys.path.insert(0, str(KOD))
g = import_module("0008_gpt")                         # Ders 0008: GPT, optimizer, öğrenme oranı çizelgesi
baslik, esit, esik = g.baslik, g.esit, g.esik
AYGIT = g.AYGIT
T = g.T_BAGLAM                                        # 256
EOS = 1024                                            # Ders 0002 sözlüğündeki <|endoftext|>
CFG = dict(g.CFG, V=1025)                             # 0008'in modeli + EOS satırı: yalnız V değişir
SONUC = {}                                            # grafikler için ölçümler


def belge_maske_yukle():
    """Ders 0004 dosyası bir betiktir; yalnız iki maske fonksiyonunun kaynağı alınır."""
    kaynak = (KOD / "0004_cok_basli_dikkat.py").read_text(encoding="utf-8")
    dugumler = [d for d in ast.parse(kaynak).body
                if isinstance(d, ast.FunctionDef) and d.name in ("nedensel_maske", "belge_maske")]
    ns = {"torch": torch}
    exec(compile(ast.Module(dugumler, []), "0004", "exec"), ns)
    return ns["nedensel_maske"], ns["belge_maske"]


def goreli(a, b):
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)) / np.linalg.norm(np.asarray(b, float)))


def kelimeler(s):
    """Küçük harf, noktalamasız sözcükler (GPT-3 Ek C'deki 'gram' tanımı gibi)."""
    return re.findall(r"\w+", s.lower())


# ================================================================ 1. elle örnek
def bolum_elle():
    baslik("1. Elle örnek: MinHash, LSH ve süzgeç ölçütleri")
    metin = "bir iki üç dört beş altı yedi"
    w = kelimeler(metin)
    sing = [" ".join(w[i:i + 5]) for i in range(len(w) - 4)]
    print("5-gram'lar:", sing)
    A, B = {0, 2, 3}, {2, 3, 5}
    J = len(A & B) / len(A | B)
    print(f"A = {sorted(A)}, B = {sorted(B)}: |A kesişim B| = {len(A & B)}, |A birleşim B| = {len(A | B)}, J = {J:.4f}")
    esit_say = 0
    for p in itertools.permutations(range(6)):                    # p[x] = x'in rütbesi
        esit_say += min(p[x] for x in A) == min(p[x] for x in B)
    print(f"720 permütasyonun hepsinde min-hash eşit mi: {esit_say}/720 = {esit_say / 720:.4f}")
    esit("tam sayım: eşit sayısı", esit_say, 360)
    perms = [(3, 0, 5, 1, 4, 2), (1, 4, 0, 5, 2, 3), (5, 2, 1, 0, 3, 4), (2, 5, 3, 4, 0, 1)]
    for i, p in enumerate(perms, 1):
        ha, hb = min(p[x] for x in A), min(p[x] for x in B)
        print(f"permütasyon {i}: rütbeler {p}  h(A) = {ha}  h(B) = {hb}  eşit: {ha == hb}")
    imza_a = [min(p[x] for x in A) for p in perms]
    imza_b = [min(p[x] for x in B) for p in perms]
    print(f"imza A = {imza_a}, imza B = {imza_b}; eşit oranı = {np.mean(np.array(imza_a) == np.array(imza_b)):.2f} (4 tahmin, J = 0,50)")
    b, r, s = 2, 2, 0.5
    print(f"LSH b={b} bant, r={r} satır, s={s}: P = 1 - (1 - s^r)^b = {1 - (1 - s ** r) ** b:.4f}")
    satirlar = ["Kedi uyudu.", "Kedi uyudu.", "x y z", "Bugün hava güzel mi?"]
    kisa = np.mean([len(s) < 30 for s in satirlar])
    dup_say = Counter(satirlar)
    dup_kar = sum(len(s) * c for s, c in dup_say.items() if c > 1) / sum(len(s) for s in satirlar)
    noktalama = np.mean([s.endswith((".", "!", "?")) for s in satirlar])
    print(f"4 satırlı belge: noktalamayla biten {noktalama:.2f}; yinelenen satırdaki karakter oranı {dup_kar:.4f}; 30 karakterden kısa satır {kisa:.2f}")


# ================================================================ 2. sentetik tarama
BOILER_NAV = ["Ana sayfa", "Hakkımızda", "İletişim", "Giriş yap", "Üye ol", "Sepetim", "Kategoriler", "Yardım"]
ALAN_ADLARI = ["haber-gunlugu.example", "bilgi-agi.example", "okuma-kosesi.example", "sozluk-sayfasi.example",
               "tarih-notlari.example", "sahne-arsivi.example"]
KARA_LISTE = {"kumar-bahis.example", "yetiskin-icerik.example"}


def sozluk_kur(tr, en):
    sozc = lambda m, n: [w for w, _ in Counter(re.findall(r"[^\W\d_]{3,}", m.lower())).most_common(n)]  # noqa: E731
    return {"tr": sozc(tr, 3000), "en": sozc(en, 3000)}


def tc_kimlik_uret(rng):
    d = [int(rng.integers(1, 10))] + [int(x) for x in rng.integers(0, 10, 8)]
    d10 = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    d.append(d10)
    d.append(sum(d) % 10)
    return "".join(map(str, d))


def tc_gecerli(s):
    d = [int(c) for c in s]
    if len(d) != 11 or d[0] == 0:
        return False
    return d[9] == ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10 and d[10] == sum(d[:10]) % 10


def pii_satiri(rng, dil):
    ad = ["ayse.demir", "mehmet.kaya", "j.smith", "elif_yilmaz"][int(rng.integers(4))]
    eposta = f"{ad}@{['ornek.com', 'posta.example', 'firma.org'][int(rng.integers(3))]}"
    tel = f"0{int(rng.integers(530, 560))} {int(rng.integers(100, 999))} {int(rng.integers(10, 99))} {int(rng.integers(10, 99))}"
    tc = tc_kimlik_uret(rng)
    ip = ".".join(str(int(x)) for x in rng.integers(1, 255, 4))
    turler = {"eposta": eposta, "telefon": tel, "tckn": tc, "ip": ip}
    s = (f"Bize yazın: {eposta}, ya da {tel} numarasını arayın. Kimlik no {tc}, sunucu adresi {ip}." if dil == "tr"
         else f"Write to {eposta} or call {tel}. ID {tc}, server {ip}.")
    return s, turler


def gurultu_uret(tur, dil, sozluk, rng):
    v = sozluk[dil]
    kel = lambda n: [v[int(i)] for i in rng.integers(0, len(v), n)]  # noqa: E731
    if tur == "anahtar_yigini":                              # noktalamasız anahtar sözcük satırları
        return [" ".join(kel(8)) for _ in range(int(rng.integers(8, 20)))]
    if tur == "sembol":                                      # sembol çorbası
        s = ["#" * 3 + " " + " ".join(kel(2)) + " ... ### ---", "|||| *** ~~~ >>> ###", " ".join(kel(3)) + " ... ... ###"]
        return [s[int(rng.integers(3))] for _ in range(int(rng.integers(30, 50)))]
    if tur == "tekrar":                                      # aynı cümle defalarca
        c = " ".join(kel(6)).capitalize() + "."
        return [c] * int(rng.integers(12, 30))
    if tur == "kisa":                                        # çok kısa parça
        return [" ".join(kel(int(rng.integers(3, 9)))) + "."]
    if tur == "kod":                                         # betik artığı
        return ["function(){ var x = {a: 1, b: [" + ", ".join(kel(3)) + "]}; return x; }" for _ in range(int(rng.integers(10, 20)))]
    if tur == "lorem":
        return ["Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore."] * int(rng.integers(8, 15))
    # kelime salatası: noktalaması düzgün ama anlamsız cümleler (sezgisel süzgeçten geçer)
    return [" ".join(kel(int(rng.integers(9, 15)))).capitalize() + "." for _ in range(int(rng.integers(10, 20)))]


def kenar_ekle(satir_bolumleri, rng, dil):
    """Tek sayfa HTML: gezinme, çerez, betik, yan kutu, altbilgi + makale gövdesi."""
    gezin = "".join(f'<a href="/s{i}">{BOILER_NAV[i]}</a> ' for i in rng.permutation(len(BOILER_NAV))[:6])
    yan = "".join(f'<li><a href="/y{i}">Popüler yazı {int(rng.integers(100, 999))}</a></li>' for i in range(5))
    gov = "".join("<section>" + "".join(f"<p>{html.escape(s)}</p>" for s in b) + "</section>" for b in satir_bolumleri)
    return ('<html><head><title>Sayfa</title><script>window.dataLayer=window.dataLayer||[];function gtag(){}</script>'
            '<style>p{margin:0}</style></head><body>'
            f'<header><nav>{gezin}</nav></header><div class="cookie">Bu site çerez kullanır. Kabul et</div>'
            f'<article>{gov}</article><aside><h3>Popüler yazılar</h3><ul>{yan}</ul></aside>'
            '<footer>© 2024 Tüm hakları saklıdır. Gizlilik politikası · Çerez politikası</footer></body></html>')


def derlem_kur(tr, en_egitim, rng, sozluk):
    """Gerçek metinden (Türkçe Vikipedi, TinyShakespeare eğitim kısmı) sentetik bir tarama kurar; her belgenin türü bilinir."""
    belgeler = []

    def ekle(tur, bolumler, dil, kaynak=None, q=None, pii=None):
        kara = rng.random() < 0.04
        alan = sorted(KARA_LISTE)[int(rng.integers(2))] if kara else ALAN_ADLARI[int(rng.integers(len(ALAN_ADLARI)))]
        belgeler.append(dict(no=len(belgeler), tur=tur, dil=dil, bolumler=bolumler, kaynak=kaynak, q=q, pii=pii or {},
                             url=f"https://{alan}/{len(belgeler)}", kara=kara))

    tr_satir = [l.strip() for l in tr.split("\n") if len(l.strip()) >= 200]
    for i in range(0, len(tr_satir) - 2, 3):
        ekle("iyi_tr", [tr_satir[i:i + 3]], "tr")
    konusmalar = [k for k in en_egitim.split("\n\n") if k.strip()]
    for i in range(0, len(konusmalar), 8):
        ekle("iyi_en", [[l.strip() for l in k.split("\n") if l.strip()] for k in konusmalar[i:i + 8]], "en")
    iyi = [b["no"] for b in belgeler]
    for no in rng.choice(iyi, size=len(iyi) // 12, replace=False):          # kişisel veri yerleştir
        b = belgeler[int(no)]
        satir, turler = pii_satiri(rng, b["dil"])
        b["bolumler"] = b["bolumler"][:1] + [[satir]] + b["bolumler"][1:]
        b["pii"] = turler
    for tur in ["anahtar_yigini", "sembol", "tekrar", "kisa", "kod", "lorem", "kelime_salatasi"]:
        for k in range(40):
            dil = "tr" if k % 2 else "en"
            ekle("gurultu_" + tur, [gurultu_uret(tur, dil, sozluk, rng)], dil)
    for no in rng.choice(iyi, size=100, replace=False):                     # tam kopya
        b = belgeler[int(no)]
        ekle("tam_kopya", [list(x) for x in b["bolumler"]], b["dil"], kaynak=b["no"], pii=b["pii"])
    for no in rng.choice(iyi, size=160, replace=False):                     # yakın kopya: her sözcük q olasılıkla değişir
        b = belgeler[int(no)]
        q = float(rng.uniform(0.01, 0.30))
        v = sozluk[b["dil"]]
        yeni = []
        for bol in b["bolumler"]:
            yeni.append([" ".join(v[int(rng.integers(len(v)))] if rng.random() < q else t for t in s.split(" ")) for s in bol])
        ekle("yakin_kopya", yeni, b["dil"], kaynak=b["no"], q=q)
    for b in belgeler:
        b["html"] = kenar_ekle(b["bolumler"], rng, b["dil"])
        b["gercek"] = "\n".join(s.strip() for bol in b["bolumler"] for s in bol)
        b["gercek_satirlar"] = {s.strip() for bol in b["bolumler"] for s in bol}
    return belgeler


# ================================================================ 3. metin çıkarma
BLOK = {"p", "div", "li", "h1", "h2", "h3", "section", "article", "nav", "aside", "footer", "header", "ul"}
BOS_ETIKET = {"br", "meta", "link", "img", "hr", "input"}


class Cikar(HTMLParser):
    """Sayfadan metin çıkarır. mod='ham': yalnız betik/stil atılır (WET benzeri).
    mod='yogun': gezinme/altbilgi/yan kutu/çerez bloklarını ve bağlantı yoğunluğu >= 0,5 olan blokları atar."""

    def __init__(self, mod):
        super().__init__(convert_charrefs=True)
        self.mod, self.yigin, self.atla = mod, [], 0
        self.tampon, self.baglanti, self.satirlar = [], 0, []

    def handle_starttag(self, tag, attrs):
        if tag in BOS_ETIKET:
            return
        sinif = dict(attrs).get("class", "") or ""
        self.yigin.append((tag, "cookie" in sinif))
        if tag in ("script", "style", "title"):
            self.atla += 1

    def handle_data(self, d):
        if self.atla or not d.strip():
            return
        self.tampon.append(d.strip())
        if any(t == "a" for t, _ in self.yigin):
            self.baglanti += len(d.strip())

    def flush(self):
        satir = " ".join(self.tampon).strip()
        atilsin = False
        if self.mod == "yogun":
            atilsin = any(t in ("nav", "footer", "aside", "header") or c for t, c in self.yigin)
            atilsin = atilsin or (satir and self.baglanti / len(satir) >= 0.5)
        if satir and not atilsin:
            self.satirlar.append(satir)
        self.tampon, self.baglanti = [], 0

    def handle_endtag(self, tag):
        if tag in BOS_ETIKET or not any(t == tag for t, _ in self.yigin):
            return
        if tag in BLOK:
            self.flush()
        if tag == "section" and self.satirlar and self.satirlar[-1] != "" and not any(t in ("nav", "footer", "aside") for t, _ in self.yigin[:-1]):
            self.satirlar.append("")
        while self.yigin:
            t, _ = self.yigin.pop()
            if t in ("script", "style", "title"):
                self.atla -= 1
            if t == tag:
                break


def cikar(h, mod):
    p = Cikar(mod)
    p.feed(h)
    p.close()
    return "\n".join(p.satirlar).strip()


def bolum_cikarma(belgeler):
    baslik("3. HTML'den metin çıkarma: ham (WET benzeri) ve yoğunluk tabanlı")
    olcum = {}
    for mod in ("ham", "yogun"):
        dogru = yanlis = toplam_gercek = bulunan_gercek = 0
        for b in belgeler:
            ex = [s for s in cikar(b["html"], mod).split("\n") if s]
            b["metin_" + mod] = cikar(b["html"], mod)
            dogru += sum(len(s) for s in ex if s in b["gercek_satirlar"])
            yanlis += sum(len(s) for s in ex if s not in b["gercek_satirlar"])
            toplam_gercek += sum(len(s.strip()) for bol in b["bolumler"] for s in bol)
            bulunan_gercek += sum(len(s) for s in ex if s in b["gercek_satirlar"])
        olcum[mod] = (dogru / (dogru + yanlis), bulunan_gercek / toplam_gercek, yanlis / (dogru + yanlis))
        print(f"{mod:5s}: karakter kesinliği {olcum[mod][0]:.4f}  anma {olcum[mod][1]:.4f}  kalıp (gezinme/altbilgi) payı {olcum[mod][2]:.4f}")
    ornek = belgeler[0]
    print("örnek sayfa (HTML, ilk 200 karakter):", ornek["html"][:200].replace("\n", " "))
    print("ham çıktı, ilk 4 satır:", ornek["metin_ham"].split("\n")[:4])
    print("yoğun çıktı, ilk 2 satır:", [s[:60] for s in ornek["metin_yogun"].split("\n")[:2]])
    SONUC["cikarma"] = olcum
    assert olcum["yogun"][2] < 0.001 and olcum["ham"][2] > 0.02, olcum


# ================================================================ 4. özellik hash'leme ve fastText benzeri model
KOVA = 2 ** 16


def h32(s):
    return zlib.crc32(s.encode("utf-8")) % KOVA


def oz_dil(metin):
    """fastText'in alt sözcük fikri: her sözcük için '<w>' içindeki 2-4 karakterlik parçalar + sözcüğün kendisi."""
    ozl = []
    for w in kelimeler(metin[:600]):
        ozl.append(h32("w:" + w))
        w2 = f"<{w}>"
        for n in (2, 3, 4):
            ozl.extend(h32(w2[i:i + n]) for i in range(len(w2) - n + 1))
    return ozl or [0]


def oz_kalite(metin):
    w = kelimeler(metin)[:400]
    return [h32("u:" + x) for x in w] + [h32("b:" + a + " " + b) for a, b in zip(w, w[1:])] or [0]


class Hashli(nn.Module):
    """fastText mimarisi: hash'lenmiş özelliklerin gömmelerinin ortalaması -> doğrusal katman."""

    def __init__(self, cikis, boyut=16):
        super().__init__()
        self.emb = nn.EmbeddingBag(KOVA, boyut, mode="mean")
        self.fc = nn.Linear(boyut, cikis)

    def forward(self, idx, ofs):
        return self.fc(self.emb(idx, ofs))


def topla(ozl_listesi):
    idx = torch.tensor([i for o in ozl_listesi for i in o])
    ofs = torch.tensor([0] + list(itertools.accumulate(len(o) for o in ozl_listesi))[:-1])
    return idx, ofs


def egit_hashli(ozl, y, cikis, epoch=12, lr=0.02, regresyon=False, tohum=0):
    torch.manual_seed(tohum)
    m = Hashli(cikis)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    n = len(ozl)
    rng = np.random.default_rng(tohum)
    yt = torch.tensor(y, dtype=torch.float32 if regresyon else torch.long)
    for _ in range(epoch):
        sira = rng.permutation(n)
        for bas in range(0, n, 32):
            sec = sira[bas:bas + 32]
            idx, ofs = topla([ozl[i] for i in sec])
            cikti = m(idx, ofs)
            kayip = F.mse_loss(cikti.squeeze(-1), yt[sec]) if regresyon else F.cross_entropy(cikti, yt[sec])
            opt.zero_grad()
            kayip.backward()
            opt.step()
    return m


@torch.no_grad()
def tahmin(m, ozl):
    idx, ofs = topla(ozl)
    return m(idx, ofs)


def bolum_dil(belgeler, rng):
    baslik("4. Dil tanıma: fastText benzeri hash'li n-gram sınıflandırıcısı")
    iyi = [b for b in belgeler if b["tur"].startswith("iyi_")]
    sec = rng.permutation(len(iyi))
    egitim = [iyi[i] for i in sec[:len(iyi) // 4]]
    sinama = [iyi[i] for i in sec[len(iyi) // 4:]]
    y = [0 if b["dil"] == "tr" else 1 for b in egitim]
    m = egit_hashli([oz_dil(b["metin_yogun"]) for b in egitim], y, 2)
    print(f"eğitim belgesi {len(egitim)}, sınama belgesi {len(sinama)}, kova {KOVA}, gömme boyutu 16, parametre {sum(p.numel() for p in m.parameters()):,}")
    p = tahmin(m, [oz_dil(b["metin_yogun"]) for b in sinama]).softmax(-1)
    tahmin_y = p.argmax(-1).numpy()
    dogru = np.mean(tahmin_y == np.array([0 if b["dil"] == "tr" else 1 for b in sinama]))
    print(f"ayrılmış iyi belgelerde doğruluk {dogru:.4f}; ortalama güven {p.max(-1).values.mean():.4f}")
    esik_g = 0.65
    tum = tahmin(m, [oz_dil(b["metin_yogun"]) for b in belgeler]).softmax(-1)
    for b, pp in zip(belgeler, tum):
        b["dil_tahmin"] = "tr" if pp[0] > pp[1] else "en"
        b["dil_guven"] = float(pp.max())
    sayim = Counter((b["dil_tahmin"], b["dil_guven"] >= esik_g) for b in belgeler)
    print(f"tüm tarama ({len(belgeler)} sayfa): tr {sayim[('tr', True)]}, en {sayim[('en', True)]}, güven < {esik_g}: {sayim[('tr', False)] + sayim[('en', False)]}")
    for tur in ["anahtar_yigini", "kelime_salatasi", "sembol"]:
        gb = [b["dil_guven"] for b in belgeler if b["tur"] == "gurultu_" + tur]
        print(f"  gürültü '{tur}': ortalama güven {np.mean(gb):.3f}, güven < {esik_g} olan {sum(x < esik_g for x in gb)}/{len(gb)}")
    SONUC["dil_dogruluk"] = dogru
    assert dogru > 0.99


# ================================================================ 5. sezgisel süzgeçler
TERMINAL = (".", "'", '"', "!", "?", "”", "’", "…")
SEMBOLLER = ("#", "...", "{", "}", "|", "~", "*")


def metrikler(metin):
    satirlar = [s for s in metin.split("\n") if s.strip()]
    kel = metin.split()
    n = max(len(kel), 1)
    sayac = Counter(satirlar)
    toplam_kar = sum(len(s) for s in satirlar) or 1
    return dict(
        n_kelime=len(kel),
        ort_uzunluk=sum(len(k) for k in kel) / n,
        sembol=sum(metin.count(x) for x in SEMBOLLER) / n,
        nokta_satir=sum(s.endswith(TERMINAL) for s in satirlar) / max(len(satirlar), 1),
        kopya_kar=sum(len(s) * c for s, c in sayac.items() if c > 1) / toplam_kar,
        kisa_satir=sum(len(s) < 30 for s in satirlar) / max(len(satirlar), 1),
        kume_parantez="{" in metin, lorem="lorem ipsum" in metin.lower())


FW_ESIK = dict(nokta=0.12, kopya=0.10, kisa=0.67)          # FineWeb §3.6'daki üç eşik


def sezgisel_ret(m, E=FW_ESIK):
    ned = []
    if m["n_kelime"] < 50: ned.append("kısa")                      # noqa: E701
    if not 3 <= m["ort_uzunluk"] <= 10: ned.append("sözcük_uzunluğu")      # noqa: E701
    if m["sembol"] > 0.1: ned.append("sembol")                      # noqa: E701
    if m["nokta_satir"] <= E["nokta"]: ned.append("noktalama")     # FineWeb: <= 0,12
    if m["kopya_kar"] >= E["kopya"]: ned.append("kopya_satır")     # FineWeb: >= 0,1
    if m["kisa_satir"] >= E["kisa"]: ned.append("kısa_satır")      # FineWeb: >= 0,67
    if m["kume_parantez"]: ned.append("küme_parantezi")            # C4 (FineWeb §3.5)
    if m["lorem"]: ned.append("lorem")                              # C4
    return ned


def tur_tablosu(belgeler, anahtar):
    tur_say = defaultdict(lambda: [0, 0])
    for b in belgeler:
        tur_say[b["tur"]][0] += 1
        tur_say[b["tur"]][1] += bool(b[anahtar])
    for tur, (n, r) in sorted(tur_say.items()):
        print(f"  {tur:24s} {n:4d} belge, reddedilen {r:4d} ({r / n:6.1%})")


def bolum_sezgisel(belgeler, rng):
    baslik("5. Sezgisel kalite süzgeçleri: FineWeb eşikleri, sonra eşik uyarlama")
    for b in belgeler:
        b["metrik"] = metrikler(b["metin_yogun"])
        b["ret_fw"] = sezgisel_ret(b["metrik"], FW_ESIK)
    print("a) FineWeb'in üç eşiği (noktalama <= 0,12; yinelenen satır karakteri >= 0,10; kısa satır >= 0,67) olduğu gibi:")
    tur_tablosu(belgeler, "ret_fw")
    nedenler = Counter(n for b in belgeler for n in b["ret_fw"])
    print("ret nedenleri (bir belge birden çok neden taşıyabilir):", dict(nedenler.most_common()))
    iyi = [b for b in belgeler if b["tur"].startswith("iyi_")]
    yp_fw = sum(bool(b["ret_fw"]) for b in iyi) / len(iyi)
    print(f"iyi belgelerde yanlış ret {yp_fw:.2%}  (iyi_en dizeleri konuşma biçiminde: 'ROMEO:' gibi kısa ve yinelenen satırlar)")
    # b) FineWeb yöntemi: iyi ve kötü belgelerin histogramına bakıp eşiği iyi belgelerin kuyruğunun ötesine koy
    sec = rng.permutation(len(iyi))
    kal, sina = [iyi[i] for i in sec[:len(iyi) * 3 // 10]], [iyi[i] for i in sec[len(iyi) * 3 // 10:]]
    yuzde = lambda anahtar, q: float(np.percentile([b["metrik"][anahtar] for b in kal], q))  # noqa: E731
    E = dict(nokta=min(FW_ESIK["nokta"], 0.95 * yuzde("nokta_satir", 0)),
             kopya=max(FW_ESIK["kopya"], 1.05 * yuzde("kopya_kar", 100)),
             kisa=max(FW_ESIK["kisa"], min(1.0, 1.05 * yuzde("kisa_satir", 100))))
    print(f"b) uyarlanmış eşikler (kalibrasyon: iyi belgelerin %30'u = {len(kal)} belge; en uç değerin %5 ötesi): "
          f"noktalama <= {E['nokta']:.3f}; kopya satır >= {E['kopya']:.3f}; kısa satır >= {E['kisa']:.3f}")
    for b in belgeler:
        b["ret"] = sezgisel_ret(b["metrik"], E)
    tur_tablosu(belgeler, "ret")
    yp = sum(bool(b["ret"]) for b in sina) / len(sina)
    gur = [b for b in belgeler if b["tur"].startswith("gurultu_")]
    kacan = [b["tur"] for b in gur if not b["ret"]]
    print(f"kalibrasyonda kullanılmayan iyi belgelerde yanlış ret {yp:.2%}; gürültüde kaçan {len(kacan)}/{len(gur)} -> {dict(Counter(kacan))}")
    ort = lambda grup: np.mean([b["metrik"]["nokta_satir"] for b in grup])  # noqa: E731
    print(f"noktalamayla biten satır oranı: iyi ortalama {ort(iyi):.3f}, gürültü ortalama {ort(gur):.3f}")
    SONUC["nokta_iyi"] = [b["metrik"]["nokta_satir"] for b in iyi]
    SONUC["nokta_gur"] = [b["metrik"]["nokta_satir"] for b in gur]
    SONUC["yp_fw"], SONUC["yp"] = yp_fw, yp
    assert yp < 0.03


# ================================================================ 6. model tabanlı kalite (FineWeb-Edu benzeri)
def f1_ikili(y, t):
    tp = int(np.sum((y == 1) & (t == 1)))
    fp = int(np.sum((y == 1) & (t == 0)))
    fn = int(np.sum((y == 0) & (t == 1)))
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-12)


def bolum_kalite(belgeler, rng):
    baslik("6. Model tabanlı kalite: öğretmen puanı (0-5) -> hash'li öğrenci -> eşik 3")
    iyi = [b for b in belgeler if b["tur"].startswith("iyi_") and not b["ret"]]
    ref_no = {b["no"] for b in iyi[::2]}
    ref = {"tr": set(), "en": set()}
    for b in iyi[::2]:                                      # başvuru küme: iyi belgelerin yarısındaki sözcük ikilileri (dil başına)
        w = kelimeler(b["metin_yogun"])
        ref[b["dil"]].update(zip(w, w[1:]))

    def tutarlilik(b):
        w = kelimeler(b["metin_yogun"])
        ikili = list(zip(w, w[1:]))
        return float(np.mean([x in ref[b["dil"]] for x in ikili])) if ikili else 0.0

    def ogretmen(b):
        """LLM'in yerine geçen kural puanı: toplamsal 0-5 ölçek (FineWeb-Edu'daki toplamsal ölçek fikri). Tutarsız metin en çok 1 alır."""
        w = kelimeler(b["metin_yogun"])
        if not w:
            return 0
        t = b["tutarlilik"]
        puan = int(len(w) >= 60) + int(len(set(w[:100])) / len(w[:100]) >= 0.4)
        puan += int(t >= TUT_1) + int(t >= TUT_2)
        puan += int(np.mean([c.isdigit() or c.isupper() for c in re.findall(r"\w", b["metin_yogun"])]) >= 0.03)
        return min(puan, 1) if t < TUT_0 else puan

    for b in belgeler:
        b["tutarlilik"] = tutarlilik(b)
    ayri = [b for b in belgeler if b["no"] not in ref_no and b["kaynak"] not in ref_no]      # başvuru belgeleri ve kopyaları dışarıda
    ort = defaultdict(list)
    for b in ayri:
        ort[b["tur"]].append(b["tutarlilik"])
    print("başvuru bigram kapsaması (başvuru dışı belgeler): ortalama, en küçük:",
          {t: (round(float(np.mean(v)), 3), round(float(np.min(v)), 3)) for t, v in sorted(ort.items())})
    for dil in ("en", "tr"):
        v = [b["tutarlilik"] for b in ayri if b["tur"] == "iyi_" + dil]
        print(f"  iyi_{dil}: yüzdelikler 5/25/50/95 = {np.percentile(v, [5, 25, 50, 95]).round(3).tolist()}")
    puanlar = np.array([ogretmen(b) for b in ayri])
    print("öğretmen puanı dağılımı (0..5):", np.bincount(puanlar, minlength=6).tolist())
    sec = rng.permutation(len(ayri))
    n_egitim = int(0.7 * len(ayri))
    tr_i, va_i = sec[:n_egitim], sec[n_egitim:]
    ozl = [oz_kalite(b["metin_yogun"]) for b in ayri]
    m = egit_hashli([ozl[i] for i in tr_i], puanlar[tr_i].astype(float), 1, epoch=15, lr=0.02, regresyon=True)
    tah = tahmin(m, [ozl[i] for i in va_i]).squeeze(-1).numpy()
    yuvarla = np.clip(np.rint(tah), 0, 5).astype(int)
    gercek = puanlar[va_i]
    print(f"öğrenci: eğitim {len(tr_i)}, ayrılmış {len(va_i)}; tam isabet {np.mean(yuvarla == gercek):.3f}; ortalama mutlak hata {np.mean(np.abs(tah - gercek)):.3f}")
    for esikdeger in (2, 3, 4):
        p, r, f = f1_ikili((yuvarla >= esikdeger).astype(int), (gercek >= esikdeger).astype(int))
        print(f"  eşik >= {esikdeger}: kesinlik {p:.3f} anma {r:.3f} F1 {f:.3f}; tutulan oran {np.mean(yuvarla >= esikdeger):.3f}")
    tum = np.clip(np.rint(tahmin(m, [oz_kalite(b["metin_yogun"]) for b in belgeler]).squeeze(-1).numpy()), 0, 5).astype(int)
    for b, t in zip(belgeler, tum):
        b["kalite"] = int(t)
    kal = defaultdict(list)
    for b in belgeler:
        kal[b["tur"]].append(b["kalite"])
    print("öğrenci puanı ortalaması (tüm tarama), tür başına:", {t: round(float(np.mean(v)), 2) for t, v in sorted(kal.items())})
    salata = [b for b in belgeler if b["tur"] == "gurultu_kelime_salatasi"]
    iyi_hepsi = [b for b in belgeler if b["tur"].startswith("iyi_")]
    print(f"kelime salatası (sezgiselden kaçanlar): puanı >= 3 olan {sum(b['kalite'] >= 3 for b in salata)}/{len(salata)}; iyi belgelerde puanı < 3 olan {sum(b['kalite'] < 3 for b in iyi_hepsi)}/{len(iyi_hepsi)}")
    # GPT-3 Ek A: belge, np.random.pareto(a) > 1 - puan ise tutulur. P = (2 - s)^(-a)
    a = 9
    pr = np.random.default_rng(0).pareto(a, 2_000_000)
    for s in (1.0, 0.8, 0.5, 0.2):
        print(f"  GPT-3 yeniden örnekleme, puan {s:.1f}: ölçülen {np.mean(pr > 1 - s):.5f}  formül (2-s)^-9 = {(2 - s) ** -a:.5f}")
    assert abs(np.mean(pr > 1 - 0.5) - 1.5 ** -9) < 2e-3


TUT_0, TUT_1, TUT_2 = 0.02, 0.04, 0.08                     # tutarlılık eşikleri (bu derste seçildi)


# ================================================================ 7. tekilleştirme
def normal_hash(metin):
    return hashlib.md5(" ".join(metin.lower().split()).encode("utf-8")).hexdigest()


P_ASAL = (1 << 31) - 1


class MinHash:
    """k evrensel hash işlevi h(x) = (a x + b) mod p; imza = her işlevin kümedeki en küçük değeri."""

    def __init__(self, k=112, tohum=0):
        rng = np.random.default_rng(tohum)
        self.a = rng.integers(1, P_ASAL, k, dtype=np.int64)
        self.b = rng.integers(0, P_ASAL, k, dtype=np.int64)

    def imza(self, shingle_kumesi):
        x = np.fromiter((zlib.crc32(s.encode("utf-8")) % P_ASAL for s in shingle_kumesi), dtype=np.int64)
        return ((self.a[:, None] * x[None, :] + self.b[:, None]) % P_ASAL).min(axis=1)


def shingle(metin, n=5):
    w = kelimeler(metin)
    return {" ".join(w[i:i + n]) for i in range(max(len(w) - n + 1, 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b)


def lsh_eslesme(i1, i2, b, r):
    """İki imzanın en az bir bantta (r ardışık satır) tamamen eşit olması."""
    return any(np.array_equal(i1[k * r:(k + 1) * r], i2[k * r:(k + 1) * r]) for k in range(b))


def kume_orani(s, b, r):
    return 1 - (1 - s ** r) ** b


def bolum_minhash_dogrulama(rng, sozluk):
    baslik("7a. MinHash: P[min-hash eşit] = J ve imza tahmincisinin hatası")
    mh = MinHash(112, 0)
    en_metin = (VERI / "tinyshakespeare.txt").read_text(encoding="utf-8")
    kel = kelimeler(en_metin[:200_000])
    n = 400
    a_liste = [" ".join(kel[i:i + 5]) for i in range(0, n * 6, 6)]
    a = set(a_liste)
    for J_hedef in (0.2, 0.5, 0.8):                       # ortak kısım uzunluğuyla hedef J'yi ayarla
        ortak = int(round(2 * J_hedef / (1 + J_hedef) * n))
        b = set(a_liste[:ortak]) | {" ".join(kel[i:i + 5]) for i in range(n * 6 + 3, n * 6 + 3 + (n - ortak) * 6, 6)}
        J = jaccard(a, b)
        tah = np.mean(mh.imza(a) == mh.imza(b))
        std = math.sqrt(J * (1 - J) / 112)
        print(f"J = {J:.4f}: 112 hash ile tahmin {tah:.4f}; kuramsal std = sqrt(J(1-J)/112) = {std:.4f}; fark {abs(tah - J) / std:.2f} std")
    tahminler = []
    for t in range(300):                                  # 300 bağımsız hash ailesi: yansızlık ve yayılma
        m2 = MinHash(112, 1000 + t)
        tahminler.append(np.mean(m2.imza(a) == m2.imza(b)))
    print(f"J = {J:.4f}: 300 bağımsız aile, imza tahmini ortalama {np.mean(tahminler):.4f}, std {np.std(tahminler):.4f} (kuram {math.sqrt(J * (1 - J) / 112):.4f})")
    assert abs(np.mean(tahminler) - J) < 0.01
    print(f"en kötü durum std = 0,5/sqrt(112) = {0.5 / math.sqrt(112):.4f}")


def bolum_lsh(rng, sozluk):
    baslik("7b. LSH bantlama: 1-(1-s^r)^b, eşik ve ampirik S eğrisi")
    for b, r in [(14, 8), (9, 13), (450, 20)]:
        sstar = ((r - 1) / (b * r - 1)) ** (1 / r)
        print(f"b={b:3d}, r={r:2d} (k={b * r}): en dik nokta s* = ((r-1)/(br-1))^(1/r) = {sstar:.4f}; (1/b)^(1/r) = {(1 / b) ** (1 / r):.4f}; P(s*) = {kume_orani(sstar, b, r):.4f}")
    for s in (0.7, 0.75, 0.8, 0.85):
        print(f"  FineWeb (14x8) s={s}: P = {kume_orani(s, 14, 8):.4f}")
    for s in (0.3, 0.5, 0.6):
        print(f"  FineWeb (14x8) s={s}: P = {kume_orani(s, 14, 8):.4f}  (yanlış pozitif tarafı)")
    # ampirik: gerçek belgelerden kopya çiftleri üret
    mh = MinHash(112, 0)
    en_metin = (VERI / "tinyshakespeare.txt").read_text(encoding="utf-8")
    tr_metin = (VERI / "0001_trwiki.txt").read_text(encoding="utf-8")
    kaynak = [kelimeler(en_metin[i:i + 1500]) for i in range(0, 600_000, 1500)] + [kelimeler(tr_metin[i:i + 1500]) for i in range(0, 600_000, 1500)]
    sozl = sozluk["en"] + sozluk["tr"]
    J_l, esl_l, tah_l = [], [], []
    for t in range(3000):
        w = kaynak[int(rng.integers(len(kaynak)))]
        q = float(rng.uniform(0, 0.4))
        w2 = [sozl[int(rng.integers(len(sozl)))] if rng.random() < q else x for x in w]
        sa = {" ".join(w[i:i + 5]) for i in range(len(w) - 4)}
        sb = {" ".join(w2[i:i + 5]) for i in range(len(w2) - 4)}
        ia, ib = mh.imza(sa), mh.imza(sb)
        J_l.append(jaccard(sa, sb))
        esl_l.append(lsh_eslesme(ia, ib, 14, 8))
        tah_l.append(np.mean(ia == ib))
    J_l, esl_l, tah_l = np.array(J_l), np.array(esl_l), np.array(tah_l)
    print(f"{len(J_l)} çift; J aralığı [{J_l.min():.3f}, {J_l.max():.3f}]; imza tahmini ile J arasında ortalama mutlak hata {np.mean(np.abs(tah_l - J_l)):.4f}")
    kenar = np.arange(0, 1.0001, 0.1)
    nokta = []
    for lo, hi in zip(kenar[:-1], kenar[1:]):
        sec = (J_l >= lo) & (J_l < hi if hi < 1 else J_l <= hi)
        if sec.sum() == 0:
            continue
        kuram = np.mean(kume_orani(J_l[sec], 14, 8))
        nokta.append((J_l[sec].mean(), esl_l[sec].mean(), kuram, int(sec.sum())))
        print(f"  J in [{lo:.1f}, {hi:.1f}): {int(sec.sum()):4d} çift, ortalama J {J_l[sec].mean():.3f}, ölçülen eşleşme {esl_l[sec].mean():.3f}, kuram {kuram:.3f}")
    SONUC["s_egrisi"] = nokta
    # q -> J ilişkisi: 5-gram'ın sağ kalma olasılığı (1-q)^5, J = p/(2-p)
    for q in (0.02, 0.05, 0.10, 0.20):
        p = (1 - q) ** 5
        print(f"  sözcük değişim oranı q={q:.2f}: 5-gram sağ kalma p=(1-q)^5 = {p:.4f}, J = p/(2-p) = {p / (2 - p):.4f}; P(eşleşme, 14x8) = {kume_orani(p / (2 - p), 14, 8):.4f}")
    qs = np.array([0.02, 0.05, 0.10, 0.20])
    olc = []
    for q in qs:
        js = []
        for t in range(200):
            w = kaynak[int(rng.integers(len(kaynak)))]
            w2 = [sozl[int(rng.integers(len(sozl)))] if rng.random() < q else x for x in w]
            sa = {" ".join(w[i:i + 5]) for i in range(len(w) - 4)}
            sb = {" ".join(w2[i:i + 5]) for i in range(len(w2) - 4)}
            js.append(jaccard(sa, sb))
        olc.append(np.mean(js))
    print("  ölçülen ortalama J (200 çift):", [round(float(x), 4) for x in olc], " formül:", [round(float(((1 - q) ** 5) / (2 - (1 - q) ** 5)), 4) for q in qs])
    assert max(abs(o - ((1 - q) ** 5) / (2 - (1 - q) ** 5)) for o, q in zip(olc, qs)) < 0.03


class Birlesik:
    def __init__(self, n):
        self.ata = list(range(n))

    def bul(self, x):
        while self.ata[x] != x:
            self.ata[x] = self.ata[self.ata[x]]
            x = self.ata[x]
        return x

    def birlestir(self, a, b):
        a, b = self.bul(a), self.bul(b)
        if a != b:
            self.ata[max(a, b)] = min(a, b)               # küme temsilcisi: en küçük sıra


def bolum_tekillestirme(belgeler):
    baslik("7c. Tekilleştirme: tam eşleşme (hash) ve yakın eşleşme (MinHash + LSH)")
    # tam eşleşme
    gorulen, tam_at = {}, []
    kalan = []
    for b in belgeler:
        h = normal_hash(b["metin_yogun"])
        if h in gorulen:
            tam_at.append(b)
        else:
            gorulen[h] = b["no"]
            kalan.append(b)
    tam_kopya = [b for b in belgeler if b["tur"] == "tam_kopya"]
    print(f"tam eşleşme: {len(belgeler)} -> {len(kalan)} belge; atılan {len(tam_at)}; atılanların türleri {dict(Counter(b['tur'] for b in tam_at))}")
    print(f"  süzgeçlerden geçen tam kopya {len(tam_kopya)}; bulunan {sum(b['tur'] == 'tam_kopya' for b in tam_at)}")
    print(f"  64 bit hash'te 10^10 belgede beklenen çakışma çifti n(n-1)/2 / 2^64 = {1e10 * (1e10 - 1) / 2 / 2 ** 64:.2f}; 128 bit: {1e10 * (1e10 - 1) / 2 / 2 ** 128:.2e}")
    # yakın eşleşme
    mh = MinHash(112, 0)
    sh = {b["no"]: shingle(b["metin_yogun"]) for b in kalan}
    imza = {no: mh.imza(s) for no, s in sh.items()}
    kova = defaultdict(list)
    for b in kalan:
        for k in range(14):
            kova[(k, imza[b["no"]][k * 8:(k + 1) * 8].tobytes())].append(b["no"])
    adaylar = set()
    for liste in kova.values():
        for x, y in itertools.combinations(liste, 2):
            adaylar.add((min(x, y), max(x, y)))
    uf = Birlesik(max(b["no"] for b in belgeler) + 1)
    jlist = []
    for x, y in sorted(adaylar):
        uf.birlestir(x, y)
        jlist.append(jaccard(sh[x], sh[y]))
    jlist = np.array(jlist)
    print(f"LSH aday çifti {len(adaylar)}; gerçek J: >= 0,75 olan {np.sum(jlist >= 0.75)}, 0,5-0,75 arası {np.sum((jlist >= 0.5) & (jlist < 0.75))}, < 0,5 olan {np.sum(jlist < 0.5)}")
    tutulan = [b for b in kalan if uf.bul(b["no"]) == b["no"]]
    yakin = [b for b in belgeler if b["tur"] == "yakin_kopya" and b["no"] in imza]
    jo = np.array([jaccard(sh[b["no"]], sh[b["kaynak"]]) if b["kaynak"] in sh else np.nan for b in yakin])
    bulundu = np.array([uf.bul(b["no"]) != b["no"] for b in yakin])
    for lo, hi in [(0.0, 0.3), (0.3, 0.5), (0.5, 0.75), (0.75, 0.9), (0.9, 1.01)]:
        sec = (jo >= lo) & (jo < hi)
        if sec.sum():
            print(f"  yakın kopya, gerçek J in [{lo:.2f}, {hi:.2f}): {int(sec.sum()):3d} belge, kümeye alınan {bulundu[sec].mean():.3f}  kuram ortalaması {np.mean(kume_orani(jo[sec], 14, 8)):.3f}")
    print(f"küme sayısı: {len(tutulan)} belge tutuldu ({len(kalan)} -> {len(tutulan)}); tutulanlar arasında yakın kopya {sum(b['tur'] == 'yakin_kopya' for b in tutulan)}, iyi orijinal {sum(b['tur'].startswith('iyi_') for b in tutulan)}/{sum(b['tur'].startswith('iyi_') for b in belgeler)}")
    SONUC["yakin_bulunan"] = (jo, bulundu)
    return tutulan


# ================================================================ 8. kişisel veri ve zararlı içerik
RE_EPOSTA = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
RE_TEL = re.compile(r"(?<!\d)(?:\+90|0)\s?\(?5\d{2}\)?\s?\d{3}\s?\d{2}\s?\d{2}(?!\d)")
RE_TCKN = re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")
RE_IP = re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)")


def pii_maskele(metin):
    say = Counter()

    def sub(rx, ad, dogrula=None):
        nonlocal metin

        def f(m):
            if dogrula and not dogrula(m.group(0)):
                return m.group(0)
            say[ad] += 1
            return f"<{ad}>"
        metin = rx.sub(f, metin)
    sub(RE_EPOSTA, "EPOSTA")
    sub(RE_TEL, "TELEFON")
    sub(RE_TCKN, "TCKN", tc_gecerli)
    sub(RE_IP, "IP", lambda s: all(int(x) <= 255 for x in s.split(".")))
    return metin, say


def bolum_pii(belgeler, rng):
    baslik("8. Kişisel veri maskeleme ve kara liste")
    bulunan, yerlestirilen, yp = Counter(), Counter(), Counter()
    for b in belgeler:
        _, say = pii_maskele(b["metin_yogun"])
        if b["pii"] and b["tur"].startswith("iyi_"):
            yerlestirilen.update({k.upper(): 1 for k in b["pii"]})
            bulunan.update({k: min(v, 1) for k, v in say.items()})
        elif not b["pii"] and b["tur"].startswith(("iyi_", "gurultu_")):
            yp.update(say)
    print("yerleştirilen:", dict(yerlestirilen), " bulunan:", dict(bulunan), " PII olmayan belgelerde yanlış pozitif:", dict(yp))
    rastgele = ["".join(map(str, rng.integers(0, 10, 11))) for _ in range(20000)]
    rastgele = [s for s in rastgele if s[0] != "0"]
    gecen = np.mean([tc_gecerli(s) for s in rastgele])
    print(f"rastgele 11 haneli sayıların TC kimlik sağlamasını geçme oranı {gecen:.4f} (kuram 1/100)")
    gecerli = np.mean([tc_gecerli(tc_kimlik_uret(rng)) for _ in range(2000)])
    print(f"üretilen kimliklerin sağlamayı geçmesi {gecerli:.4f}")
    ornek = "Ulaşın: ayse.demir@ornek.com, 0532 123 45 67, kimlik 10000000078, sayı 12345678901, ip 192.168.1.20, 300.1.1.1."
    print("10000000078 sağlamayı geçer mi:", tc_gecerli("10000000078"), "| 12345678901:", tc_gecerli("12345678901"))
    print("maskeleme örneği:", pii_maskele(ornek)[0])
    kara = [b for b in belgeler if b["kara"]]
    print(f"kara listedeki alan adı: {len(kara)} belge ({len(kara) / len(belgeler):.3f}); alanlar {sorted({b['url'].split('/')[2] for b in kara})}")
    assert yp.total() == 0 and gecen < 0.02


# ================================================================ 9. karışım, bulaşma, bütçe
def bolum_karisim():
    baslik("9. Veri karışımı ve epoch: e_i = w_i D / n_i (GPT-3, Tablo 2.2)")
    tablo = [("Common Crawl (süzülmüş)", 410, 60, 0.44), ("WebText2", 19, 22, 2.9), ("Books1", 12, 8, 1.9),
             ("Books2", 55, 8, 0.43), ("Wikipedia", 3, 3, 3.4)]
    D = 300
    print(f"toplam n = {sum(t[1] for t in tablo)} milyar token; D = {D} milyar; ağırlık toplamı = {sum(t[2] for t in tablo)}%")
    for ad, n, w, e in tablo:
        hesap = w / 100 * D / n
        lo = (w - 0.5) / 100 * D / (n + 0.5)
        hi = (w + 0.5) / 100 * D / (n - 0.5) if n > 0.5 else float("inf")
        print(f"  {ad:24s} n={n:3d}B w={w:2d}%  e = w D/n = {hesap:5.2f}  tablo {e:4.2f}  yuvarlama aralığı [{lo:4.2f}, {hi:4.2f}] içinde: {lo <= e <= hi}"
              f"  (tablonun e'sinden n = {w / 100 * D / e:5.1f}B)")
    print(f"ağırlıklı ortalama epoch = sum(w_i e_i) = {sum(t[2] / 100 * t[3] for t in tablo):.3f}")
    # tablo ağırlığı n ile orantılı olsaydı
    n_top = sum(t[1] for t in tablo)
    print(f"ağırlık n ile orantılı olsaydı her veri kümesi {D / n_top:.3f} epoch görürdü; Common Crawl payı {410 / n_top:.0%} olurdu, GPT-3'te 60% aldı")
    ch = [("MassiveWeb", 45, 1.24), ("Books", 30, 0.75), ("C4", 10, 0.77), ("News", 10, 0.21), ("GitHub", 4, 0.13), ("Wikipedia", 1, 3.40)]
    for ad, w, e in ch:
        print(f"  Chinchilla Tablo A1 {ad:11s} ağırlık {w:2d}%  1,4T token'da epoch {e:4.2f}  -> n = w D / e = {w / 100 * 1400 / e:7.1f} milyar token")


def bolum_butce(model_n_gomme_disi):
    baslik("10. Token bütçesi ve tekrar: Kaplan (4.4) ile 0008'in verisi")
    N = model_n_gomme_disi
    Dmin = 5e3 * N ** 0.74
    egitim_token = (CIKTI / "0008_egitim.bin").stat().st_size // 2
    print(f"gömme dışı parametre N = {N:,}; D >= 5e3 N^0,74 = {Dmin:,.0f} token; 0008'in eğitim verisi {egitim_token:,} token = gereken verinin 1/{Dmin / egitim_token:,.0f}'i")
    print(f"0008: 450 adım x 64 x 256 = {450 * 64 * 256:,} token = {450 * 64 * 256 / egitim_token:.1f} epoch")
    print(f"Chinchilla ön izlemesi (Ders 0010): D ~ 20 N -> {20 * N:,} token; bu da {20 * N / egitim_token:,.0f} epoch eder")


def n_gram_kumesi(belgeler, n, ust_df=10):
    """GPT-3 Ek C: n-gram -> kaç belgede geçtiği; > ust_df belgede geçenler yok sayılır."""
    df = Counter()
    for m in belgeler:
        w = kelimeler(m)
        df.update({zlib.crc32(" ".join(w[i:i + n]).encode()) for i in range(len(w) - n + 1)})
    return {h for h, c in df.items() if c <= ust_df}


def kirli_mi(ogeler, kume, n):
    r = []
    for o in ogeler:
        w = kelimeler(o)
        r.append(any(zlib.crc32(" ".join(w[i:i + n]).encode()) in kume for i in range(len(w) - n + 1)))
    return np.array(r)


def bolum_bulasma(temiz_en, en_dogr, rng):
    baslik("11. Test kümesi bulaşması: n-gram örtüşmesi (GPT-3 Ek C)")
    kel = en_dogr.split()
    bas = list(range(0, len(kel) - 40, 40))
    sec = rng.permutation(len(bas))
    ogeler = [" ".join(kel[bas[i]:bas[i] + 40]) for i in sec[:30]]
    kontrol = [" ".join(kel[bas[i]:bas[i] + 40]) for i in sec[30:60]]
    dolgu = [" ".join(kel[bas[i]:bas[i] + 40]) for i in sec[60:150]]
    sizinti = []
    for k, o in enumerate(ogeler):
        w = o.split()
        if k < 10:
            parca = w
        elif k < 20:                                         # her 10. sözcük değişir: en uzun değişmeyen dizi 9 sözcük
            parca = [("xx" if (i + 1) % 10 == 0 else x) for i, x in enumerate(w)]
        else:                                                # her 4. sözcük değişir: en uzun dizi 3 sözcük
            parca = [("xx" if (i + 1) % 4 == 0 else x) for i, x in enumerate(w)]
        ic = " ".join(dolgu[int(rng.integers(len(dolgu)))] for _ in range(3))
        sizinti.append(ic + " " + " ".join(parca) + " " + dolgu[int(rng.integers(len(dolgu)))])
    belgeler = temiz_en + sizinti
    print(f"temiz İngilizce belge {len(temiz_en)} + sızıntılı belge {len(sizinti)}; test öğesi {len(ogeler)} (40 sözcük), kontrol öğesi {len(kontrol)}")
    satirlar = []
    for n in (5, 8, 13, 20):
        kume = n_gram_kumesi(belgeler, n)
        r1, r2, r3 = (kirli_mi(ogeler[a:b], kume, n).mean() for a, b in ((0, 10), (10, 20), (20, 30)))
        fp = kirli_mi(kontrol, kume, n).mean()
        satirlar.append((n, r1, r2, r3, fp))
        print(f"  n = {n:2d}: birebir {r1:.2f} | her 10. sözcük değişik {r2:.2f} | her 4. sözcük değişik {r3:.2f} | kontrol (yanlış pozitif) {fp:.2f}")
    SONUC["bulasma_tespit"] = satirlar
    assert satirlar[0][1] == 1.0 and satirlar[2][1] == 1.0 and satirlar[2][2] == 0.0 and satirlar[1][2] == 1.0


# ================================================================ 10. paketleme, parça dosyaları, karıştırma
def bolum_paketleme(belge_ids):
    baslik("12. Paketleme (packing) ve belge sınırı maskesi")
    nedensel_maske, belge_maske = belge_maske_yukle()
    L = np.array([len(x) + 1 for x in belge_ids])          # +1: EOS
    toplam = int(L.sum())
    dolgulu = int(np.sum(np.ceil(L / T) * T))
    kirpik = int(np.sum(np.minimum(L, T)))
    print(f"belge sayısı {len(L)}; EOS dahil token {toplam:,}; ortalama {L.mean():.1f}; medyan {int(np.median(L))}; en uzun {int(L.max())}")
    print(f"  her belge ayrı diziye dolgulu: {dolgulu:,} konum, dolgu payı {1 - toplam / dolgulu:.3f}")
    print(f"  her belge ilk {T} token'a kırpılsa: tutulan {kirpik:,} token, atılan pay {1 - kirpik / toplam:.3f}")
    print(f"  paketleme (birleştir, {T} + 1 pencere): {toplam // T * T:,} token kullanılır; son yarım pencere atılır, kayıp {toplam - toplam // T * T} token")
    akis = np.concatenate([np.array(x + [EOS]) for x in belge_ids])
    n_pen = (len(akis) - 1) // T
    belge_no = np.cumsum(np.concatenate([[0], (akis[:-1] == EOS).astype(int)]))[:n_pen * T].reshape(n_pen, T)
    B = min(n_pen, 64)
    maske = belge_maske(torch.from_numpy(belge_no[:B]))
    izinli = maske.sum().item() / B
    tam_nedensel = T * (T + 1) / 2
    formul = np.mean([sum(c * (c + 1) / 2 for c in np.unique(belge_no[i], return_counts=True)[1]) for i in range(B)])
    print(f"ilk {B} pencerede ortalama izinli (sorgu, anahtar) çifti: belge maskeli {izinli:.1f}; yalnız nedensel {tam_nedensel:.1f}; oran {izinli / tam_nedensel:.3f}")
    esit("maske sayımı = sum_d L_d (L_d+1)/2 (64 pencere toplamı)", int(maske.sum().item()), int(round(formul * B)))
    print(f"pencere başına belge sayısı: ortalama {np.mean([len(np.unique(belge_no[i])) for i in range(n_pen)]):.2f}; en çok {max(len(np.unique(belge_no[i])) for i in range(n_pen))}")
    return akis


def parca_yaz(akis, belge_ids, klasor, parca_boyu=2 ** 17):
    if klasor.exists():
        shutil.rmtree(klasor)
    klasor.mkdir(parents=True)
    kayit = []
    for k, bas in enumerate(range(0, len(akis), parca_boyu)):
        x = akis[bas:bas + parca_boyu].astype("<u2")
        yol = klasor / f"parca_{k:03d}.bin"
        baslik_ = np.array([0x49595854, 1, 2, len(x)], dtype="<u4")      # sihirli sayı, sürüm, bayt/token, token sayısı
        with open(yol, "wb") as f:
            f.write(baslik_.tobytes())
            f.write(x.tobytes())
        kayit.append(dict(dosya=yol.name, token=int(len(x)), sha256=hashlib.sha256(yol.read_bytes()).hexdigest()))
    (klasor / "indeks.json").write_text(json.dumps(dict(sihirli="IYXT", surum=1, dtype="uint16", eos=EOS, tokenizer="0002_bpe_1024.json",
                                                      parcalar=kayit, belge_sayisi=len(belge_ids)), indent=1), encoding="utf-8")
    return kayit


def parca_oku(klasor):
    ind = json.loads((klasor / "indeks.json").read_text(encoding="utf-8"))
    out = []
    for p in ind["parcalar"]:
        yol = klasor / p["dosya"]
        if hashlib.sha256(yol.read_bytes()).hexdigest() != p["sha256"]:
            raise ValueError("bozuk parça: " + p["dosya"])
        sihir, surum, bayt, n = np.fromfile(yol, dtype="<u4", count=4)
        out.append(np.memmap(yol, dtype="<u2", mode="r", offset=16, shape=(int(n),)))
    return ind, out


class Okuyucu:
    """Belirlenimli veri sırası: batch = f(tohum, adım). Epoch e'nin permütasyonu default_rng([tohum, e])'den gelir."""

    def __init__(self, parcalar, B, T_, tohum):
        self.p, self.B, self.T, self.tohum = parcalar, B, T_, tohum
        self.pencere = [(k, i * T_) for k, x in enumerate(parcalar) for i in range((len(x) - 1) // T_)]
        self.adim_epoch = len(self.pencere) // B

    def toplu(self, adim):
        e, a = divmod(adim, self.adim_epoch)
        sira = np.random.default_rng([self.tohum, e]).permutation(len(self.pencere))[a * self.B:(a + 1) * self.B]
        x = np.stack([self.p[self.pencere[i][0]][self.pencere[i][1]:self.pencere[i][1] + self.T + 1].astype(np.int64) for i in sira])
        return x

    def ozet(self, bas, son):
        return hashlib.sha256(b"".join(self.toplu(a).tobytes() for a in range(bas, son))).hexdigest()[:16]


def bolum_parca(akis, belge_ids, tok, metinler):
    baslik("13. Token'lanmış parça dosyaları ve yeniden üretilebilir veri sırası")
    kayit = parca_yaz(akis, belge_ids, PARCA)
    boyut = sum((PARCA / k["dosya"]).stat().st_size for k in kayit)
    print(f"{len(kayit)} parça, toplam {sum(k['token'] for k in kayit):,} token, disk {boyut / 1e6:.2f} MB (token başına {boyut / len(akis):.3f} bayt)")
    ind, parcalar = parca_oku(PARCA)
    esit("geri okunan token = yazılan token", int(sum(len(x) for x in parcalar)), len(akis))
    birlesik = np.concatenate([np.asarray(x) for x in parcalar])
    print("geri okunan akış yazılanla aynı:", bool(np.array_equal(birlesik, akis)))
    i0 = int(np.argmax(birlesik == EOS))
    print(f"ilk belge {i0} token; decode(ilk belge) = metin: {tok.decode([int(x) for x in birlesik[:i0]]) == metinler[0]}")
    bozuk = PARCA / "bozuk"
    shutil.copytree(PARCA, bozuk)
    with open(bozuk / "parca_000.bin", "r+b") as f:
        f.seek(100)
        f.write(b"\xff")
    try:
        parca_oku(bozuk)
        print("bozuk parça yakalandı mı: hayır")
    except ValueError:
        print("bozuk parça yakalandı mı: evet (sha256 uyuşmadı)")
    shutil.rmtree(bozuk)
    o1 = Okuyucu(parcalar, 8, T, tohum=7)
    o2 = Okuyucu(parcalar, 8, T, tohum=7)
    o3 = Okuyucu(parcalar, 8, T, tohum=8)
    print(f"pencere sayısı {len(o1.pencere)}, epoch başına {o1.adim_epoch} adım (B=8)")
    print("adım 0-9 özeti: aynı tohum", o1.ozet(0, 10), o2.ozet(0, 10), "| başka tohum", o3.ozet(0, 10))
    print("kaldığı yerden devam (adım 5'ten 10'a): ", o2.ozet(5, 10), "= birinci çalıştırmanın 5-10 özeti:", o1.ozet(5, 10))
    p0 = np.random.default_rng([7, 0]).permutation(len(o1.pencere))
    p1 = np.random.default_rng([7, 1]).permutation(len(o1.pencere))
    print(f"epoch 0 permütasyonu her pencereyi tam bir kez içerir: {bool(np.array_equal(np.sort(p0), np.arange(len(p0))))}; epoch 0 ile 1 aynı sırada mı: {bool(np.array_equal(p0, p1))}")
    assert o1.ozet(0, 10) == o2.ozet(0, 10) != o3.ozet(0, 10) and o1.ozet(5, 10) == o2.ozet(5, 10)
    print(f"numpy {np.__version__} (permütasyon akışı bu sürüme bağlıdır; sürümü kayda yaz)")


# ================================================================ 11. GPU deneyleri
def pencereler(tokenler, adet=None):
    n = (len(tokenler) - 1) // T
    n = n if adet is None else min(n, adet)
    return np.stack([np.asarray(tokenler[i * T:i * T + T + 1], dtype=np.int64) for i in range(n)])


@torch.no_grad()
def kayip_pencere(model, W):
    model.eval()
    toplam, sayi = 0.0, 0
    for b0 in range(0, len(W), 64):
        x = torch.from_numpy(W[b0:b0 + 64]).to(AYGIT)
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            _, kayip = model(x[:, :-1], x[:, 1:])
        toplam += kayip.item() * (x.shape[0] * T)
        sayi += x.shape[0] * T
    model.train()
    return toplam / sayi


def pencere_sirasi(n, toplam, tohum):
    sira, e = [], 0
    while sum(len(s) for s in sira) < toplam:
        sira.append(np.random.default_rng([tohum, e]).permutation(n))
        e += 1
    return np.concatenate(sira)[:toplam]


def egit_havuz(W, adim, tohum, B=8, lr=1e-3, wd=0.1, warm=20, dropout=0.0):
    """Havuzdaki pencerelerden epoch epoch (yerine koymadan) çeker; Ders 0008'in GPT'si ve AdamW grupları."""
    torch.manual_seed(tohum)
    model = g.GPT(**CFG, dropout=dropout).to(AYGIT)
    opt, _ = g.optimizer_kur(model, lr, wd)
    Wt = torch.from_numpy(W).to(AYGIT)
    sira = pencere_sirasi(len(W), adim * B, tohum)
    for a in range(adim):
        for grup in opt.param_groups:
            grup["lr"] = g.lr_cizelge(a, lr, lr / 10, warm, adim)
        x = Wt[torch.from_numpy(sira[a * B:(a + 1) * B]).to(AYGIT)]
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            _, kayip = model(x[:, :-1], x[:, 1:])
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


def ort_std(x):
    x = np.array(x)
    return f"{x.mean():.4f} +- {x.std(ddof=1):.4f}"


def deney_hat(ham_ids, temiz_ids, dogr_W):
    baslik("14. GPU deneyi A: ham tarama mı, süzülmüş tarama mı? (aynı token bütçesi)")
    akis = lambda ids: np.concatenate([np.array(x + [EOS]) for x in ids])  # noqa: E731
    Wh, Wt_ = pencereler(akis(ham_ids)), pencereler(akis(temiz_ids))
    adim = 400
    print(f"ham havuz: {len(Wh) * T:,} token ({len(Wh)} pencere), temiz havuz: {len(Wt_) * T:,} token ({len(Wt_)} pencere); bütçe {adim} adım x 8 x {T} = {adim * 8 * T:,} token")
    print(f"epoch: ham {adim * 8 / len(Wh):.2f}, temiz {adim * 8 / len(Wt_):.2f}; doğrulama penceresi {len(dogr_W)}")
    sonuc = {}
    for ad, W in (("ham", Wh), ("temiz", Wt_)):
        v = []
        for tohum in range(3):
            m = egit_havuz(W, adim, tohum)
            v.append(kayip_pencere(m, dogr_W))
            del m
        sonuc[ad] = v
        print(f"  {ad:5s}: doğrulama kaybı {ort_std(v)}  (tohumlar: {', '.join(f'{x:.4f}' for x in v)})")
    fark = np.array(sonuc["ham"]) - np.array(sonuc["temiz"])
    print(f"  ham - temiz = {fark.mean():+.4f} nat/token (3 tohumda hepsi pozitif mi: {bool(np.all(fark > 0))})")
    SONUC["hat"] = sonuc
    torch.cuda.empty_cache()


def deney_epoch(egitim_W, dogr_W):
    baslik("15. GPU deneyi B: aynı token bütçesi, azalan benzersiz veri (epoch arttıkça)")
    adim, B = 200, 8
    print(f"bütçe: {adim} adım x {B} x {T} = {adim * B * T:,} token; havuz = temiz eğitim metninin ilk m penceresi")
    satir = []
    for e in (1, 4, 16, 64):
        m_pen = adim * B // e
        tr_k, va_k = [], []
        for tohum in range(3):
            model = egit_havuz(egitim_W[:m_pen], adim, tohum)
            tr_k.append(kayip_pencere(model, egitim_W[:m_pen]))
            va_k.append(kayip_pencere(model, dogr_W))
            del model
        satir.append((e, m_pen, tr_k, va_k))
        print(f"  epoch {e:2d}: havuz {m_pen:4d} pencere ({m_pen * T:7,} token) | havuz kaybı {ort_std(tr_k)} | doğrulama {ort_std(va_k)} | fark {np.mean(va_k) - np.mean(tr_k):+.3f}")
    SONUC["epoch"] = satir
    torch.cuda.empty_cache()


def deney_bulasma(egitim_W, dogr_W):
    baslik("16. GPU deneyi C: test penceresi eğitim akışına sızarsa")
    adim, B = 400, 8
    test_W, kontrol_W = dogr_W[:16], dogr_W[16:]
    print(f"bütçe {adim} adım x {B} x {T} = {adim * B * T:,} token; havuz {len(egitim_W)} pencere + r kopya x 16 test penceresi; kontrol: sızmayan {len(kontrol_W)} doğrulama penceresi")
    satir = []
    for r in (0, 1, 4, 16):
        W = np.concatenate([egitim_W] + [test_W] * r) if r else egitim_W
        t_k, k_k = [], []
        for tohum in range(3):
            model = egit_havuz(W, adim, tohum)
            t_k.append(kayip_pencere(model, test_W))
            k_k.append(kayip_pencere(model, kontrol_W))
            del model
        satir.append((r, t_k, k_k))
        print(f"  r = {r:2d}: sızan test penceresi kaybı {ort_std(t_k)} | kontrol kaybı {ort_std(k_k)} | fark (kontrol - test) {np.mean(k_k) - np.mean(t_k):+.4f}")
    SONUC["bulasma"] = satir
    torch.cuda.empty_cache()


# ================================================================ grafikler
def ciz():
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=120)
    s = np.linspace(0, 1, 400)
    ax.plot(s, kume_orani(s, 14, 8), label="FineWeb: 14 bant x 8 satır (112 hash)")
    ax.plot(s, kume_orani(s, 450, 20), "--", label="RefinedWeb: 450 bant x 20 satır (9000 hash)")
    ax.plot(s, kume_orani(s, 9, 13), ":", label="9 bant x 13 satır (117 hash)")
    nk = SONUC["s_egrisi"]
    ax.scatter([x[0] for x in nk], [x[1] for x in nk], color="k", zorder=5, s=18, label="ölçülen (3000 çift, J aralıklarının ortalaması)")
    ax.set_xlabel("5-gram Jaccard benzerliği J")
    ax.set_ylabel("aday eşleşme olasılığı")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(CIKTI / "0009_s_egrisi.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=120)
    ax.hist(SONUC["nokta_iyi"], bins=np.linspace(0, 1, 21), alpha=0.7, label="iyi belgeler")
    ax.hist(SONUC["nokta_gur"], bins=np.linspace(0, 1, 21), alpha=0.7, label="gürültü belgeleri")
    ax.axvline(0.12, color="k", ls="--", lw=1)
    ax.text(0.13, ax.get_ylim()[1] * 0.85, "eşik 0,12", fontsize=8)
    ax.set_xlabel("noktalamayla biten satır oranı")
    ax.set_ylabel("belge sayısı")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0009_nokta_orani.png")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=120)
    ep = SONUC["epoch"]
    x = [e for e, *_ in ep]
    ax[0].errorbar(x, [np.mean(v) for *_, v in ep], [np.std(v, ddof=1) for *_, v in ep], marker="o", label="doğrulama")
    ax[0].errorbar(x, [np.mean(t) for _, _, t, _ in ep], [np.std(t, ddof=1) for _, _, t, _ in ep], marker="s", ls="--", label="havuzun kendisi")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("epoch (aynı 409 600 token bütçesi)")
    ax[0].set_ylabel("kayıp (nat/token)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    bl = SONUC["bulasma"]
    rr = [r for r, *_ in bl]
    ax[1].errorbar(range(len(rr)), [np.mean(t) for _, t, _ in bl], [np.std(t, ddof=1) for _, t, _ in bl], marker="o", label="sızan test pencereleri")
    ax[1].errorbar(range(len(rr)), [np.mean(k) for _, _, k in bl], [np.std(k, ddof=1) for _, _, k in bl], marker="s", ls="--", label="kontrol")
    ax[1].set_xticks(range(len(rr)))
    ax[1].set_xticklabels([str(r) for r in rr])
    ax[1].set_xlabel("sızıntı kopya sayısı r")
    ax[1].set_ylabel("kayıp (nat/token)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0009_epoch_bulasma.png")
    plt.close(fig)


# ================================================================ ana akış
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    CIKTI.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    print(f"Python {platform.python_version()}, torch {torch.__version__}, numpy {np.__version__}, aygıt {torch.cuda.get_device_name(0)}")
    rng = np.random.default_rng(0)
    tok = g.tokenizer_yukle()
    tr = (VERI / "0001_trwiki.txt").read_text(encoding="utf-8")
    en = (VERI / "tinyshakespeare.txt").read_text(encoding="utf-8")
    n_egitim = int(0.9 * len(en))
    en_egitim, en_dogr = en[:n_egitim], en[n_egitim:]
    sozluk = sozluk_kur(tr, en_egitim)

    bolum_elle()
    baslik("2. Sentetik tarama: gerçek metin + bilinen gürültü, kopya ve kişisel veri")
    belgeler = derlem_kur(tr, en_egitim, rng, sozluk)
    sayim = Counter(b["tur"] for b in belgeler)
    print(f"{len(belgeler)} sayfa; türler:", dict(sorted(sayim.items())))
    print(f"HTML toplam {sum(len(b['html']) for b in belgeler) / 1e6:.2f} MB; gerçek metin {sum(len(b['gercek']) for b in belgeler) / 1e6:.2f} MB; PII yerleştirilen belge {sum(bool(b['pii']) for b in belgeler)}")
    bolum_cikarma(belgeler)
    bolum_dil(belgeler, rng)
    bolum_sezgisel(belgeler, rng)
    bolum_kalite(belgeler, rng)
    bolum_minhash_dogrulama(rng, sozluk)
    bolum_lsh(rng, sozluk)

    cur = [b for b in belgeler if not b["kara"]]
    adimlar = [("çekilen sayfa", belgeler), ("URL kara listesi sonrası", cur)]
    cur = [b for b in cur if b["dil_guven"] >= 0.65]
    adimlar.append(("dil güveni >= 0,65 sonrası", cur))
    cur = [b for b in cur if not b["ret"]]
    adimlar.append(("sezgisel süzgeç sonrası", cur))
    tutulan = bolum_tekillestirme(cur)
    adimlar.append(("tekilleştirme sonrası", tutulan))
    temiz = []
    for b in tutulan:
        m, _ = pii_maskele(b["metin_yogun"])
        temiz.append(dict(b, temiz=m))
    adimlar.append(("PII maskeleme sonrası", temiz))
    temiz = [b for b in temiz if b["kalite"] >= 3]
    adimlar.append(("kalite puanı >= 3 sonrası", temiz))
    baslik("7d. Hat: sayfadan temiz belgeye (sırayla süzme)")
    print("hat özeti:")
    for ad, liste in adimlar:
        print(f"  {ad:30s} {len(liste):5d} belge, {sum(len(b['metin_yogun'].split()) for b in liste):8,} sözcük")
    t_say = Counter(b["tur"] for b in temiz)
    print("temiz derlemin türleri:", dict(sorted(t_say.items())))
    bolum_pii(belgeler, rng)
    bolum_karisim()

    ham_en = [b["metin_ham"] for b in belgeler if b["dil_tahmin"] == "en"]
    temiz_en = [b["temiz"] for b in temiz if b["dil_tahmin"] == "en"]
    bolum_bulasma(temiz_en, en_dogr, rng)
    ham_ids = [tok.encode(m) for m in ham_en]
    temiz_ids = [tok.encode(m) for m in temiz_en]
    tum_ids = [tok.encode(b["temiz"]) for b in temiz]
    akis = bolum_paketleme(tum_ids)
    bolum_parca(akis, tum_ids, tok, [b["temiz"] for b in temiz])

    if "--cpu" in sys.argv:
        return
    bolum_butce(g.numel(g.GPT(**dict(CFG, V=1024))) - 1024 * CFG["d"])
    dogr = np.memmap(CIKTI / "0008_dogrulama.bin", dtype=np.uint16, mode="r")
    egit0 = np.memmap(CIKTI / "0008_egitim.bin", dtype=np.uint16, mode="r")
    dogr_W, egit_W = pencereler(dogr), pencereler(egit0)
    print(f"\n0008 verisi: eğitim {len(egit_W)} pencere, doğrulama {len(dogr_W)} pencere (T={T})")
    deney_hat(ham_ids, temiz_ids, dogr_W)
    deney_epoch(egit_W, dogr_W)
    deney_bulasma(egit_W[:1600], dogr_W)
    ciz()
    print(f"\nPNG: 0009_s_egrisi.png 0009_nokta_orani.png 0009_epoch_bulasma.png")
    print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB; toplam süre {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
