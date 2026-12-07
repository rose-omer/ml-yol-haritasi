"""Ders 0001 - Üç geçişli makale okuma: sayısal denetimler.

1. Hata çubuğu okuma: ConvNeXt Tablo 10 (Ek C), çekirdek boyutu satırları.
2. Haftalık okuma bütçesi: üç geçişin dakika hesabı.
3. Ortak kaynak bulma: elle örnekteki küçük üç kaynakça.
4. Ortak kaynak bulma: Swin, MAE ve ConvNeXt kaynakçaları (PDF metninden).
Çıktı: kod/cikti/0001_ortak_kaynak.png
"""
import re
import unicodedata
from collections import Counter, defaultdict
from math import sqrt, floor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parents[2]          # ml-yol-haritasi/
METIN = KOK / "asama-5" / "kaynaklar" / "metin"
CIKTI = Path(__file__).resolve().parent / "cikti"


# ---------------------------------------------------------------- 1. hata çubuğu
def hata_cubugu():
    print("=== 1. Hata çubuğu: ConvNeXt Tablo 10, çekirdek boyutu (n = 3 tohum) ===")
    n = 3
    satir = [("3x3", 79.92, 0.08), ("5x5", 80.35, 0.08), ("7x7", 80.57, 0.14),
             ("9x9", 80.57, 0.06), ("11x11", 80.47, 0.11)]
    for ad, ort, s in satir:
        print(f"{ad:>6}: ort = {ort:.2f}  s = {s:.2f}  SE = s/sqrt(3) = {s / sqrt(n):.4f}")
    print("komşu satır farkı / farkın standart hatası (kaba eşik: |oran| >= 2):")
    for (a1, m1, s1), (a2, m2, s2) in zip(satir, satir[1:]):
        fark = m2 - m1
        se = sqrt(s1 ** 2 / n + s2 ** 2 / n)
        oran = fark / se
        karar = "ayırt edilir" if abs(oran) >= 2 else "ayırt edilemez"
        print(f"  {a1:>5} -> {a2:<5} fark = {fark:+.2f}  SE_fark = {se:.4f}  oran = {oran:+.2f}  {karar}")
    # tablo s'yi n ile bölünmüş (yanlı) hesaplamışsa n-1'li s, sqrt(n/(n-1)) kat büyüktür
    duz = sqrt(n / (n - 1))
    oran57 = (80.57 - 80.35) / sqrt(0.08 ** 2 / n + 0.14 ** 2 / n)
    print(f"s n ile hesaplandıysa düzeltme çarpanı sqrt(3/2) = {duz:.4f}; "
          f"5x5 -> 7x7 oranı {oran57:.2f} / {duz:.4f} = {oran57 / duz:.2f} olur")


# ---------------------------------------------------------------- 2. bütçe
def butce():
    print("\n=== 2. Haftalık okuma bütçesi ===")
    t1, t2 = 10, 60                       # dakika: 1. geçiş (üst sınır), 2. geçiş
    for etiket, t3, Tmax in [("yeni okur", 240, 420), ("deneyimli okur", 60, 420)]:
        n3, n2 = 1, 2
        kalan = Tmax - n3 * t3 - n2 * t2
        n1 = floor(kalan / t1)
        T = n1 * t1 + n2 * t2 + n3 * t3
        print(f"{etiket}: Tmax = {Tmax} dk, t3 = {t3} dk -> n1 = floor({kalan}/{t1}) = {n1}, "
              f"T = {n1}*{t1} + {n2}*{t2} + {n3}*{t3} = {T} dk ({T / 60:.2f} saat)")
        print(f"  3. geçişin payı: {n3 * t3 / T:.3f}   yıllık (48 hafta): {48 * T / 60:.0f} saat")


# ---------------------------------------------------------------- 3. küçük örnek
def kucuk_ornek():
    print("\n=== 3. Elle örnek: üç küçük kaynakça ===")
    kaynakca = {"A": {"R1", "R2", "R3", "R4"},
                "B": {"R2", "R3", "R5"},
                "C": {"R3", "R4", "R5", "R6"}}
    say = Counter(r for k in kaynakca.values() for r in k)
    for r in sorted(say):
        print(f"  {r}: {say[r]} kaynakçada")
    print("  üçünde ortak:", sorted(r for r, c in say.items() if c == 3))
    print("  tam ikisinde :", sorted(r for r, c in say.items() if c == 2))
    print("  birleşim boyutu:", len(say))


# ---------------------------------------------------------------- 4. gerçek kaynakçalar
def kaynakca_girdileri(yol):
    """'References' başlığından sonra [1], [2], ... sırasıyla girdileri ayırır."""
    t = yol.read_text(encoding="utf-8", errors="replace").replace("\x00", "")
    t = re.sub(r"\n=== SAYFA \d+ ===\n", "\n", t)          # sayfa işaretlerini at
    bas = [m.end() for m in re.finditer(r"\n(?:References|REFERENCES)\s*\n", t)][-1]
    s = t[bas:]
    konum, k, p = [], 1, 0
    while True:                                           # numaraları sırayla ara
        m = re.search(r"(?:^|\n)\[%d\]\s" % k, s[p:])
        if not m:
            break
        konum.append(p + m.start())
        p += m.end()
        k += 1
    girdiler = []
    for i, a in enumerate(konum):
        son = i + 1 == len(konum)
        g = s[a:konum[i + 1]] if not son else s[a:a + 600]
        if son:
            g = re.split(r"\n\s*\n", g.strip())[0]           # son girdi boş satırda biter
        g = re.sub(r"^\s*\[\d+\]\s*", "", g)
        g = re.sub(r"\n\d+(?:\s*\n|$)", "\n", g)            # yalnız sayı olan satır (sayfa no)
        g = re.sub(r"-\n(?=[a-z])", "", g)                   # satır sonu tirelemesi
        g = re.sub(r"-\n(?=[A-Z])", "-", g)
        girdiler.append(re.sub(r"\s+", " ", g).strip())
    return girdiler


def sade(x):
    x = re.sub(r"[´`¨˜ˆ]", "", x)                            # PDF'te ayrık aksan işaretleri
    x = unicodedata.normalize("NFKD", x)
    return "".join(c for c in x if not unicodedata.combining(c))


def coz(g):
    """Girdi -> yazarlar, başlık, anahtar (ilk yazar, başlığın ilk 3 kelimesi), yıl."""
    g = sade(g)
    m = re.search(r"(?<=[a-z}])\.\s", g)                    # küçük harften sonraki ilk nokta
    if not m:
        return None
    yazar, kalan = g[:m.start()], g[m.end():]
    if ":" in yazar or "http" in g:
        return None                                       # URL içeren girdi: web sayfası, depo vb.
    adlar = []
    for ad in re.split(r",\s*(?:and\s+)?|\s+and\s+", yazar):
        tok = re.findall(r"[A-Za-z][A-Za-z'\-]*", ad.replace("et al", ""))
        if len(tok) >= 2:
            adlar.append(f"{tok[0][0]}. {tok[-1]}")         # "Kaiming He" -> "K. He"
    if not adlar:
        return None                                       # tek kelimelik yazar ("Anonymous")
    baslik = re.split(r"[.?]\s", kalan)[0]
    kel = [re.sub(r"[^a-z0-9]", "", w.lower()) for w in baslik.split()]
    kel = [w for w in kel if w][:3]
    yillar = re.findall(r"(?<!\d)(19[5-9]\d|20[0-2]\d)(?!\d)", re.sub(r"\d{4}\.\d{4,5}", "", g))
    return {"adlar": adlar, "baslik": baslik, "anahtar": (adlar[0].lower(), " ".join(kel)),
            "yil": yillar[-1] if yillar else "?"}


def gercek_kaynakcalar():
    print("\n=== 4. Gerçek kaynakçalar: Swin, MAE, ConvNeXt ===")
    makale = {"Swin (2103.14030)": "2103.14030", "MAE (2111.06377)": "2111.06377",
              "ConvNeXt (2201.03545)": "2201.03545"}
    kum = {}
    for ad, kimlik in makale.items():
        G = kaynakca_girdileri(METIN / f"{kimlik}.txt")
        cozulen = [c for c in map(coz, G) if c]
        kum[ad] = {c["anahtar"]: c for c in cozulen}
        print(f"{ad:<22} girdi = {len(G):3d}  yazarlı = {len(cozulen):3d}  "
              f"tekil anahtar = {len(kum[ad]):3d}")
    beklenen = {"Swin (2103.14030)": 85, "MAE (2111.06377)": 72, "ConvNeXt (2201.03545)": 92}
    print("denetim: girdi sayısı = son kaynak numarası ->",
          all(len(kaynakca_girdileri(METIN / f"{makale[a]}.txt")) == n for a, n in beklenen.items()))

    say = Counter(k for d in kum.values() for k in d)
    uc = sorted(k for k, c in say.items() if c == 3)
    iki = sorted(k for k, c in say.items() if c == 2)
    print(f"birleşim = {len(say)}  üçünde ortak = {len(uc)}  tam ikisinde = {len(iki)}  "
          f"yalnız birinde = {sum(1 for c in say.values() if c == 1)}")
    adlar = list(kum)
    print("Venn bölgeleri (yalnız o makale(ler)de):")
    for i, a in enumerate(adlar):
        yalniz = sum(1 for k, c in say.items() if c == 1 and k in kum[a])
        print(f"  yalnız {a.split()[0]:<9}: {yalniz}")
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = adlar[i], adlar[j]
            ikili = sum(1 for k in iki if k in kum[a] and k in kum[b])
            print(f"  {a.split()[0]} + {b.split()[0]}: {ikili}")
    print("üç makalenin ortak kaynakları:")
    for k in uc:
        yillar = sorted({d[k]["yil"] for d in kum.values()})
        ilk = next(iter(kum.values()))[k]
        print(f"  {ilk['adlar'][0]:<15} {ilk['baslik'][:58]:<58} yıl: {'/'.join(yillar)}")
    farkli_yil = [k for k in uc + iki if len({d[k]["yil"] for d in kum.values() if k in d}) > 1]
    print(f"ortak kaynaklardan yılı kaynakçalar arasında farklı yazılan: {len(farkli_yil)}")
    # yıl anahtarıyla eşleştirseydik ne olurdu?
    # küme üyeliğiyle say: bir kaynakçada aynı (yazar, yıl) iki kez geçse de 1 sayılır
    kum_yil = {a: {(c["adlar"][0], c["yil"]) for c in d.values()} for a, d in kum.items()}
    say_yil = Counter(k for v in kum_yil.values() for k in v)
    uc_yil = {k for k, c in say_yil.items() if c == 3}
    kacan = [k for k in uc if not all((d[k]["adlar"][0], d[k]["yil"]) in uc_yil for d in kum.values())]
    tutan = {(d[k]["adlar"][0], d[k]["yil"]) for k in uc if k not in kacan for d in kum.values()}
    print(f"(ilk yazar, yıl) anahtarıyla üçünde ortak = {len(uc_yil)}")
    print(f"  kaçırılan gerçek ortak ({len(kacan)}):",
          ", ".join(next(iter(kum.values()))[k]["baslik"][:24].rstrip() for k in kacan))
    for k in sorted(uc_yil - tutan):                      # üçünde eşleşen ama aynı makale olmayan
        print(f"  sahte ortak {k[0]} {k[1]}:", " / ".join(
            c["baslik"][:24].rstrip() for d in kum.values() for c in d.values() if (c["adlar"][0], c["yil"]) == k))

    # tekrarlanan yazar adları: birleşimdeki tekil makaleler üzerinden
    tekil = {}
    for d in kum.values():
        for k, c in d.items():
            tekil.setdefault(k, c)
    yazar_say = Counter(a for c in tekil.values() for a in set(c["adlar"]))
    esik = yazar_say.most_common(10)[-1][1]               # 10. yazarın sayısı; eşitler de girer
    ust = sorted(((a, c) for a, c in yazar_say.items() if c >= esik), key=lambda x: (-x[1], x[0]))
    print(f"birleşimde en çok geçen yazarlar (tekil makale sayısı >= {esik}, eşitler dahil):")
    for a, c in ust:
        print(f"  {a:<15} {c}")
    return say, ust


def ciz(say, ust):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    dag = Counter(say.values())
    x = [1, 2, 3]
    a1.bar(x, [dag[i] for i in x], color=["#9aa5b1", "#4c78a8", "#e45756"])
    for i in x:
        a1.text(i, dag[i] + 2, str(dag[i]), ha="center")
    a1.set_ylim(0, max(dag.values()) * 1.12)
    a1.set_xticks(x, ["1 makalede", "2 makalede", "3 makalede"])
    a1.set_ylabel("kaynak sayısı")
    a1.set_title("Swin, MAE, ConvNeXt kaynakçalarının örtüşmesi")
    ust = ust[::-1]
    a2.barh([a for a, _ in ust], [c for _, c in ust], color="#4c78a8")
    a2.set_xlabel("birleşimde tekil makale sayısı")
    a2.set_title("En sık geçen yazarlar")
    fig.tight_layout()
    CIKTI.mkdir(exist_ok=True)
    fig.savefig(CIKTI / "0001_ortak_kaynak.png", dpi=120)
    print("\nkaydedildi: kod/cikti/0001_ortak_kaynak.png")


if __name__ == "__main__":
    hata_cubugu()
    butce()
    kucuk_ornek()
    s, y = gercek_kaynakcalar()
    ciz(s, y)
