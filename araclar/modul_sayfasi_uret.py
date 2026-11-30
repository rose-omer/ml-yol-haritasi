"""Modül ders sayfalarını konu derslerinden üretir.

Kullanım:
    python araclar/modul_sayfasi_uret.py            # bütün aşamalar
    python araclar/modul_sayfasi_uret.py 3          # yalnız Aşama 3

Okur: asama-N/MUFREDAT.md (modüller ve konuları), asama-N/lessons/NNNN-….html (konu dersleri; değişmez).
Yazar: asama-N/modul-M.html. Modülün bütün konu dersleri varsa sayfa üretilir.
Sayfa: gezinme, başlık "Ders N.M — <Modül adı>", kazanımlar, "Bu derste" içindekiler, her konu
<section id="kK"> içinde tam içeriğiyle (h2 -> h3, h3 -> h4), gezinme.
Bir sayfada birden çok konu olduğu için her id ve ona giden gönderme "kK-" önekiyle benzersiz olur.
Konu metnindeki "Ders 4'te" gibi göndermeler çevrilir: aynı modülde "Konu k", başka modülde "Ders N.M".
"""
import html
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dizin_uret import KOK, asama_oku  # noqa: E402

MATHJAX = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js"
# Modül sayfasına özgü biçim (ders.css değişmez; konu sayfaları ve PNG önbelleği etkilenmez)
MODUL_CSS = ("section>h2{font-size:1.5rem;border-top:3px solid var(--vurgu)}"
             "section section>h3{font-size:1.2rem;margin:2rem 0 .6rem}"
             "h4{font-family:system-ui,-apple-system,\"Segoe UI\",sans-serif;font-size:1rem;margin:1.5rem 0 .4rem}"
             "[id$=\"-puan\"]{font-family:system-ui,sans-serif;font-weight:600}"
             ".kazanim ul{margin:.4rem 0 0;padding-left:1.2rem}")

# ---------------------------------------------------------------- "Ders N" göndermeleri
# Sayının okunuşunun son sözcüğü: (son ünlü, ünlüyle biter, sert ünsüzle biter)
_OKUNUS = {"0": ("ı", False, False), "1": ("i", False, False), "2": ("i", True, False), "3": ("ü", False, True),
           "4": ("ö", False, True), "5": ("e", False, True), "6": ("ı", True, False), "7": ("i", True, False),
           "8": ("i", False, False), "9": ("u", False, False)}
_ONLU = {"1": ("o", False, False), "2": ("i", True, False), "3": ("u", False, False), "4": ("ı", False, False),
         "5": ("i", False, False), "6": ("ı", True, False), "7": ("i", True, False), "8": ("e", False, True),
         "9": ("a", True, False)}  # on, yirmi, otuz, kırk, elli, altmış, yetmiş, seksen, doksan


def _okunus(sayi: str) -> tuple[str, bool, bool]:
    if len(sayi) >= 2 and sayi[-1] == "0" and sayi[-2] != "0":
        return _ONLU[sayi[-2]]
    return _OKUNUS[sayi[-1]]


def _A(v: str) -> str:
    return "e" if v in "eiöü" else "a"


def _I(v: str) -> str:
    return {"e": "i", "i": "i", "a": "ı", "ı": "ı", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}[v]


def ek_uyumla(ek: str, sayi: str) -> str:
    """Sayıya gelen eki ("te", "'daki", "ün" …) yeni sayının okunuşuna uyarlar. Tanınmayan ek olduğu gibi kalır."""
    v, unlu, sert = _okunus(sayi)
    D = "t" if sert else "d"
    if m := re.fullmatch(r"[dt][ae](.*)", ek):            # bulunma: da, deki, den, dadır, dakinin
        geri = m.group(1)
        if re.fullmatch(r"d[ıiuü]r", geri):
            geri = "d" + _I(_A(v)) + "r"
        elif geri == "n":
            geri = "n"
        return D + _A(v) + geri
    if re.fullmatch(r"y?[ae]", ek):                       # yönelme
        return ("y" if unlu else "") + _A(v)
    if re.fullmatch(r"n?[ıiuü]n", ek):                    # ilgi
        return ("n" if unlu else "") + _I(v) + "n"
    if re.fullmatch(r"y?[ıiuü]", ek):                     # belirtme
        return ("y" if unlu else "") + _I(v)
    return ek


_SAYI = r"\d{1,2}"
GONDERME = re.compile(rf"\bDers ({_SAYI}(?:(?:\s*[-–]\s*|,\s*|\s+ve\s+){_SAYI}(?![.,]\d))*)('[a-zçğıöşü]+)?")


def konu_haritasi(asama: dict) -> dict[int, tuple[int, int]]:
    """Ders sıra numarası -> (modül no, modül içindeki konu sırası)."""
    return {d["sira"]: (mo["no"], k) for mo in asama["moduller"] for k, d in enumerate(mo["dersler"], 1)}


def gonderme_cevir(metin: str, asama_no: int, modul_no: int, harita: dict) -> str:
    """Düz metindeki "Ders 4'te" göndermelerini modül düzenine çevirir."""
    def cevir(m):
        govde, ek = m.group(1), (m.group(2) or "")[1:]
        parcalar = re.split(r"(\s*[-–]\s*|,\s*|\s+ve\s+)", govde)
        sayilar, ayiricilar = parcalar[0::2], parcalar[1::2]
        if any(int(s) not in harita for s in sayilar):
            return m.group(0)
        if len(sayilar) == 1 and sayilar[0].startswith("0"):       # "Ders 01" (kapanış kutusu): kendi dersi
            mo, k = harita[int(sayilar[0])]
            son = str(k)
            yazi = f"Ders {asama_no}.{mo}, Konu {k}"
            return yazi + (f"'{ek_uyumla(ek, son)}" if ek else "")
        ogeler = []                                               # (tür, değer, önündeki ayırıcı)
        for i, s in enumerate(sayilar):
            mo, k = harita[int(s)]
            ogeler.append(("K", k, "") if mo == modul_no else ("D", mo, ""))
            if i:
                ogeler[-1] = ogeler[-1][:2] + (ayiricilar[i - 1],)
        # aralık (a-b): iki uç aynı modüldeyse konu aralığı, değilse modül aralığı
        birlesik = []
        for o in ogeler:
            if birlesik and re.fullmatch(r"\s*[-–]\s*", o[2]):
                a = birlesik[-1]
                if a[0] == o[0] == "K":
                    birlesik[-1] = ("KA", (a[1], o[1]), a[2])
                else:
                    ma = a[1] if a[0] == "D" else modul_no
                    mb = o[1] if o[0] == "D" else modul_no
                    birlesik[-1] = ("D", ma, a[2]) if ma == mb else ("DA", (ma, mb), a[2])
                continue
            if birlesik and o[0] == "D" and birlesik[-1][0] == "D" and birlesik[-1][1] == o[1]:
                continue                                          # aynı modül iki kez: bir kez yazılır
            birlesik.append(o)
        yazi, onceki_tur, son = "", None, ""
        for tur, deger, ayr in birlesik:
            ana = "K" if tur.startswith("K") else "D"
            yazi += ayr
            if ana != onceki_tur:
                yazi += "Konu " if ana == "K" else "Ders "
            if tur == "K":
                son = str(deger); yazi += son
            elif tur == "KA":
                son = str(deger[1]); yazi += f"{deger[0]}-{deger[1]}"
            elif tur == "D":
                son = str(deger); yazi += f"{asama_no}.{deger}"
            else:
                son = str(deger[1]); yazi += f"{asama_no}.{deger[0]}-{asama_no}.{deger[1]}"
            onceki_tur = ana
        return yazi + (f"'{ek_uyumla(ek, son)}" if ek else "")
    return GONDERME.sub(cevir, metin)


def html_gonderme_cevir(kaynak: str, asama_no: int, modul_no: int, harita: dict) -> str:
    """HTML'in yalnız düz metin kısımlarında çevirir; <pre>, <svg>, etiketler ve <title> değişmez."""
    parcalar = re.split(r"(<pre\b.*?</pre>|<svg\b.*?</svg>|<title>.*?</title>|<[^>]+>)", kaynak, flags=re.S)
    return "".join(p if i % 2 else gonderme_cevir(p, asama_no, modul_no, harita) for i, p in enumerate(parcalar))


# ---------------------------------------------------------------- konu içeriği
def konu_parcala(kaynak: str) -> tuple[str, str]:
    """Ders HTML'inden (kazanım iç HTML'i, gezinme ve başlık bölümü atılmış <main> içi)."""
    main = re.search(r"<main>(.*)</main>", kaynak, re.S).group(1)
    kaz = re.search(r'<p class="kazanim">(.*?)</p>', main, re.S)
    kazanim = re.sub(r"^\s*<strong>[^<]*</strong>\s*", "", kaz.group(1)).strip() if kaz else ""
    main = re.sub(r'<nav class="(ust|alt)">.*?</nav>', "", main, flags=re.S)
    main = re.sub(r"<header>.*?</header>", "", main, flags=re.S)
    return kazanim, main.strip()


def id_onekle(govde: str, onek: str) -> str:
    """Bütün id'leri ve onlara giden href="#…", xlink:href, url(#…) göndermelerini önekler."""
    idler = set(re.findall(r'\bid="([^"]+)"', govde))
    def ad(x):
        return f"{onek}-{x}" if x in idler else x
    govde = re.sub(r'\bid="([^"]+)"', lambda m: f'id="{ad(m.group(1))}"', govde)
    govde = re.sub(r'((?:xlink:)?href)="#([^"]+)"', lambda m: f'{m.group(1)}="#{ad(m.group(2))}"', govde)
    govde = re.sub(r"url\(#([^)]+)\)", lambda m: f"url(#{ad(m.group(1))})", govde)
    return govde


def baslik_indir(govde: str) -> str:
    """h2 -> h3, h3 -> h4, h4 -> h5 (tek geçişte)."""
    return re.sub(r"<(/?)h([2-5])\b", lambda m: f"<{m.group(1)}h{int(m.group(2)) + 1}", govde)


def bolum_sayfasi(a: dict, mo: dict, harita: dict) -> str:
    asama_no = a["no"]
    no = f"{asama_no}.{mo['no']}"
    kazanimlar, konular = [], []
    for k, d in enumerate(mo["dersler"], 1):
        kaynak = (KOK / f"asama-{asama_no}" / "lessons" / d["dosya"]).read_text(encoding="utf-8")
        kaynak = html_gonderme_cevir(kaynak, asama_no, mo["no"], harita)
        kazanim, govde = konu_parcala(kaynak)
        if kazanim:
            kazanimlar.append(kazanim)
        govde = baslik_indir(id_onekle(govde, f"k{k}"))
        # Konu sayfası lessons/ altında; modül sayfası bir üst klasörde: göreli kaynak yollarını düzelt.
        govde = re.sub(r'(src|href|srcset)="\.\./(?!\.\./)', r'\1="', govde)
        # Başka aşamaya gönderme: lessons/'tan ../../asama-N/, modül sayfasından ../asama-N/.
        govde = re.sub(r'(src|href)="\.\./\.\./(asama-\d)', r'\1="../\2', govde)
        # Aynı aşamanın başka konu dersine bağlantı: lessons/ altına.
        govde = re.sub(r'href="(\d{4}-[a-z0-9-]+\.html)', r'href="lessons/\1', govde)
        konular.append(f'<section id="k{k}">\n<h2>{k}. {html.escape(d["ad"])}</h2>\n{govde}\n</section>')

    onceki = next((x for x in a["moduller"] if x["no"] == mo["no"] - 1), None)
    sonraki = next((x for x in a["moduller"] if x["no"] == mo["no"] + 1
                    and x["dersler"] and all(d["hazir"] for d in x["dersler"])), None)  # yazılmamışa bağlanma
    gez = [f'<a href="index.html">← Aşama {asama_no} sayfası</a>']
    gez.append(f'<a href="{onceki["sayfa"]}">← Ders {asama_no}.{onceki["no"]}: {html.escape(onceki["ad"])}</a>'
               if onceki else "<span></span>")
    gez.append(f'<a href="{sonraki["sayfa"]}">Ders {asama_no}.{sonraki["no"]}: {html.escape(sonraki["ad"])} →</a>'
               if sonraki else "<span></span>")
    nav = "".join(gez)

    icindekiler = "".join(f'<li><a href="#k{k}">{html.escape(d["ad"])}</a></li>'
                          for k, d in enumerate(mo["dersler"], 1))
    kaz = "".join(f"<li>{x}</li>" for x in kazanimlar)
    baslik = f"Ders {no} — {mo['ad']}"
    varlik = "assets" if asama_no == 3 else "../asama-3/assets"  # ortak biçim dosyaları Aşama 3'te
    return f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(baslik)}</title>
<link rel="stylesheet" href="{varlik}/ders.css">
<style>{MODUL_CSS}</style>
<script src="{varlik}/ders.js"></script>
<script defer src="{MATHJAX}"></script>
</head>
<body>
<main>

<nav class="ust">{nav}</nav>

<header>
  <p class="modul">Aşama {asama_no} · Ders {no} / {len(a["moduller"])} · {len(mo["dersler"])} konu</p>
  <h1>{html.escape(baslik)}</h1>
  <div class="kazanim"><strong>Bu dersin sonunda:</strong><ul>{kaz}</ul></div>
</header>

<section id="icindekiler">
  <h2>Bu derste</h2>
  <ol>{icindekiler}</ol>
</section>

{chr(10).join(konular)}

<nav class="alt">{nav}</nav>

</main>
</body>
</html>
"""


def main() -> None:
    asamalar = [int(x) for x in sys.argv[1:]] or range(1, 10)
    for n in asamalar:
        a = asama_oku(n)
        harita = konu_haritasi(a)
        for mo in a["moduller"]:
            if not mo["dersler"] or not all(d["hazir"] for d in mo["dersler"]):
                continue
            yol = KOK / f"asama-{n}" / mo["sayfa"]
            yol.write_text(bolum_sayfasi(a, mo, harita), encoding="utf-8", newline="\n")
            print(f"{yol.relative_to(KOK)}: {len(mo['dersler'])} konu")


if __name__ == "__main__":
    main()
