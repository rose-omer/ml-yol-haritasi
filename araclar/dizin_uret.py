"""Sitenin ana sayfasını ve aşama dizinlerini müfredatlardan üretir.

Kullanım:
    python araclar/dizin_uret.py

Okur: README.md (aşama hedefleri), asama-N/MUFREDAT.md, asama-N/lessons/.
Yazar: index.html (ana sayfa) ve asama-N/index.html (Aşama 3 hariç: onun dizini elle yazıldı).
Biçim: asama-3/assets/ders.css; formüller MathJax ile.
"""
import html
import pathlib
import re

KOK = pathlib.Path(__file__).resolve().parent.parent
DEPO = "https://github.com/rose-omer/ml-yol-haritasi"
PORTFOLYO = "https://rose-omer.github.io/#/dersler"
MEDIUM = "https://medium.com/@omersofware"
ELLE_DIZIN = {3}

BASLIK = re.compile(r"^# Aşama (\d+) müfredatı — (.+)$")
MODUL = re.compile(r"^## Modül \d+ — (.+)$")
DERS = re.compile(r"^### (\d{4})-([a-z0-9-]+)\.html — (.+)$")


def satir_ici(metin: str) -> str:
    """Kapsam metnini HTML'e çevirir: kaçış, `kod`, \\( \\) formülleri olduğu gibi kalır."""
    parcalar = re.split(r"(`[^`]+`)", metin)
    cikti = []
    for p in parcalar:
        if p.startswith("`") and p.endswith("`") and len(p) > 1:
            cikti.append(f"<code>{html.escape(p[1:-1])}</code>")
        else:
            cikti.append(html.escape(p, quote=False))
    return "".join(cikti)


def hedef_oku(no: int) -> str:
    readme = (KOK / "README.md").read_text(encoding="utf-8")
    m = re.search(rf"^## Aşama {no} — .*?$(.*?)(?=^## )", readme, re.M | re.S)
    if not m:
        return ""
    h = re.search(r"^\*\*Hedef:\*\*\s*(.+)$", m.group(1), re.M)
    return h.group(1).strip() if h else ""


def asama_oku(no: int) -> dict:
    satirlar = (KOK / f"asama-{no}" / "MUFREDAT.md").read_text(encoding="utf-8").splitlines()
    m = BASLIK.match(satirlar[0])
    asama = {"no": no, "ad": m.group(2).strip(), "moduller": [], "hedef": hedef_oku(no)}
    son = None
    for s in satirlar[1:]:
        if s.startswith("## Kapsam eşlemesi"):
            break
        if mm := MODUL.match(s):
            asama["moduller"].append({"ad": mm.group(1).strip(), "dersler": []})
            son = None
        elif md := DERS.match(s):
            dosya = f"{md.group(1)}-{md.group(2)}.html"
            son = {
                "sira": int(md.group(1)),
                "dosya": dosya,
                "ad": md.group(3).strip(),
                "hazir": (KOK / f"asama-{no}" / "lessons" / dosya).exists(),
                "kapsam": "",
            }
            asama["moduller"][-1]["dersler"].append(son)
        elif son is not None and s.startswith("Kapsam:"):
            son["kapsam"] = s[len("Kapsam:"):].strip()
    asama["ders"] = sum(len(mo["dersler"]) for mo in asama["moduller"])
    asama["hazir"] = sum(d["hazir"] for mo in asama["moduller"] for d in mo["dersler"])
    return asama


def sayfa(baslik: str, css: str, govde: str) -> str:
    return f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(baslik)}</title>
<link rel="stylesheet" href="{css}">
<script>window.MathJax = {{ tex: {{ inlineMath: [['\\\\(', '\\\\)']], displayMath: [['\\\\[', '\\\\]']] }}, svg: {{ fontCache: 'global' }} }};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js"></script>
</head>
<body>
<main>
{govde}
</main>
</body>
</html>
"""


def kod_ayir(kapsam: str) -> tuple[str, str]:
    """'… Kod: …' kısmını ayırır."""
    m = re.search(r"\s*\bKod:\s*(.*)$", kapsam)
    if not m:
        return kapsam, ""
    return kapsam[: m.start()].strip(), m.group(1).strip()


def asama_sayfasi(a: dict, onceki: dict | None, sonraki: dict | None) -> str:
    gez = ['<a href="../index.html">← Tüm aşamalar</a>']
    if onceki:
        gez.append(f'<a href="../asama-{onceki["no"]}/index.html">Aşama {onceki["no"]}</a>')
    if sonraki:
        gez.append(f'<a href="../asama-{sonraki["no"]}/index.html">Aşama {sonraki["no"]} →</a>')
    nav = "<nav class=\"ust\">" + "".join(gez) + "</nav>"

    durum = (
        f"Bu aşamanın {a['ders']} dersinden {a['hazir']} tanesi yazıldı."
        if a["hazir"]
        else "Bu aşamanın dersleri hazırlanıyor. Aşağıda her dersin adı ve derste işlenecek konuların tam listesi var."
    )
    parcalar = [
        nav,
        "<header>",
        f'  <p class="modul">Aşama {a["no"]} · {a["ders"]} ders · {len(a["moduller"])} modül</p>',
        f"  <h1>{html.escape(a['ad'])}</h1>",
    ]
    if a["hedef"]:
        parcalar.append(f'  <p class="kazanim"><strong>Hedef:</strong> {satir_ici(a["hedef"])}</p>')
    parcalar += [
        "</header>",
        f'<p class="kutu">{durum} Bir dersin kapsamını görmek için adına tıkla.</p>',
        "<p>"
        f'<a href="{DEPO}/blob/main/asama-{a["no"]}/MUFREDAT.md">Müfredat (GitHub)</a> · '
        f'<a href="{DEPO}">Yol haritası</a> · '
        f'<a href="{PORTFOLYO}">İlerleme sayfası</a> · '
        f'<a href="{MEDIUM}">Medium</a>'
        "</p>",
    ]
    for i, mo in enumerate(a["moduller"], 1):
        parcalar.append(f'<h2 id="modul-{i}">Modül {i} — {html.escape(mo["ad"])}</h2>')
        for d in mo["dersler"]:
            no = f'{a["no"]}.{d["sira"]:02d}'
            kapsam, kod = kod_ayir(d["kapsam"])
            durum_etiket = "yazıldı" if d["hazir"] else "hazırlanıyor"
            ad = html.escape(d["ad"])
            baglanti = f' · <a href="lessons/{d["dosya"]}">dersi aç</a>' if d["hazir"] else ""
            parcalar.append(
                f'<details id="d{d["sira"]:02d}"><summary><span class="no">{no}</span> {ad} '
                f'<span class="soluk">· {durum_etiket}</span></summary>'
                f'<p><strong>Kapsam:</strong> {satir_ici(kapsam)}</p>'
                + (f"<p><strong>Kod:</strong> {satir_ici(kod)}</p>" if kod else "")
                + (f"<p>{baglanti[3:]}</p>" if baglanti else "")
                + "</details>"
            )
    parcalar.append(f'<nav class="alt">{"".join(gez)}</nav>')
    return sayfa(f"Aşama {a['no']} — {a['ad']}", "../asama-3/assets/ders.css", "\n".join(parcalar))


def ana_sayfa(asamalar: list[dict]) -> str:
    toplam = sum(a["ders"] for a in asamalar)
    hazir = sum(a["hazir"] for a in asamalar)
    modul = sum(len(a["moduller"]) for a in asamalar)
    satirlar = [
        "<header>",
        f'  <p class="modul">{len(asamalar)} aşama · {modul} modül · {toplam} ders</p>',
        "  <h1>Derin Öğrenme Türkçe</h1>",
        '  <p class="kazanim">Makine öğrenmesi, yapay zekâ ve görüntü işleme için ileri düzey, Türkçe, baştan anlatan ders dizisi. '
        "Her ders formül, şekil, sıfırdan kod ve sınavla gelir; her ders Medium'da yazı olarak da yayımlanır.</p>",
        "</header>",
        f'<p class="kutu">{toplam} dersten {hazir} tanesi yazıldı. Önerilen başlangıç Aşama 3; Aşama 1 gerektikçe, Aşama 2 paralel çalışılır.</p>',
        "<p>"
        f'<a href="{DEPO}">Yol haritası (GitHub)</a> · '
        f'<a href="{PORTFOLYO}">İlerleme sayfası</a> · '
        f'<a href="{MEDIUM}">Medium</a>'
        "</p>",
        "<h2>Aşamalar</h2>",
        '<ul class="dersler">',
    ]
    for a in asamalar:
        durum = f'{a["hazir"]}/{a["ders"]} ders yazıldı' if a["hazir"] else f'{a["ders"]} ders · hazırlanıyor'
        satirlar.append(
            f'<li><span class="no">{a["no"]}</span>'
            f'<a href="asama-{a["no"]}/index.html">{html.escape(a["ad"])}</a>'
            f'<span class="soluk" style="margin-left:auto">{durum}</span></li>'
        )
    satirlar.append("</ul>")
    return sayfa("Derin Öğrenme Türkçe — Yol haritası", "asama-3/assets/ders.css", "\n".join(satirlar))


def main() -> None:
    asamalar = [asama_oku(n) for n in range(1, 10)]
    for i, a in enumerate(asamalar):
        if a["no"] in ELLE_DIZIN:
            continue
        onceki = asamalar[i - 1] if i > 0 else None
        sonraki = asamalar[i + 1] if i + 1 < len(asamalar) else None
        (KOK / f"asama-{a['no']}" / "index.html").write_text(
            asama_sayfasi(a, onceki, sonraki), encoding="utf-8", newline="\n"
        )
    (KOK / "index.html").write_text(ana_sayfa(asamalar), encoding="utf-8", newline="\n")
    print(f"ana sayfa + {len(asamalar) - len(ELLE_DIZIN)} aşama dizini yazıldı; {sum(a['ders'] for a in asamalar)} ders")


if __name__ == "__main__":
    main()
