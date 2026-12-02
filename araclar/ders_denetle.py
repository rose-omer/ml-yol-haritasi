"""Ders HTML'inin mekanik denetimi (LLM gerekmez).

Kullanım:
    python araclar/ders_denetle.py <aşama> <ders_no> [<ders_no> ...]
    örnek: python araclar/ders_denetle.py 7 0008

Denetler:
- <title> "Ders NN" içeriyor mu
- 10 bölüm id'si var ve sırası doğru mu
- MathJax ayraçları dengeli mi (\\( \\) ve \\[ \\]); çift \\mathcal yok mu
- Her <pre><code> bloğunun satırları kod dosyalarında (kod/NNNN_*.py) geçiyor mu
- Her <pre class="cikti"> bloğu kod/cikti/NNNN_cikti.txt içinde geçiyor mu (dosya varsa)
- <img src> ve srcset dosyaları var mı
- Her .quiz'de data-dogru, düğme sayısından küçük mü; en az 5 soru var mı
- Metinde "Claude" geçmiyor mu
Çıkış kodu: hata varsa 1.
"""
import glob
import html
import re
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
BOLUMLER = ["hatirla", "neden", "sezgi", "matematik", "ornek", "kod",
            "hatalar", "sinav", "alistirma", "kaynak"]


def metin(s: str) -> str:
    """HTML parçasını düz metne çevirir (etiketleri atar, varlıkları çözer)."""
    return html.unescape(re.sub(r"<[^>]+>", "", s))


def normal(s: str) -> str:
    return "\n".join(l.rstrip() for l in s.replace("\r\n", "\n").strip().split("\n"))


def denetle(asama: int, no: str) -> list[str]:
    hatalar, uyarilar = [], []
    ders_d = KOK / f"asama-{asama}" / "lessons"
    dosyalar = sorted(ders_d.glob(f"{no}-*.html"))
    if not dosyalar:
        return [f"HATA ders dosyası yok: {ders_d}/{no}-*.html"]
    ders = dosyalar[0]
    h = ders.read_text(encoding="utf-8")

    t = re.search(r"<title>(.*?)</title>", h, re.S)
    if not t or not re.search(rf"Ders 0*{int(no)}\b", t.group(1)):
        hatalar.append(f"başlık 'Ders {int(no)}' içermiyor: {t.group(1) if t else 'yok'}")

    idler = re.findall(r'<section id="([a-z]+)"', h)
    eksik = [b for b in BOLUMLER if b not in idler]
    if eksik:
        hatalar.append(f"eksik bölüm: {eksik}")
    elif [i for i in idler if i in BOLUMLER] != BOLUMLER:
        hatalar.append(f"bölüm sırası yanlış: {idler}")

    # MathJax: <pre>, <script>, <svg> dışında say
    govde = re.sub(r"<(pre|script|style)\b.*?</\1>", "", h, flags=re.S)
    for a, k in [(r"\(", r"\)"), (r"\[", r"\]")]:
        g2 = govde.replace(r"\\[", "")  # \\[2mm] gibi satır sonu aralığı ayraç değildir
        na, nk = g2.count(a), g2.count(k)
        if na != nk:
            hatalar.append(f"MathJax ayraç dengesiz {a} {na} / {k} {nk}")
    if re.search(r"\\mathcal\s*\\mathcal", h):
        hatalar.append("çift \\mathcal")

    # Kod blokları
    kod_dosyalari = sorted((KOK / f"asama-{asama}" / "kod").glob(f"{no}_*.py"))
    kod_metni = "\n".join(p.read_text(encoding="utf-8") for p in kod_dosyalari)
    if not kod_dosyalari:
        uyarilar.append("kod dosyası yok (kod/NNNN_*.py)")
    kod_bolum = re.search(r'<section id="kod">(.*?)</section>', h, re.S)
    kod_html = kod_bolum.group(1) if kod_bolum else ""
    if kod_bolum and "<pre" not in kod_html:
        hatalar.append("kod bölümünde hiç <pre> bloğu yok")
    yer = re.findall(r"<!--\s*[A-ZÇĞİÖŞÜ_-]{3,}\s*-->|@@[A-Z_0-9]+@@", h)
    if yer:
        hatalar.append(f"doldurulmamış yer tutucu: {sorted(set(yer))}")
    for i, blok in enumerate(re.findall(r"<pre>\s*<code[^>]*>(.*?)</code>\s*</pre>", kod_html, re.S), 1):
        satirlar = [l.strip() for l in metin(blok).split("\n") if l.strip()]
        if not satirlar or not kod_metni:
            continue
        # Komut satırı blokları (python ..., pip ...) dışında satırların %90'ı dosyada olmalı
        if all(re.match(r"^(\$|python|pip|git|nvcc|nsys|ncu|trtexec|colmap|\./|cd |set |export |asama-|C:|[A-Za-z_\/.-]+\.exe)", s) or ".exe" in s for s in satirlar):
            continue
        # Python olmayan bloklar (Markdown şablonu, kabuk betiği, kontrol listesi) atlanır
        pyli = sum(bool(re.search(r"^(import |from |def |class |for |if |return |print\(|[A-Za-z_][\w.\[\], ]*\s*=)", s)) for s in satirlar)
        if pyli < 0.3 * len(satirlar):
            continue
        yok = [s for s in satirlar if s not in kod_metni]
        if len(yok) > 0.1 * len(satirlar):
            hatalar.append(f"kod bloğu {i}: {len(yok)}/{len(satirlar)} satır dosyada yok (ilk: {yok[0][:60]!r})")

    # Çıktı blokları
    cikti_d = KOK / f"asama-{asama}" / "kod" / "cikti"
    cikti_f = cikti_d / f"{no}_cikti.txt"
    bloklar = re.findall(r'<pre class="cikti">(.*?)</pre>', h, re.S)
    if bloklar and cikti_f.exists():
        gercek = normal(cikti_f.read_text(encoding="utf-8", errors="replace"))
        for i, b in enumerate(bloklar, 1):
            ders_c = normal(metin(b))
            if ders_c and ders_c not in gercek:
                # süre satırları değişebilir: süre içermeyen satırları karşılaştır
                sabit = [l for l in ders_c.split("\n")
                         if l.strip() and not re.search(r"(\bms\b|\bsn\b|\bs\b|saniye|süre|zaman|it/s|GB/s|TFLOP)", l)]
                yok = [l for l in sabit if l not in gercek]
                if yok:
                    hatalar.append(f"çıktı bloğu {i}: {len(yok)} satır son çalıştırmada yok (ilk: {yok[0][:60]!r})")
    elif bloklar:
        uyarilar.append(f"{cikti_f.name} yok: çıktı blokları karşılaştırılamadı")

    # Görseller
    for src in re.findall(r'<(?:img|source)[^>]*?(?:src|srcset)="([^"]+)"', h):
        if src.startswith(("http", "data:", "#")):
            continue
        if not (ders.parent / src).resolve().exists():
            hatalar.append(f"görsel yok: {src}")

    # Sınav
    quizler = re.findall(r'<div class="quiz" data-dogru="(\d+)">(.*?)</div>\s*(?=<div class="quiz"|<p id=|</section>)', h, re.S)
    if len(quizler) < 5:
        n = len(re.findall(r'class="quiz"', h))
        if n < 5:
            hatalar.append(f"sınav sorusu {n} (en az 5)")
    for i, (d, ic) in enumerate(quizler, 1):
        n = ic.count("<button")
        if n and int(d) >= n:
            hatalar.append(f"sınav {i}: data-dogru={d}, düğme {n}")

    if re.search(r"\bClaude\b", metin(govde)):
        hatalar.append("metinde 'Claude' geçiyor")

    return [f"HATA {x}" for x in hatalar] + [f"UYARI {x}" for x in uyarilar]


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    asama = int(sys.argv[1])
    kotu = False
    for no in sys.argv[2:]:
        sonuc = denetle(asama, no.zfill(4))
        durum = "GEÇTİ" if not any(s.startswith("HATA") for s in sonuc) else "KALDI"
        kotu |= durum == "KALDI"
        print(f"[{asama}.{no}] {durum}")
        for s in sonuc:
            print("   ", s)
    return 1 if kotu else 0


if __name__ == "__main__":
    sys.exit(main())
