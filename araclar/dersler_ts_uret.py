"""Portfolyonun Dersler sayfası için veri dosyasını müfredatlardan üretir.

Kullanım:
    python araclar/dersler_ts_uret.py <portfolyo_deposu>

Okur: asama-1..9/MUFREDAT.md (aşama adı, modüller, dersler), asama-N/lessons/ (ders yazıldı mı).
Yazar: <portfolyo_deposu>/dersler.ts (üretilen dosya; elle düzenlenmez).
Kurs bilgisi ve Medium bağlantıları ayrı dosyada durur: <portfolyo_deposu>/dersler-elle.ts (elle düzenlenir).
"""
import json
import pathlib
import re
import sys

KOK = pathlib.Path(__file__).resolve().parent.parent
SITE = "https://rose-omer.github.io/ml-yol-haritasi"

BASLIK = re.compile(r"^# Aşama (\d+) müfredatı — (.+)$")
MODUL = re.compile(r"^## Modül \d+ — (.+)$")
DERS = re.compile(r"^### (\d{4})-([a-z0-9-]+)\.html — (.+)$")


def asama_oku(no: int) -> dict:
    dosya = KOK / f"asama-{no}" / "MUFREDAT.md"
    satirlar = dosya.read_text(encoding="utf-8").splitlines()
    m = BASLIK.match(satirlar[0])
    if not m or int(m.group(1)) != no:
        raise SystemExit(f"{dosya}: ilk satır '# Aşama {no} müfredatı — …' değil")
    asama = {"no": no, "ad": m.group(2).strip(), "moduller": []}
    beklenen = 1
    for s in satirlar[1:]:
        if s.startswith("## Kapsam eşlemesi"):
            break
        if mm := MODUL.match(s):
            asama["moduller"].append({"ad": mm.group(1).strip(), "dersler": []})
        elif md := DERS.match(s):
            if not asama["moduller"]:
                raise SystemExit(f"{dosya}: modülden önce ders var: {s}")
            sira = int(md.group(1))
            if sira != beklenen:
                raise SystemExit(f"{dosya}: ders numarası {sira}, beklenen {beklenen}")
            beklenen += 1
            ad_dosya = f"{md.group(1)}-{md.group(2)}.html"
            hazir = (KOK / f"asama-{no}" / "lessons" / ad_dosya).exists()
            asama["moduller"][-1]["dersler"].append(
                {"dosya": ad_dosya, "ad": md.group(3).strip(), "hazir": hazir}
            )
    if (KOK / f"asama-{no}" / "index.html").exists():
        asama["dizin"] = f"{SITE}/asama-{no}/index.html"
    asama["dersKoku"] = f"{SITE}/asama-{no}/lessons/"
    return asama


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    hedef = pathlib.Path(sys.argv[1]) / "dersler.ts"
    asamalar = [asama_oku(n) for n in range(1, 10)]
    ders_sayisi = sum(len(m["dersler"]) for a in asamalar for m in a["moduller"])
    govde = json.dumps(asamalar, ensure_ascii=False, indent=2)
    hedef.write_text(
        "// Bu dosya üretilir; elle düzenleme. Kaynak: ml-yol-haritasi deposu, asama-N/MUFREDAT.md.\n"
        "// Yeniden üretmek için: python araclar/dersler_ts_uret.py <portfolyo_deposu>\n"
        "// Kurs bilgisi ve Medium bağlantıları: dersler-elle.ts\n"
        'import { Asama } from "./types";\n\n'
        f"export const asamalar: Asama[] = {govde};\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"{hedef}: {len(asamalar)} aşama, {ders_sayisi} ders")


if __name__ == "__main__":
    main()
