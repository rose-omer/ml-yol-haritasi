"""Portfolyonun Dersler sayfası için veri dosyasını müfredatlardan üretir.

Birim modüldür: her modül tek ders sayfası ve tek Medium yazısıdır. Müfredattaki
"### NNNN-…" maddeleri modülün bölümleridir.

Kullanım:
    python araclar/dersler_ts_uret.py <portfolyo_deposu>

Okur: asama-1..9/MUFREDAT.md; asama-N/modul-M.html (modül dersi yazıldı mı).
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
MODUL = re.compile(r"^## Modül (\d+) — (.+)$")
BOLUM = re.compile(r"^### (\d{4})-([a-z0-9-]+)\.html — (.+)$")


def asama_oku(no: int) -> dict:
    dosya = KOK / f"asama-{no}" / "MUFREDAT.md"
    satirlar = dosya.read_text(encoding="utf-8").splitlines()
    m = BASLIK.match(satirlar[0])
    if not m or int(m.group(1)) != no:
        raise SystemExit(f"{dosya}: ilk satır '# Aşama {no} müfredatı — …' değil")
    asama = {"no": no, "ad": m.group(2).strip(), "moduller": []}
    for s in satirlar[1:]:
        if s.startswith("## Kapsam eşlemesi"):
            break
        if mm := MODUL.match(s):
            mno = int(mm.group(1))
            if mno != len(asama["moduller"]) + 1:
                raise SystemExit(f"{dosya}: modül numarası {mno}, beklenen {len(asama['moduller']) + 1}")
            sayfa = f"modul-{mno}.html"
            asama["moduller"].append({
                "no": mno,
                "ad": mm.group(2).strip(),
                "sayfa": f"{SITE}/asama-{no}/{sayfa}",
                "hazir": (KOK / f"asama-{no}" / sayfa).exists(),
                "bolumler": [],
            })
        elif mb := BOLUM.match(s):
            if not asama["moduller"]:
                raise SystemExit(f"{dosya}: modülden önce bölüm var: {s}")
            asama["moduller"][-1]["bolumler"].append(mb.group(3).strip())
    asama["dizin"] = f"{SITE}/asama-{no}/"
    return asama


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    hedef = pathlib.Path(sys.argv[1]) / "dersler.ts"
    asamalar = [asama_oku(n) for n in range(1, 10)]
    modul = sum(len(a["moduller"]) for a in asamalar)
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
    print(f"{hedef}: {len(asamalar)} aşama, {modul} modül")


if __name__ == "__main__":
    main()
