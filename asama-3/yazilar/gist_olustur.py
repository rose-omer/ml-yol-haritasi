# Modül yazısının boş Gist adreslerini doldurur: her dosya için `gh gist create --public`.
# Kullanım: python gist_olustur.py <modül klasörü> [<modül klasörü> ...]
#   örnek:  python gist_olustur.py asama-5/yazilar/moduller/5.1
# Sonra: donustur.py --modul N.M --gorselsiz (adresler yazıya girer).
# GitHub ikincil hız sınırı için her Gist'ten sonra bekler; hata alırsa artan aralıkla yeniden dener.
import json, subprocess, sys, time
from pathlib import Path

ARA, DENEME = 8, 8

for d in sys.argv[1:]:
    yol = Path(d) / "gist" / "gistler.json"
    liste = json.loads(yol.read_text(encoding="utf-8"))
    yeni = 0
    for g in liste:
        if g.get("url"):
            continue
        for k in range(DENEME):
            r = subprocess.run(["gh", "gist", "create", "--public", "-d", g["aciklama"], str(yol.parent / g["dosya"])],
                               capture_output=True, text=True, encoding="utf-8")
            url = r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else ""
            if url.startswith("https://gist.github.com/"):
                break
            print(f"  yeniden ({k + 1}) {g['dosya']}: {r.stderr.strip()[:150]}", flush=True)
            time.sleep(300 * (k + 1))
        else:
            sys.exit(f"HATA {g['dosya']}: {DENEME} denemede olmadı")
        g["url"] = url; yeni += 1
        with open(yol, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(liste, ensure_ascii=False, indent=2) + "\n")
        time.sleep(ARA)
    print(f"{d}: {yeni} yeni gist, {sum(not g.get('url') for g in liste)} boş", flush=True)
