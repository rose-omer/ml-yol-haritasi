# Modül yazısını (yazi.html) iki Medium parçasına böler: yazi-1.html ve yazi-2.html.
# Neden: Medium içe aktarma yaklaşık 118 görselin üstünde görsel düşürüyor.
# Kullanım: python bol_yazi.py <modül klasörü> <ikinci parçanın ilk konusu>
#   örnek:  python bol_yazi.py asama-4/yazilar/moduller/4.5 4
import re, sys
from pathlib import Path

d, k2 = Path(sys.argv[1]), int(sys.argv[2])
L = open(d / "yazi.html", encoding="utf-8").read().split("\n")
bul = lambda desen: next(i for i, x in enumerate(L) if re.match(desen, x))
i_konu = bul(r"<h2>Konu 1:")
i_k2 = bul(rf"<h2>Konu {k2}:")
i_cev = bul(r"<h2>Cevaplar</h2>")
i_ck2 = next(i for i, x in enumerate(L) if i > i_cev and re.match(rf"<h3>Konu {k2}:", x))
i_ozet = bul(r"<h2>Ders özeti</h2>")
mod = re.search(r"Derin Öğrenme (\d+\.\d+) —", L[i_konu - 12] if False else "\n".join(L[:i_konu])).group(1)


def baslik(satirlar, k):
    return [x.replace(f"Derin Öğrenme {mod} —", f"Derin Öğrenme {mod} ({k}/2) —")
            if ("<h1>" in x or "<title>" in x) else x for x in satirlar]


bas = L[:i_konu]
p1 = (baslik(bas, 1) + L[i_konu:i_k2] + L[i_cev:i_ck2]
      + [f"<p><strong>Devamı:</strong> Konu {k2} ve sonrası, ders özeti ve kaynaklar ikinci bölümde: "
         f"Derin Öğrenme {mod} (2/2).</p>", "</body>", "</html>"])
p2 = (baslik(bas, 2)
      + [f"<p><strong>Önceki bölüm:</strong> Konu 1-{k2 - 1} birinci bölümde: Derin Öğrenme {mod} (1/2).</p>"]
      + L[i_k2:i_cev] + [L[i_cev]] + L[i_ck2:i_ozet] + L[i_ozet:])
toplam = "\n".join(L)
for i, p in ((1, p1), (2, p2)):
    t = "\n".join(p)
    (d / f"yazi-{i}.html").write_text(t, encoding="utf-8", newline="\n")
    print(f"parça {i}: {t.count('<img')} görsel, {t.count('gist.github.com')} gist")
print(f"toplam: {toplam.count('<img')} görsel, {toplam.count('gist.github.com')} gist")
