# Altı modül yazısını (yazilar/moduller/3.N/yazi.html) tek Medium yazısında birleştirir.
# Çıktı: yazilar/tek-yazi/tam.html (görseller ../moduller/3.N/gorsel/ yolundan).
# Başlık düzeyi: modül h2; modülün h2'si h3, h3'ü h4, h4'ü kalın paragraf olur (Medium'da iki başlık düzeyi var).
import html, os, re

KOK = os.path.dirname(os.path.abspath(__file__))
MOD = os.path.join(os.path.dirname(KOK), "moduller")
SITE = "https://rose-omer.github.io/ml-yol-haritasi/asama-3/"

parcalar, toplam_kelime, toplam_gorsel = [], 0, 0
for n in range(1, 7):
    s = open(os.path.join(MOD, f"3.{n}", "yazi.html"), encoding="utf-8").read()
    govde = re.search(r"<body>(.*)</body>", s, re.S).group(1)
    baslik = re.search(r"<h1>(.*?)</h1>", govde, re.S).group(1)
    govde = re.sub(r"<h1>.*?</h1>\s*", "", govde, count=1, flags=re.S)
    govde = re.sub(r"<p>Derin Öğrenme Türkçe · .*?</p>\s*", "", govde, count=1, flags=re.S)
    govde = re.sub(r"<h2>Gezinme</h2>.*?(?=<h2>)", "", govde, flags=re.S)
    govde = re.sub(r"<p>Takıldığın adımı yorumlara yaz.*?</p>\s*", "", govde, flags=re.S)
    govde = re.sub(r"<h4>(.*?)</h4>", r"<p><strong>\1</strong></p>", govde, flags=re.S)
    govde = re.sub(r"<(/?)h3>", r"<\1h4>", govde)
    govde = re.sub(r"<(/?)h2>", r"<\1h3>", govde)
    govde = re.sub(r'src="gorsel/', f'src="../moduller/3.{n}/gorsel/', govde)
    toplam_gorsel += govde.count("<img")
    toplam_kelime += len(re.sub(r"<[^>]+>", " ", govde).split())
    parcalar.append(f"<h2>{baslik.replace('Derin Öğrenme ', 'Ders ')}</h2>\n{govde}\n"
                    f'<p>Bu dersin sitedeki sürümü: <a href="{SITE}modul-{n}.html">{SITE}modul-{n}.html</a></p>\n')

dk = round(toplam_kelime / 200 + toplam_gorsel * 12 / 60)
giris = f"""<h1>Derin Öğrenme 3 — Derin öğrenme çekirdeği: nörondan çok GPU'lu eğitime</h1>
<p>Derin Öğrenme Türkçe · Aşama 3 · Okuma süresi: yaklaşık {dk // 60} saat {dk % 60} dk</p>
<p>Bu yazı Derin Öğrenme Türkçe yol haritasının 3. aşamasının tamamıdır: 6 ders, 30 konu, hiçbir adım atlanmadan. Her konuda önce hatırlama soruları, neden gerekli, sezgi, adım adım matematik, elle örnek, çalışan kod ve çıktısı, sık hatalar, sınav ve alıştırma var. Cevaplar her dersin sonunda.</p>
<ul><li>Ders 3.1 — Yapı taşları: nöron, aktivasyon, kayıp ve zincir kuralı</li><li>Ders 3.2 — Geri yayılım: otomatik türev motorunu sıfırdan yazmak</li><li>Ders 3.3 — Optimizasyon: SGD'den AdamW'ye</li><li>Ders 3.4 — Eğitimi kararlı kılmak</li><li>Ders 3.5 — Genelleme</li><li>Ders 3.6 — PyTorch ve eğitim pratiği</li></ul>
<p><strong>Kimin için:</strong> Model eğitmiş, PyTorch yazmış, 2-3 yıllık mühendis. Türev, matris çarpımı ve temel olasılık yeter.</p>
<p><strong>Nasıl okunur:</strong> Yazı uzun; bir oturumda bitmesi beklenmez. Her ders kendi içinde tamamdır, sırayla oku. Kodu çalıştır, elle örneği kâğıtta tekrarla.</p>
<p><strong>Sayılar nereden:</strong> Her ölçüm, derslerin kodunun verdiği gerçek çıktıdır (NumPy ve PyTorch; GPU olarak RTX 5070 Ti). Süre ölçümleri makineye özgüdür; tohum sabittir.</p>
<p><strong>Site ve kod:</strong> <a href="{SITE}index.html">{SITE}index.html</a> · <a href="https://github.com/rose-omer/ml-yol-haritasi">https://github.com/rose-omer/ml-yol-haritasi</a></p>
"""
kapanis = f"""<h2>Kapanış</h2>
<p><strong>Sonraki aşama:</strong> Görüntü işleme ve geometrik görü (Aşama 4): görüntü oluşumu, kamera modeli, kalibrasyon, epipolar geometri, SfM, SLAM, öğrenilmiş eşleme ve kalibrasyonsuz 3B. O aşamanın tek yazısı da gelecek.</p>
<p>Takıldığın adımı yorumlara yaz; ders numarasını, konuyu ve adımı belirt.</p>
"""
baslik = "Derin Öğrenme 3 — Derin öğrenme çekirdeği: nörondan çok GPU'lu eğitime"
cikti = (f'<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>{html.escape(baslik)}</title></head>'
         f"<body>\n{giris}\n" + "\n".join(parcalar) + kapanis + "</body></html>\n")
open(os.path.join(KOK, "tam.html"), "w", encoding="utf-8", newline="\n").write(cikti)
print(f"kelime {toplam_kelime}, görsel {toplam_gorsel}, okuma ~{dk} dk, gist {cikti.count('gist.github.com')}, "
      f"GIST yer tutucu {cikti.count('GIST:')}, mark {cikti.count('<mark')}, pre {cikti.count('<pre')}, bayt {len(cikti.encode())}")
