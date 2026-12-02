# Derin Öğrenme 3 — Derin öğrenme çekirdeği: nörondan çok GPU'lu eğitime

Derin Öğrenme Türkçe · Aşama 3 · Okuma süresi: yaklaşık 60 dk

`loss.backward()` ve `optimizer.step()` satırlarını her gün yazıyoruz. Bu iki satırın arkasında ne olduğunu çoğumuz kabaca biliyoruz. Bu yazı o kabalığı kaldırmak için yazıldı.

Yazı, Derin Öğrenme Türkçe yol haritasının 3. aşamasını tek seferde anlatır. Aşamada 30 ders var. Burada hepsi tek hikâye olarak, sırayla akıyor:

1. Yapı taşları: nöron, aktivasyon, kayıp ve zincir kuralı.
2. Geri yayılım: otomatik türev motorunu sıfırdan yazmak.
3. Optimizasyon: SGD'den AdamW'ye.
4. Eğitimi kararlı kılmak: ilklendirme, normalizasyon, artık bağlantı, kırpma.
5. Genelleme: aşırı öğrenme, düzenlileştirme, veri artırma, kayıp yüzeyi.
6. PyTorch ve eğitim pratiği: autograd'ın içi, eğitim döngüsü, AMP, torch.compile, DDP.

Her bölüm bir öncekinin açık bıraktığı soruyla başlar ve sonrakinin sorusuyla biter. Her dersten dört şey alıyoruz: ana fikir, türetmenin özü, kodun ölçtüğü bir sayı ve bir pratik kural.

**Kimin için:** Model eğitmiş, PyTorch yazmış, 2-3 yıllık mühendis. Türev, matris çarpımı ve temel olasılık yeter.

**Nasıl okunur:** Baştan sona. Bir yerde takılırsan, bölüm sonundaki bağlantı o modülün tam derslerine gider. Tam derste her türetme adım adım, elle örnek, çalışan kod, sık hatalar ve sınav var.

**Sayılar nereden:** Yazıdaki her ölçüm, derslerin kodunun bu makinede verdiği çıktıdır (NumPy ve PyTorch; GPU olarak RTX 5070 Ti). Süre ölçümleri makineye özgüdür; oranlar ve kayıp değerleri tekrarlanabilir (tohum sabit).

**Kod:** Her dersin tam kodu ve çıktısı ders sayfasında durur: https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html. Depo: https://github.com/rose-omer/ml-yol-haritasi.

Gösterim: vektörler kalın değil, düz harf (x, b). Matrisler büyük harf (W). Öğrenme oranı η, parametreler θ, kayıp L, örnek sayısı N, sınıf sayısı C. Doğal logaritma ln. Ondalık ayracı virgül.
