## Kapanış: otuz dersin tek paragrafı

Bir nöron girdisini ağırlıklarla çarpar, sapmayı ekler. Aktivasyon bu doğrusal hesabı büker; bükmezse kaç katman olursa olsun tek katmana eşit olur. Kayıp, olasılık modelinden türer: Gauss gürültüsü MSE'yi, kategorik dağılım çapraz entropiyi verir. Zincir kuralı kaybı her ağırlığa bağlar. Otomatik türev bu kuralı hesap grafında ters sırada yürütür ve gradyanı biriktirir. Gradyan elimizde olunca adımı atarız: SGD gürültüyle, momentum hafızayla, Adam ölçekle, AdamW ayrık sönümle, çizelge de zamanla ilgilenir. Derin zincirde gradyan söner ya da patlar; ilklendirme varyansı korur, normalizasyon ölçeği sabitler, artık bağlantı gradyana kısa yol açar, kırpma tek kötü adımı keser. Düşen eğitim kaybı genelleme demek değildir: ölçeriz, kısıtlarız, veriyi çoğaltırız, kayıp yüzeyinin düz bölgesini ararız. En sonda bütün bunlar PyTorch'ta çalışan, ölçülen ve tekrarlanabilen bir eğitim döngüsü olur.

Bu yazı her konunun özünü verdi. Türetmenin her adımı, elle örnekler, çalışan kod ve sınavlar ders sitesinde:

https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html

**Sonraki aşama:** Görüntü işleme ve geometrik görü (Aşama 4). Görüntü oluşumu, kamera modeli, kalibrasyon, epipolar geometri, SfM, SLAM, öğrenilmiş eşleme ve kalibrasyonsuz 3B. O aşamanın tek yazısı dersler tamamlanınca gelecek.

Takıldığın yeri yorumlara yaz; bölüm numarasını ve adımı belirt.
