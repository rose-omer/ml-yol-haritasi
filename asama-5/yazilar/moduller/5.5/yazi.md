# Derin Öğrenme 5.5 — Nesne tespiti: IoU, NMS, mAP, Faster R-CNN, YOLO, DETR

Derin Öğrenme Türkçe · Aşama 5 · Ders 5.5 · Okuma süresi: yaklaşık 369 dk

**Bu dersin sonunda:**

- Kutu gösterimlerini dönüştürür, IoU, GIoU, DIoU ve CIoU'yu yazar, NMS'i kurar, TP/FP eşlemesinden mAP@0.5:0.95 değerini hesaplarsın.
- Çapa kutularını, bölge öneri ağını, kutu kodlamasını, RoIAlign'ı ve öznitelik piramidi ağını açıklar, iki aşamalı tespitin akışını kurarsın.
- Odak kaybını türetir, çapasız tespit, etiket atama ve YOLO'nun omurga-boyun-başlık düzenini, NMS'siz çıkarımı ve SAHI'yi açıklarsın.
- Uzun kuyruklu veride yeniden örnekleme, sınıf dengeli kayıp ve logit ayarlamayı türetir, sınıf başına eşik seçersin.
- Atama problemini ve Macar algoritmasını adım adım çözer, açgözlü eşlemenin neden yetmediğini gösterirsin.
- DETR'in küme tahmini kurgusunu, Macar kaybını ve yavaş yakınsama nedenlerini, Deformable DETR ile DN-DETR'i açıklarsın.
- RT-DETR, D-FINE, DEIM ve RF-DETR'in yaptığı değişiklikleri sayar, YOLO ile DETR ailesini NMS dahil uçtan uca gecikmeyle karşılaştırırsın.
- YOLO26, RT-DETR ve D-FINE'ı aynı videolarda, aynı bütçeyle ince ayarlar; mAP ve FPS tablosunu sızıntısız bölmeyle çıkarırsın.
- IoU, NMS, mAP, çapa kodlaması, RoIAlign, odak kaybı, Macar eşlemesi ve FDR kod çözmesini sıfırdan yazar, sonuçları `torchvision` ve `pycocotools` ile karşılaştırırsın.

## Bu derste

- Konu 1: Tespit değerlendirmesi: IoU, NMS, mAP
- Konu 2: İki aşamalı tespit: Faster R-CNN
- Konu 3: Tek aşamalı tespit ve YOLO ailesi
- Konu 4: Sınıf dengesizliği ve uzun kuyruklu veri
- Konu 5: Atama problemi ve Macar algoritması
- Konu 6: DETR: küme tahmini ile tespit
- Konu 7: Gerçek zamanlı DETR'ler: RT-DETR'den RF-DETR'e
- Konu 8: Proje: YOLO26, RT-DETR ve D-FINE karşılaştırması

## Konu 1: Tespit değerlendirmesi: IoU, NMS, mAP

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Aşama 2, Ders 0010](../../asama-2/lessons/0010-siniflandirma-metrikleri.html)): Bir sınıflandırıcı 10 pozitifin 6'sını yakalıyor ve 8 örneğe "pozitif" diyor. Kesinlik (precision) ve duyarlılık (recall) nedir?

**Soru 2.** Soru 2 (Aşama 2, Ders 0010): Skorları büyükten küçüğe sıralayıp eşiği düşürürken duyarlılık hangi yönde, kesinlik hangi yönde hareket eder? PR eğrisi neden testere dişlidir?

**Soru 3.** Soru 3 (Aşama 2, Ders 0010): Karar eşiği sabitken F1 neyin harmonik ortalamasıdır? Eşiği değiştirmeden iki modeli F1 ile karşılaştırmak neden eksiktir?

### Neden gerekli

Sınıflandırmada doğru ya da yanlış vardır. Tespitte bir tahmin üç şey birlikte söyler: sınıf, kutu ve skor. "Bu tahmin doğru mu?" sorusu bir *eşleme kuralı* gerektirir: hangi gerçek kutuya, hangi örtüşme ölçüsüyle, kaç eşikte bakılır? Bu derste kural, ölçü ve toplama adım adım kurulur. Sonuç, COCO'nun mAP'sidir (`pycocotools`); kodda aynı sayıyı sıfırdan üretiriz.

Mühendis için dört neden var:

- **Her tespit makalesinin tablosu bu sayıdır.** "AP", "AP50", "APS" ne demek, hangi ayarla hesaplandığı bilinmeden iki model karşılaştırılamaz. Aynı ağırlıkla yalnız NMS eşiği ya da güven eşiği değişince AP birkaç puan oynar (Bölüm 12).
- **Kayıp ve değerlendirme aynı ölçüyü paylaşır.** IoU ailesi (GIoU, DIoU, CIoU) hem kayıp olarak eğitimde hem değerlendirmede kullanılır. DETR'in kutu kaybı GIoU'dur (DETR §3.1, ek denklem 9-10).
- **NMS bir hiperparametre ve bir gecikme kaynağıdır.** RT-DETR makalesi NMS'in hem çıkarımı yavaşlattığını hem de kararsız hiperparametre getirdiğini yazar (RT-DETR §1). Ders 0016'daki "NMS'siz" başlıkların ne kazandığını bu dersten sonra sayıyla görürsün.
- **Üretim kararı AP'den çıkmaz.** Videoda tek bir güven eşiği seçilir; AP bütün eşikleri ortalar. Eşiği PR eğrisinden nasıl seçeceğini ve kare bazlı değerlendirmenin neyi gizlediğini bu derste ölçeriz (Bölüm 11).

Ders 0015 ve 0016 bu dersin değerlendiricisini içe aktarır (`coco_degerlendir`); Ders 0017 sınıf başına AP'yi kullanır.

### Sezgi

**IoU: iki kutunun örtüşme oranı.** Kesişim alanını birleşim alanına böl. Aynı kutular için 1, ayrık kutular için 0. Ölçek değişmezdir: iki kutuyu birlikte büyütünce oran aynı kalır. Bu yüzden "doğru yerde mi?" sorusunun standart cevabıdır. Ama 1 piksellik kayma küçük kutuda büyük, büyük kutuda küçük IoU kaybettirir: 10×10'luk kutu 1 piksel kayınca IoU 0,818 olur; 100×100'lük kutuda 0,980 (Bölüm 2).

**NMS: kalabalıktan temsilci seç.** Dedektör aynı nesne için onlarca kutu üretir. Skoru en yüksek kutuyu tut; onunla çok örtüşenleri at; kalanlarla tekrarla. "Çok örtüşen" bir eşik (ör. 0,7) ile tanımlanır. Eşik düşükse yan yana duran iki gerçek nesneden biri silinir; yüksekse aynı nesne için çift kutu kalır ve FP olur.

**AP: sıralamanın kalitesi.** Bütün tespitleri skora göre diz. Sıranın başından başlayıp aşağı inerken her tespitin TP mi FP mi olduğuna bak. İyi dedektörde TP'ler sıranın başında toplanır. Kesinlik-duyarlılık eğrisinin altında kalan alan AP'dir. AP skorların kendisine değil yalnız sırasına bakar. COCO bunu 10 farklı IoU eşiğinde hesaplayıp ortalar: mAP@[0,5:0,95].

![Iki kutu, kesişim, kapsayan kutu ve merkezler arası uzaklık](gorsel/k1-sek-01.png)

*Şekil 1. İki kutunun ölçüleri (elle örnek, Bölüm 2-3). Mavi kutu A, turuncu kutu B, yeşil bölge kesişim, kesikli çerçeve en küçük kapsayan kutu C. Ok, merkezler arası uzaklığı (ρ² = 3² + 1² = 10) gösterir. IoU yalnız kesişim ve birleşime bakar; GIoU kapsayan kutudaki boş alanı, DIoU merkez uzaklığını, CIoU ayrıca en-boy oranı farkını cezalandırır.*

### Matematik: adım adım

Gösterim: kutu *b* = (*x*₁, *y*₁, *x*₂, *y*₂), `x_1 < x_2`, `y_1 < y_2`; görüntü koordinatında *y* aşağı doğru artar. Kutu, [*x*₁, *x*₂]×[*y*₁, *y*₂] dikdörtgenidir (sürekli koordinat). |*b*| alan demektir. Kaynak notasyonu yerine tek bir gösterim: kayıp *L*, IoU eşiği *τ*, NMS eşiği *ε* (D2L §32.4.4'ün *ε*'u), skor *s*.

#### 1. Kutu gösterimleri ve dönüşümler

Üç gösterim yaygındır; her kütüphane birini seçer:

- **xyxy** (*x*₁, *y*₁, *x*₂, *y*₂): sol üst ve sağ alt köşe. `torchvision.ops` bunu bekler.
- **xywh** (*x*₁, *y*₁, *w*, *h*): sol üst köşe, genişlik, yükseklik. COCO JSON'daki `bbox` alanıdır.
- **cxcywh** `(c_x, c_y, w, h)`: merkez, genişlik, yükseklik. YOLO ve DETR bunu çıktılar; kutu kodlaması (Ders 0015) merkez ve boyut üzerinde çalışır.

Dönüşümler doğrusaldır: *w* = *x*₂ − *x*₁, *h* = *y*₂ − *y*₁, *c*ₓ = (*x*₁ + *x*₂)/2, `c_y = (y_1 + y_2)/2`; ters yönde *x*₁ = *c*ₓ − *w*/2, *x*₂ = *c*ₓ + *w*/2. Her dönüşümün tersi vardır, bu yüzden gidiş-dönüş farkı yalnız kayan nokta yuvarlamasıdır (kodda 10⁻¹³).

**Dikkat: +1 geleneği.** Eski kodlar (ilk Faster R-CNN gerçeklemeleri, PASCAL VOC araçları) piksel sayarak genişliği *x*₂ − *x*₁ + 1 yazar. `torchvision`, COCO ve bu dersin kodu sürekli koordinat kullanır: +1 yok. Kodda `pycocotools` ile fark 0,0 çıktığı için bu seçim doğrulanmıştır. Bir model ya da veri +1 ile hazırlanmışsa küçük kutuda IoU kayar: 8×8'lik kutu 9×9 olur.

#### 2. IoU: tanım, türetme, özellikler

**Tanım.** *A* ve *B* iki kutu olsun:

![Formül: \mathrm{IoU}(A, B) = \frac{|A\cap B|}{|A\cup B|}, \qquad |A\cup B| = |A| + |B| - |A\cap B|.](gorsel/k1-form-01.png)

İkinci eşitlik dahil etme-hariç tutma ilkesidir: |*A*| + |*B*| kesişimi iki kez sayar; bir kez çıkarılır. Bu oran küme benzerliğinin klasik ölçüsüdür (Jaccard); tespit literatüründe adı IoU'dur (D2L §32.4.2).

**Kesişimin türetilmesi.** Eksen hizalı bir kutu iki aralığın kartezyen çarpımıdır: *A* = [*a*₁, *a*₂]×[*a*₃, *a*₄]. İki kutunun kesişimi, aralıkların ayrı ayrı kesişiminin çarpımıdır. İki aralığın [*p*₁, *p*₂] ∩ [*q*₁, *q*₂] kesişimi [max(*p*₁, *q*₁), min(*p*₂, *q*₂)]'dir; max(*p*₁, *q*₁) > min(*p*₂, *q*₂) ise boştur. Bu yüzden

![Formül: w_\cap = \max\!\big(0,\ \min(x_2^A, x_2^B) - \max(x_1^A, x_1^B)\big), \quad h_\cap = \max\!\big(0,\ \min(y_2^A, y_2^B) - \max(y_1^A, y_1^B)\big), \quad |A\cap B| = w_\cap h_\cap.](gorsel/k1-form-02.png)

Kodda `.clamp(min=0)` bu max(0, ·)'dur. Unutulursa ayrık kutular için iki negatif sayı çarpılır ve kesişim *pozitif* çıkar: IoU'su yüksek hayalet çiftler doğar (Hata 1).

**Özellikler.**

1. 0 ≤ IoU ≤ 1: kesişim birleşimin parçasıdır. IoU = 1 ancak *A* = *B* iken.
2. Simetri: IoU(*A*, *B*) = IoU(*B*, *A*).
3. **Ölçek ve öteleme değişmezliği.** Her koordinatı *x* → *s*ₓ*x* + *t*ₓ, `y → s_y y + t_y` dönüştür (`s_x, s_y > 0`). Her alan aynı `s_x s_y` ile çarpılır; oran değişmez. Bu özellik IoU'yu ℓ1 kutu kaybından ayırır: iki kutuyu *s* kat büyütünce ‖*b* − *b̂*‖₁ da *s* kat büyür. DETR makalesi bu yüzden ℓ1'in "küçük ve büyük kutularda göreli hata benzer olsa bile farklı ölçekte" olduğunu yazar ve ölçek değişmez GIoU kaybını ekler (DETR §3.1, "Bounding box loss").
4. **Kayma duyarlılığı.** *w*×*h* kutuyu yatay *δ* kaydır (0 ≤ *δ* ≤ *w*, düşey kayma yok). Kesişim (*w* − *δ*)*h*, birleşim (*w* + *δ*)*h*: IoU = (*w* − *δ*)/(*w* + *δ*). IoU ≥ *τ* için *δ* ≤ *w*(1 − *τ*)/(1 + *τ*) gerekir. *τ* = 0,5: *δ* ≤ *w*/3. *τ* = 0,75: *δ* ≤ *w*/7. *τ* = 0,95: *δ* ≤ *w*/39. 8-piksel genişliğinde bir nesne için *τ* = 0,75'te izin verilen kayma 8/7 = 1,14 pikseldir: aynı hata payı küçük nesnede çok daha sert bir sınavdır. COCO'nun küçük nesne AP'sinin düşük olmasının bir nedeni budur (Bölüm 12).
5. **Ayrık kutuda gradyan sıfır.** *A* ∩ *B* = ∅ ise `w_(∩)` ya da `h_(∩)` sıfıra kırpılır; max(0, ·)'in negatif tarafta türevi 0'dır. Kayıp *L* = 1 − IoU = 1 sabit kalır ve koordinatlara göre türevi 0'dır. Ağ "kutuyu hangi yöne kaydırayım" bilgisini alamaz. GIoU'nun çıkış noktası budur (Bölüm 3).

**Vektörleştirme.** *N* tahmin ve *M* gerçek kutu için *N*×*M* matris gerekir. Yayınlama (broadcasting) ile: sol üst köşe `torch.max(a[:, None, :2], b[None, :, :2])` (şekil *N*×*M*×2), sağ alt köşe `torch.min(a[:, None, 2:], b[None, :, 2:])`; fark kırpılır, iki bileşen çarpılır. Alanlar |*A*| şekil (*N*, 1), |*B*| şekil (1, *M*) olarak toplanır. Bellek ve hesap *O*(*NM*); *N* = 8400 çapa ve *M* = 50 gerçek kutuda 420 bin hücre, ucuzdur. *N* = *M* = 10⁵ için 10 milyar hücre: parçalara bölmek gerekir.

#### 3. GIoU, DIoU, CIoU

**GIoU.** *C*, *A* ve *B*'yi içeren en küçük eksen hizalı kutu olsun. Köşeleri min ve max ile bulunur (kodda `kapsayan`):

![Formül: \mathrm{GIoU}(A,B) = \mathrm{IoU}(A,B) - \frac{|C| - |A\cup B|}{|C|} = \mathrm{IoU} + \frac{|A\cup B|}{|C|} - 1.](gorsel/k1-form-03.png)

DETR'in kutu kaybı *L*ᵢₒᵤ = 1 − GIoU'dur (DETR ek, denklem 10: 1 − (|*b* ∩ *b̂*|)/(|*b* ∪ *b̂*|) + (|*B*(*b*, *b̂*) ∖ (*b* ∪ *b̂*)|)/|*B*(*b*, *b̂*)|; *B* bizim *C*'miz). Makalenin ağırlıkları `λ_L1 = 5`, *λ*ᵢₒᵤ = 2 (DETR ek, eğitim ayrıntıları). Ölçüyü Rezatofighi ve ark. önermiştir; makale indirilmedi, ad ile anılır.

**Aralık ispatı.** *A* ∪ *B* ⊆ *C* olduğundan `0< |A∪ B|/|C|≤1`. IoU ∈ [0, 1]. Üst sınır: GIoU ≤ 1 + 1 − 1 = 1; eşitlik *A* = *B* iken. Alt sınır: GIoU > 0 + 0 − 1 = −1. Sonuç: `−1< GIoU≤1`, kayıp 1 − GIoU ∈ [0, 2). Ayrıca GIoU ≤ IoU (çünkü |*A* ∪ *B*|/|*C*| − 1 ≤ 0) ve eşitlik ancak |*C*| = |*A* ∪ *B*| iken, yani kutuların birleşimi dikdörtgen olduğunda ya da biri diğerini içerdiğinde olur.

**Neden ayrık kutuda gradyan verir.** Ayrıkken IoU = 0 ve gradyan yalnız |*A* ∪ *B*|/|*C*| teriminden gelir. Elle örnek: gerçek kutu *G* = [0, 0, 4, 4], tahmin [*d*, 0, *d* + 4, 4], *d* > 4. Birleşim 16 + 16 = 32; *C* = [0, 0, *d* + 4, 4], |*C*| = 4(*d* + 4). Buradan GIoU = 0 + 32/(4(*d* + 4)) − 1 = 8/(*d* + 4) − 1 ve *L* = 1 − GIoU = 2 − 8/(*d* + 4). *d* = 6: *L* = 2 − 0,8 = 1,2; d*L*/d*d* = 8/(*d* + 4)² = 0,08. Kod aynı sayıları basar (aşağıdaki tablo, *d* = 6 satırı). Türevin işareti kutunun hangi yönde kayması gerektiğini söyler: *d* büyüdükçe *L* artar, yani *d* küçülmelidir.

**GIoU'nun zayıf yeri.** Bir kutu diğerinin içindeyken *C* dış kutudur, |*C*| = |*A* ∪ *B*| ve GIoU = IoU: ekstra terim sıfırdır ve merkezin nerede olduğu bilgisi yoktur. İçerideki kutu dış kutunun içinde nerede dururlarsa dursun aynı IoU'yu verir. Distance-IoU bu boşluğu merkez uzaklığıyla kapatır.

**DIoU.** *b*, *b*ᵍᵗ merkezleri arasındaki Öklid uzaklığı *ρ*; *c*, *C*'nin köşegen uzunluğu:

![Formül: \mathrm{DIoU} = \mathrm{IoU} - \frac{\rho^2}{c^2}, \qquad \rho^2 = (c_x - c_x^{\text{gt}})^2 + (c_y - c_y^{\text{gt}})^2, \quad c^2 = w_C^2 + h_C^2.](gorsel/k1-form-04.png)

İki merkez *C*'nin içindedir, bu yüzden *ρ* ≤ *c*; sıfır boyutlu kutular dışında eşitlik olmaz: `ρ^2/c^2< 1` ve `−1< DIoU≤1`. Merkez kayması her konfigürasyonda gradyan verir. Ölçüyü Zheng ve ark. önermiştir; ad ile anılır.

**CIoU.** DIoU'ya en-boy oranı terimi ekler:

![Formül: v = \frac{4}{\pi^2}\Big(\arctan\frac{w^{\text{gt}}}{h^{\text{gt}}} - \arctan\frac{w}{h}\Big)^2, \quad \alpha = \frac{v}{(1-\mathrm{IoU}) + v}, \quad \mathrm{CIoU} = \mathrm{IoU} - \frac{\rho^2}{c^2} - \alpha v.](gorsel/k1-form-05.png)

4/*π*²'nin kaynağı: arctan'ın iki değeri (0, *π*/2) aralığındadır, farkları (−*π*/2, *π*/2) içindedir, kare farkı `< π^2/4`. 4/*π*² ile çarpınca *v* ∈ [0, 1) olur. *α* bir ağırlıktır: IoU küçükken (1 − IoU büyük) *α* küçüktür, ağ önce örtüşmeyi büyütür; IoU yükselince oran terimi öne çıkar. Uygulamada *α* bir sabit sayılır; gradyan *α*'dan geçmez (`torchvision` kodunda `no_grad`; kodumuzda aynı). CIoU'yu ağırlık kutusu için eğitim recetelerinde (Ultralytics) görürsün; ad ile anılır.

**Elle örnek (Şekil 1).** *A* = (0, 0, 4, 4), *B* = (2, 1, 8, 5):

- Kesişim: *x* yönünde min(4, 8) − max(0, 2) = 4 − 2 = 2; *y* yönünde min(4, 5) − max(0, 1) = 4 − 1 = 3; alan 6. Alanlar 16 ve 6·4 = 24. Birleşim 16 + 24 − 6 = 34. IoU = 6/34 = 0,176471.
- *C* = (0, 0, 8, 5), |*C*| = 40. GIoU = 0,176471 − (40 − 34)/40 = 0,176471 − 0,15 = 0,026471.
- Merkezler (2, 2) ve (5, 3): *ρ*² = 9 + 1 = 10. *c*² = 8² + 5² = 89. 10/89 = 0,112360. DIoU = 0,176471 − 0,112360 = 0,064111.
- *A* için *w*/*h* = 1, arctan 1 = 0,785398. *B* için *w*/*h* = 6/4 = 1,5, arctan 1,5 = 0,982794. Fark 0,197396; kare 0,038965; ×4/*π*² = 0,405285: *v* = 0,015792. *α* = 0,015792/(1 − 0,176471 + 0,015792) = 0,015792/0,839321 = 0,018815. *αv* = 0,000297. CIoU = 0,064111 − 0,000297 = 0,063814.

Kod bu dört sayıyı basar ve 400×300 rastgele kutu çiftinde `torchvision.ops.box_iou`, `generalized_box_iou`, `distance_box_iou`, `complete_box_iou` ile farkı sıfır bulur.

**Kayıp ve gradyan tablosu.** Gerçek kutu [0, 0, 4, 4], tahmin [*d*, 0, *d* + 4, 4], *d* kaydırma. *d* ∈ (−4, 4) örtüşmedir; |*d*| ≥ 4 ayrıktır. Sayılar kodun çıktısıdır (Bölüm 2 çıktısı):

![Tablo](gorsel/k1-tab-01.png)

Okuma: IoU kaybı iki ayrık satırda tam 1,000 ve türev 0,000 (ağ kayıyor muyum, yaklaşıyor muyum bilmez). GIoU ve DIoU ayrıkken de doğru işaretli türev verir. Örtüşen bölgede (*d* = −2) IoU ile GIoU aynıdır: iki kutunun birleşimi bir dikdörtgendir, |*C*| = |*A* ∪ *B*| olur (Bölüm 3, GIoU özelliği). DIoU örtüşmede de daha dik eğimlidir (merkez terimi). Aynı sayılar Şekil 2'de.

![IoU, GIoU, DIoU ve CIoU kaybının ve gradyanının kaydırmaya göre eğrileri](gorsel/k1-sek-02.png)

*Şekil 2. Aynı en-boy oranlı iki kutuda yatay kayma. Sol: kayıp. Sağ: dL/dd. Gri bölge örtüşmenin olmadığı kaydırmalar; IoU'nun gradyanı orada sıfırdır. CIoU eğrisi DIoU'nun üstüne biner (iki kutunun oranı aynı, *v* = 0). Kaynak: `kod/0014_tespit_degerlendirme.py`, Bölüm 2.*

#### 4. Maksimum olmayanı bastırma (NMS)

**Neden gerekli.** Çapa tabanlı ve ızgara tabanlı dedektör bir nesnenin çevresindeki onlarca konumda yüksek skorlu kutu üretir. YOLOv1 makalesi bunu şöyle söyler: büyük nesneler ya da hücre sınırındaki nesneler birden çok hücre tarafından iyi yerelleştirilebilir; NMS bu çoklu tespitleri düzeltir ve mAP'ye %2-3 ekler (YOLO §2.3). Faster R-CNN RPN önerilerinde eşiği 0,7 seçer ve görüntü başına yaklaşık 2000 öneri bırakır; makale NMS'in son doğruluğa zarar vermediğini yazar (Faster R-CNN §3.1.3).

**Algoritma** (D2L §32.4.4). Kutuları skora göre azalan sırala; liste *L*. Tekrarla: *L*'nin başındaki kutuyu *M* seç, çıktıya ekle; *L*'de *M* ile IoU > *ε* olan her kutuyu sil. *L* boşalınca dur. `torchvision.ops.nms` aynı kuralı kullanır: IoU ≤ *ε* olan kalır (eşitlik silmez).

**Teorem (NMS çıktısı).** *K* çıktı kümesi olsun. (a) *K* içindeki her kutu çiftinin IoU'su ≤ *ε*. (b) *K*'de olmayan her kutu için *K*'de, onunla IoU'su > *ε* olan ve skoru ondan küçük olmayan bir kutu vardır.

*İspat.* (a) *i*, *j* çıktıda olsun; *i* önce seçilmiş olsun. *i* seçildiğinde *L*'de kalan ve IoU'su > *ε* olan her kutu silinir. *j* sonra seçilebildiğine göre *L*'de duruyordu; yani IoU(*i*, *j*) ≤ *ε*. (b) *k* silinmiş olsun. *k*, bir *M* seçilirken silindi; o anda *k* hâlâ *L*'deydi ve *M* *L*'nin en yüksek skorlusuydu: `s_M ≥ s_k`; silme kuralı IoU(*M*, *k*) > *ε*'u verir. `□`

Yorum: kutuları köşe, çakışmaları kenar sayan çizgede *K*, bir *maksimal bağımsız kümedir* ((a) bağımsızlık, (b) maksimallik). En büyük skor toplamlı bağımsız küme olduğu garanti edilmez: genel çizgelerde en büyük bağımsız küme NP-zordur (bilinen sonuç); NMS açgözlü bir sezgidir. Sonuç sıraya bağlıdır; skor eşitliğinde ilk gelen kazanır (kodda kararlı sıralama, `kind="stable"`).

**Maliyet.** Her adımda seçilen kutu kalanlarla karşılaştırılır. Hiçbir kutu silinmezse (*n* − 1) + (*n* − 2) + … + 1 = *n*(*n* − 1)/2 IoU hesabı yapılır: *O*(*n*²). Çok silinirse çok daha azdır. Ölçüm (kodun Bölüm 3 çıktısı; *ε* = 0,7, tek sınıf, rastgele kutu; ms): *n* = 1000 kutuda NumPy 24,13, torchvision CPU 0,66, torchvision GPU 0,40; *n* = 5000'de 180,11; 14,60; 2,26; *n* = 20000'de 1862,96; 226,40; 17,02. *n* 20 kat artınca GPU süresi 42 kat, NumPy süresi 77 kat büyür: süre *n*'den hızlı artar (ikinci dereceden terim). GPU çekirdeği IoU'yu paralel hesaplar ama seçim adımı sıralıdır; 20000 kutuda bile 17 ms tutar. NMS'i bu yüzden "uçtan uca" başlıklar (Ders 0016, RT-DETR) ortadan kaldırmak ister: RT-DETR NMS'in hem gecikme getirdiğini hem de eşik seçiminde kararsızlık yarattığını yazar (RT-DETR §1).

**Sınıf bazlı NMS.** Farklı sınıfların kutuları birbirini silmemelidir: bir insanın üstünde duran sırt çantası "insan" kutusunu bastırmamalı. İki yol vardır: (1) her sınıf için ayrı NMS (`nms_sinif_bazli`); (2) kaydırma hilesi: sınıf *c*'nin tüm koordinatlarına *c*·*W*ₘₐₓ ekle (*W*ₘₐₓ görüntü kenarından büyük bir sabit); farklı sınıfların kutuları birbirinden ayrık bölgelerde kalır, IoU'ları 0 olur ve tek NMS çağrısı sınıf bazlı çalışır. `torchvision.ops.batched_nms` bunu *c*·(max koordinat + 1) ile yapar; Ultralytics *W*ₘₐₓ = 7680 kullanır. Kodda iki yolun indisleri 20 rastgele kümede de birebir aynıdır.

**Dikkat: kaydırma ve kayan nokta.** Kaydırılmış koordinat float32'de saklanırsa duyarlık düşer. Sınıf indisi 78'de 7680·78 = 599040, 2¹⁹ = 524288 ile 2²⁰ arasındadır. float32'nin 23 bitlik mantisinde bu aralıktaki adım 2¹⁹⁻²³ = 2⁻⁴ = 0,0625 pikseldir. Kutular 0,06 piksel yuvarlanır; sınırda IoU'su tam eşiğe yakın çiftlerin kararı değişebilir. Kodda bu görülür: Ultralytics'in `non_max_suppression` çıktısıyla aynı tespit kümesi, kendi float64 sonişlemimizde 20 görüntünün yalnız 15'inde; float32 ve kaydırma hilesiyle 20'sinde (Bölüm 5 çıktısı). Fark hata değil, sayısal bir gerçektir: "birebir aynı sonuç" beklentisi aynı sayı türünü de gerektirir.

**Soft-NMS** (Bodla ve ark. 2017; makale indirilmedi, ad ile anılır). Çakışan kutuyu silmek yerine skorunu küçültür. *M* seçildikten sonra kalan her *b*ᵢ için *s*ᵢ ← *s*ᵢ *f*(IoU(*M*, *b*ᵢ)):

![Formül: f_{\text{sert}}=\begin{cases}0&\mathrm{IoU}>N_t\\1&\text{aksi}\end{cases},\qquad f_{\text{doğrusal}}=\begin{cases}1-\mathrm{IoU}&\mathrm{IoU}\ge N_t\\1&\text{aksi}\end{cases},\qquad f_{\text{Gauss}}=e^{-\mathrm{IoU}^2/\sigma}.](gorsel/k1-form-06.png)

Sert durum NMS'in kendisidir (kodda 20 rastgele kümede `ops.nms` ile aynı indisler). Soft-NMS, skoru eşik altına düşen kutuyu çıktıdan atar (*s* ≤ 0,001); kalanlar yeni skorla yeniden sıralanır, çünkü silinmeyen kutunun skoru değişmiştir. Kalabalık sahnede yan yana duran iki gerçek nesnenin kutusu silinmez, yalnız sırada geriye itilir. Bedeli: skor kalibrasyonu bozulur ve sırayı skor değişiklikleri belirler; AP yalnız sıraya baktığı için sonuç kümeye bağlıdır (Bölüm 12'de ölçülür).

**Kalabalıkta yanlış bastırma.** Mükemmel bir dedektör düşün: her gerçek kutu için tam bir tespit, skorlar rastgele. NMS yine de kutu siler, çünkü iki gerçek kutu *ε*'dan fazla örtüşebilir. Bu "duyarlılık tavanı"dır: hiçbir dedektör NMS ile bu değeri aşamaz. Kodun Bölüm 6 çıktısı 500 COCO görüntüsünde ölçer (Şekil 5, sol).

![Dort kutu uzerinde acgozlu NMS ve Soft-NMS elle ornegi](gorsel/k1-sek-03.png)

*Şekil 3. NMS ve Soft-NMS elle örneği (Elle örnek Adım 1). b1 ve b2 neredeyse üst üste; b3 her ikisiyle kısmen örtüşür; b4 ayrık. Sert NMS b2'yi siler; Soft-NMS Gauss b2'yi 0,8'den 0,1452'ye indirir ama çıktıda tutar.*

#### 5. Tespitin TP/FP olarak eşlenmesi

AP'yi hesaplamak için her tespitin TP, FP ya da yok sayılan olduğunu bilmek gerekir. COCO'nun kuralı (`pycocotools`, `COCOeval.evaluateImg`) şudur. Her (görüntü, sınıf) çifti için, her IoU eşiği *τ* için ayrı ayrı:

1. Tespitleri skora göre azalan sırala; en çok `maxDets` (varsayılan 100) tanesini al.
2. Gerçek kutuları sırala: yok sayılmayanlar önce, yok sayılanlar (crowd ya da alan aralığı dışı) sonra.
3. Tespitleri sırayla işle. Tespit *d* için, IoU(*d*, *g*) ≥ *τ* olan ve henüz eşleşmemiş (ya da crowd olan) gerçek kutular arasından IoU'su en büyük olanı seç. Yok sayılmayan bir eşleşme bulunduysa yok sayılanlara bakma. (Eşit IoU'da `pycocotools` son gerçek kutuyu alır; kodda aynı.)
4. Eşleşme yok sayılmayan bir gerçek kutuyla: **TP**. Yok sayılan bir gerçek kutuyla: **yok sayılan** (ne TP ne FP). Eşleşme yok: **FP**; ama tespitin alanı incelenen alan aralığının dışındaysa yok sayılan.

Üç sonuç:

- **Bir gerçek kutuya bir tespit.** Aynı nesne için ikinci tespit (NMS'ten kaçmış kopya) FP olur. NMS'in işi budur.
- **Açgözlü ve skor sıralı.** Sıra IoU'ya değil skora göredir: yüksek skorlu ama kötü yerelleşmiş tespit gerçek kutuyu "kapabilir"; düşük skorlu ama iyi tespit FP olur. Elle örnekte *d*₃ (IoU 0,57) bu yüzden *τ* = 0,5'te FP'dir: *d*₁ (IoU 0,82) gerçek kutuyu önceden almıştır.
- **Eşikler bağımsızdır.** Aynı tespit *τ* = 0,5'te TP, *τ* = 0,85'te FP olabilir ve bir tespitin rakibi eşiğe göre değişir. Her eşik için ayrı sıra ve ayrı eşleme gerekir; 10 eşik 10 bağımsız değerlendirmedir.

#### 6. PR eğrisi ve AP: zarf ve 101 nokta

Bir sınıf için bütün görüntülerdeki tespitleri *birlikte* skora göre azalan sırala (skorlar görüntüler arasında karşılaştırılır). Yok sayılanları çıkar. *k*. sıraya kadar TPₖ ve FPₖ birikimini say; *G* yok sayılmayan gerçek kutu sayısı:

![Formül: r_k = \frac{\mathrm{TP}_k}{G}, \qquad p_k = \frac{\mathrm{TP}_k}{\mathrm{TP}_k + \mathrm{FP}_k}.](gorsel/k1-form-07.png)

*r*ₖ azalmayan bir dizidir; *p*ₖ testere dişlidir (Soru 2). **Zarf:** `p̃(r) = max_(r_k≥r) p_k`; hiçbir *r*ₖ ≥ *r* yoksa *p̃*(*r*) = 0. *p̃* artmayan bir fonksiyondur: *r* büyürken maksimum alınan küme küçülür. Yorum: *p̃*(*r*), duyarlılığı en az *r* olan herhangi bir işletim noktasında ulaşılabilen en iyi kesinliktir. Bu yüzden dedektör "tam *r* duyarlılıkta ne kesinlik veriyor?" sorusuna en iyi eşiği seçmiş gibi cevap verir; testere dişi cezalandırılmaz.

**COCO'nun 101 noktası.** *r*ⱼ = *j*/100, *j* = 0, 1, …, 100:

![Formül: \mathrm{AP} = \frac{1}{101}\sum_{j=0}^{100}\tilde p\!\left(\tfrac{j}{100}\right).](gorsel/k1-form-08.png)

Bu, ∫₀¹ *p̃*(*r*) d*r*'nin bir toplamla yaklaşığıdır; *p̃* artmayan ve [0, 1]'de değer aldığı için toplam ile integral arasındaki fark en çok yaklaşık 1/100 mertebesindedir. *r* hiç ulaşılmayan bölgede *p̃* = 0: duyarlılığı düşük dedektör doğrudan cezalanır. Kodda `np.searchsorted(rc, r_j, side="left")` "*r*ₖ ≥ *r*ⱼ olan ilk *k*"yı bulur; zarf bu noktadaki değerdir.

**Elle örnek.** Elle örnekteki AP\_50 = 84/101 = 0,831683 (Adım 2). Yani 101 noktanın 67'sinde kesinlik 1, 34'ünde 0,5.

**AP yalnız sıraya bakar.** Skorlara artan bir fonksiyon uygulamak (ör. *s* → *s*²) sırayı değiştirmez; AP aynı kalır. Kalibrasyon (Aşama 2, Ders 0010) ve AP ayrı niteliklerdir. Öte yandan sıralama görüntüler arası olduğu için, bir görüntüde skorların sistematik düşük olması o görüntünün gerçek nesnelerini başka görüntülerin FP'lerinin arkasına iter.

![Elle ornekte PR noktalari ve zarf](gorsel/k1-sek-04.png)

*Şekil 4. Elle örneğin PR eğrisi (IoU 0,5). Mavi noktalar TP olan, turuncu noktalar FP olan tespittir. Yeşil basamak zarf *p̃*; altındaki alan AP'dir. *d*₃, *d*₄, *d*₅ aynı duyarlılıkta alt alta dizilir: FP'ler duyarlılığı artırmaz, kesinliği düşürür. *d*₆ duyarlılığı 1'e çıkarır ama kesinlik 0,5'e iner; zarf bu noktadan geriye doğru "0,5" taşır.*

#### 7. mAP, mAP@0,5, mAP@[0,5:0,95], AR ve alan aralıkları

COCO sayılarının tanımları (`pycocotools` belgesi):

- `AP_c (τ)`: sınıf *c*, IoU eşiği *τ* için Bölüm 6'daki AP.
- **mAP@0,5** (PASCAL VOC ölçütü): `1/(|C|)Σ_cAP_c(0,5)`. Yerelleştirme gevşektir; yalnız "var mı?" sorusuna yakındır.
- **mAP@0,75**: aynı, *τ* = 0,75. Katı ölçüt.
- **mAP@[0,5:0,95]** (COCO'nun "AP"si): *τ* ∈ {0,50, 0,55, …, 0,95} için 10 eşiğin ortalaması. İyi yerelleştirmeyi ödüllendirir. 10 eşik, *τ* = 0,95'te *δ* ≤ *w*/39 hoşgörüsüne kadar iner (Bölüm 2).
- Ortalama yalnız gerçek kutusu olan sınıflar üzerindendir: gerçek kutusu olmayan sınıfın AP'si "−1" olur ve ortalamaya girmez. Alt kümede 80 sınıfın 78'inde gerçek kutu vardı; mAP bu 78'in ortalamasıdır (kodda `s[s > -1]`).
- **AR@*k***: en çok *k* tespitle (*k* = 1, 10, 100) ulaşılan son duyarlılığın, sınıflar ve 10 eşik üzerinden ortalaması. AP'nin tamamlayıcısıdır: bir dedektörün skorlarla sıralama gücünü değil, kapsama gücünü ölçer.
- **Alan aralıkları.** AP\_*S*, AP\_*M*, AP\_*L*: gerçek kutu alanı `< 32^2`, [32², 96²], > 96² piksel. Aralığa girmeyen gerçek kutular yok sayılır; eşleşmemiş ve alanı aralık dışı kalan tespit de yok sayılır.

**Dikkat: hangi alan?.** Gerçek kutunun alanı JSON'daki `area` alanıdır; bu bölütleme maskesinin alanıdır, `bbox` genişlik çarpı yükseklik *değildir*. Ölçüm: 500 görüntüde küçük/orta/büyük sayıları `area` ile 1469/1200/872, *w*·*h* ile 1104/1235/1202. AP\_*S*, AP\_*M*, AP\_*L* 0,2439/0,4705/0,6017'den 0,1980/0,3960/0,5876'ya düşer (Bölüm 6 çıktısı). Mask AP'sini ve kutu AP'sini bu alanla hesaplamak COCO'nun tanımıdır; kendi *w*·*h*'inle hesaplarsan başka makalelerin tablosuyla uyuşmazsın.

#### 8. `maxDets` ve güven eşiği

`pycocotools` her (görüntü, sınıf) için skora göre ilk `maxDets[-1]` = 100 tespiti alır. AR@1, AR@10, AR@100 bu üç sınırı ayrı ayrı uygular; AP her zaman 100 ile hesaplanır. Ölçüm: AP\_[.5: .95] 0,2967 (1), 0,4226 (10), 0,4287 (100). Neden artar? Her görüntüde birden çok nesne var; 1 tespitle çoğu kaçar.

**Teorem (alt skorlu tespit eklemek AP'yi düşürmez).** Bir sınıfın sıralı listesinin *sonuna*, mevcut bütün skorlardan küçük skorlarla tespit eklensin. Eklenen satırlar mevcut *k*'lerin TPₖ, FPₖ değerlerini değiştirmez; yalnız yeni *k* noktaları ekler. `p̃(r) = max_(r_k≥r) p_k` bir küme üzerinde maksimumdur; küme büyüdü, maksimum küçülemez. Dolayısıyla *p̃* ve AP azalmaz. `□`

Sonuç: AP için güven eşiği yoktur. Değerlendirmede güven eşiği çok düşük tutulur (Ultralytics 0,001; kodda 0,001). Eşik 0,25'e çekilirse tespit sayısı 82212'den 2679'a iner ve mAP 0,4287'den 0,3712'ye düşer (AP\_50 0,5838'den 0,4873'e): düşük skorlu doğru tespitler (zor, küçük nesneler) kaybolur. Eşiği 0,25 ile süzülmüş çıktıdan ölçülen mAP, aynı modelin gerçek mAP'sidir denemez. Tersine, eşiği 0,001 ile ölçülen mAP üretimde kullanılan eşikteki başarımı söylemez (Bölüm 11).

#### 9. Crowd ve yok sayılan bölgeler

COCO'da bir grup nesne (kalabalık, yaprak yığını) tek bir `iscrowd = 1` notuyla, RLE maskeyle işaretlenir. Tek tek kutu çizilemez; dedektör grup içinde birkaç kutu verebilir ve hepsi doğrudur. COCO üç kural koyar:

1. **Crowd gerçek kutusu *G*'ye sayılmaz.** Duyarlılık paydası yalnız `iscrowd=0` kutulardır.
2. **IoU farklıdır.** Crowd kutusu için payda birleşim değil, tespitin alanıdır: `IoU_(crowd) (d, g) = |d ∩ g|/|d|`. Tespit crowd bölgesinin içindeyse oran 1'dir (kodda `coco_bbox_iou`'nun `np.where(crowd, da, da + ga - kes)` satırı).
3. **Crowd çok tespit alabilir ve onlar yok sayılır.** Normal kutu yalnız bir tespitle eşleşir; crowd kutusu eşleşme sonrası da "boş" kalır. Eşleşen tespit ne TP ne FP olur.

Aynı mekanizma başka "bakma" bölgelerine de uygulanır: video veri kümelerinde (ör. MOT17) araçtaki kişi, yansıma ve dikkat dağıtıcı sınıflar yok sayılır (Bölüm 11). Ölçüm: alt kümede 37 crowd kutusu var (3541 gerçek kutunun 37'si). Crowd normal kutu sayılırsa mAP 0,4259 olur (doğrusu 0,4287), AR@100 0,6195 (doğrusu 0,6213). Fark küçük ama ölçülebilir; kalabalık sahnelerde (insan kalabalığı) büyür; bu derste ölçülmedi.

#### 10. COCO JSON biçimi ve sonuç dosyası

**Gerçek:** tek bir sözlük, üç liste.

- `images`: `id`, `width`, `height`, `file_name`.
- `annotations`: `id`, `image_id`, `category_id`, `bbox` (xywh; sol üst köşe, piksel, kayan nokta), `area` (maske alanı), `iscrowd` (0 ya da 1), `segmentation` (çokgen listesi; crowd için RLE `{counts, size}`).
- `categories`: `id`, `name`. COCO'nun kategori kimlikleri 1-90 aralığında 80 sınıf için seyrektir; modellerin 0-79 çıktısı `coco80_to_coco91_class` ile bu kimliklere çevrilir. Çevrilmeden yazılan sonuç mAP'yi sessizce düşürür (Hata 3).

**Sonuç dosyası:** bir liste, her öğe `{image_id, category_id, bbox: [x, y, w, h], score}`. Kutu özgün görüntü piksel koordinatında, xywh olmalıdır. Model 640 kare girdide çalışıyorsa letterbox'ı geri al: `x = (x_lb − sol dolgu)/r`, *r* = min(640/*H*, 640/*W*), sonra görüntü sınırına kırp. Kodun `geri_olcekle` işlevi bu adımdır.

Kodda bu dersin değerlendiricisi şu arayüze sahiptir (Ders 0016 da çağırır): `coco_degerlendir(gt, tespitler, img_ids=None, kat_ids=None)`; `gt` COCO sözlüğü ya da dosya yolu; çıktı `stats` (12 sayı, `pycocotools` sırasıyla), `precision` (şekil *T*×*R*×*K*×*A*×*M*) ve `recall`.

#### 11. Videoda kare bazlı değerlendirme ve güven eşiği seçimi

**Kare bazlı değerlendirme.** Video tespitinde her kare bir görüntüdür. Değerlendirme *kareleri birleştirir*: bütün karelerin tespitleri tek sıraya girer, AP tek PR eğrisinden çıkar. Kare başına AP hesaplayıp ortalamak başka bir şeydir ve nadir sınıflarda küçük karelerde gürültülüdür. Bu ders birleştirilmiş AP'yi kullanır.

**Zamansal tutarlılığı AP görmez.** Kare bazlı değerlendirme bir kareyi diğerinden bağımsız sayar. Aynı kişiyi bir karede bulup sonrakinde kaçıran dedektör ile her iki karede yarı yarıya bulan dedektör aynı duyarlılığı verebilir. Takipçiler bu kopmalardan zarar görür (ör. SORT, Bewley ve ark. 2016: tespitleri izlere IoU uzaklığı ve Macar algoritmasıyla eşler; ad ile anılır, Ders 0018'de Macar algoritması işlenir). Bu derste bunu *kopma sayısı* ile ölçeriz: bir iz için "bulundu → kaçırıldı" geçişi.

**Eşik seçimi.** AP eşiksiz bir sayıdır; üretimde bir eşik seçilmelidir. PR dizisi eşiği tarar: eşik *t*'de TP(*t*), FP(*t*) ve FN(*t*) = *G* − TP(*t*). Seçim ölçütü sorunun maliyetine bağlıdır. Ölçüt olarak F1 alınırsa:

![Formül: F_1=\frac{2PR}{P+R}=\frac{2\,\mathrm{TP}}{2\,\mathrm{TP}+\mathrm{FP}+\mathrm{FN}}.](gorsel/k1-form-09.png)

Türetme: *P* = TP/(TP + FP), *R* = TP/*G*. Payda *P* + *R* = TP(1/(TP + FP) + (1/*G*)), pay 2*PR* = 2TP²/((TP + FP)*G*). Bölünce 2TP/(*G* + TP + FP) ve *G* = TP + FN. Eşik, doğrulama kümesinde seçilir; test kümesinde yeniden seçilmez (Aşama 2, Ders 0010). Eşit skorlar aynı eşikte birlikte girer: PR satırlarının her skor grubundan yalnız sonuncusunu al.

Kodun Bölüm 7 çıktısı MOT17-09'un ilk 300 karesinde (yalnız `person`) eşiğin etkisini sayar: kesinlik ve duyarlılık zıt yönde gider, F1 ortada tepe yapar, kopma sayısı eşikle tekdüze değildir (Şekil 7).

#### 12. Ayarların etkisi: bir model, bir tablo

Aynı YOLO11n ham çıktısına (500 COCO görüntüsü, 82212 tespit) yalnız sonişlemi değiştirip aynı değerlendiriciyi çalıştırdık (Bölüm 6 çıktısı):

![Tablo](gorsel/k1-tab-02.png)

Okuma: (1) mAP eşik 0,7'de tepe yapar; AP\_50 ise eşik düştükçe artar; AR@100 eşik büyüdükçe artar. Olası neden (ölçülmedi): düşük eşik kopya kutuları (FP) siler, bu gevşek eşleşmede (*τ* = 0,5) kesinliği artırır; yüksek eşik her gerçek kutu için daha çok aday bırakır, bu da yüksek *τ*'da iyi yerelleşmiş bir kutu bulma şansını ve duyarlılığı artırır. (2) Sınıfsız NMS her ölçüyü düşürür: farklı sınıftan yakın kutular birbirini siler. (3) Bu modelde Soft-NMS NMS'i geçmedi (mAP 0,4234 ve 0,4280'e karşı 0,4287); Ultralytics'in 0,7 eşikli NMS'i bu modelle birlikte ayarlanmıştır. Başka bir dedektörde ve kalabalık sahnede sonuç farklı olabilir; ölçmeden kabul etme.

![NMS eşiğine göre duyarlılık tavanı ve mAP, AP50](gorsel/k1-sek-05.png)

*Şekil 5. Sol: mükemmel bir dedektörün NMS eşiğine göre ulaşabileceği duyarlılık tavanı (500 COCO görüntüsü, 3504 gerçek kutu; eşik 0,3'te 94, 0,5'te 23, 0,7'de 6 doğru kutu silinir). Sağ: YOLO11n'in mAP ve AP50 değerinin NMS eşiğine göre değişimi; kesikli çizgiler Soft-NMS Gauss.*

![person sınıfının PR eğrisi, zarf ve 101 nokta](gorsel/k1-sek-06.png)

*Şekil 6. 500 COCO görüntüsünde `person` sınıfının PR eğrisi (1069 gerçek kutu). Gri: ham kesinlik (testere dişli). Renkli: sağdan en büyük zarf. Siyah noktalar: 101 ara değer. Sol IoU 0,50 (AP 0,7689), sağ IoU 0,75 (AP 0,5556). Eşik yükselince son duyarlılık 0,8962'den 0,7063'e düşer: ulaşılamayan duyarlılık bölgesi sıfır sayılır.*

![MOT17-09 için güven eşiğine göre kesinlik, duyarlılık, F1 ve kare başına duyarlılık](gorsel/k1-sek-07.png)

*Şekil 7. MOT17-09, ilk 300 kare, `person`. Sol: güven eşiğine göre kesinlik, duyarlılık ve F1; kesikli dikey çizgi en iyi F1 eşiği. Sağ: iki eşikte kare başına duyarlılığın kareden kareye dalgalanması.*

### Elle örnek

Sekiz küçük hesap. Her ara sonucu kâğıda yaz; kodun 1-4. bölümleri aynı sayıları basar (kod çıktısında ondalık ayırıcı noktadır).

#### Adım 1: kutu dönüşümü

- xyxy (10, 20, 50, 80). *w* = 50 − 10 = 40, *h* = 80 − 20 = 60: xywh (10, 20, 40, 60).
- *c*ₓ = (10 + 50)/2 = 30, `c_y = (20 + 80)/2 = 50`: cxcywh (30, 50, 40, 60).
- Geri: *x*₁ = 30 − 40/2 = 10, *y*₁ = 50 − 60/2 = 20, *x*₂ = 30 + 20 = 50, *y*₂ = 50 + 30 = 80. Gidiş-dönüş tam.

#### Adım 2: IoU ailesi

*A* = (0, 0, 4, 4), *B* = (2, 1, 8, 5) için dört sayı Bölüm 3'te adım adım hesaplandı: IoU 0,176471, GIoU 0,026471, DIoU 0,064111, CIoU 0,063814; *v* = 0,015792, *α* = 0,018815. Küçük nesne için kayma: 8×8 kutu *δ* = 1 piksel yatay kayarsa IoU = (8 − 1)/(8 + 1) = 0,7778; *δ* = 2 için 6/10 = 0,6. 100×100 kutuda *δ* = 2: 98/102 = 0,9608.

#### Adım 3: NMS ve Soft-NMS (Şekil 3)

*b*₁ = (0, 0, 10, 10) skor 0,9; *b*₂ = (1, 0, 11, 10) 0,8; *b*₃ = (5, 0, 15, 10) 0,7; *b*₄ = (20, 0, 30, 10) 0,6.

- IoU(*b*₁, *b*₂): kesişim 9·10 = 90; birleşim 100 + 100 − 90 = 110; 0,818182. IoU(*b*₁, *b*₃): kesişim 5·10 = 50, birleşim 150: 0,333333. IoU(*b*₂, *b*₃): kesişim 6·10 = 60, birleşim 140: 0,428571. *b*₄ hepsiyle ayrık: 0.
- **NMS, *ε* = 0,5.** *b*₁ seçilir. *b*₂ (0,818 > 0,5) silinir. *b*₃ (0,333 ≤ 0,5) ve *b*₄ kalır. *b*₃ seçilir; *b*₄ ile IoU 0, kalır. *b*₄ seçilir. Çıktı {*b*₁, *b*₃, *b*₄}.
- **Soft-NMS Gauss, *σ* = 0,5.** *b*₁ seçilir. *b*₂: `e^(−0,818182^2/0,5)=e^(−1,338843)=0,262149`; 0,8·0,262149 = 0,209719. *b*₃: `e^(−0,333333^2/0,5)=e^(−0,222222)=0,800737`; 0,7·0,800737 = 0,560516. *b*₄: değişmez 0,6. Sıra: *b*₄ (0,6) seçilir (kimseyle örtüşmez). Sonra *b*₃ (0,560516) seçilir; *b*₂ ile IoU 0,428571: `e^(−0,428571^2/0,5)=e^(−0,367347)=0,692567`; 0,209719·0,692567 = 0,145244. Son sıra: *b*₁ 0,9, *b*₄ 0,6, *b*₃ 0,560516, *b*₂ 0,145245 (kod).
- **Soft-NMS doğrusal, *N*ₜ = 0,3.** *b*₂: 0,8 (1 − 0,818182) = 0,145455; *b*₃: IoU = 0,333 ≥ 0,3: 0,7·0,666667 = 0,466667. *b*₄ 0,6 seçilir; *b*₃ seçilir; *b*₂: IoU(*b*₂, *b*₃) = 0,428571 ≥ 0,3: 0,145455·(1 − 0,428571) = 0,083117 (kod).

#### Adım 4: TP/FP eşleme ve AP\_50 (Şekil 4)

Bir sınıf, iki görüntü. Gerçek kutular: görüntü 1'de *g*₁ = (0, 0, 100, 100) ve *g*₂ = (200, 0, 300, 100); görüntü 2'de *g*₃ = (0, 0, 100, 100). *G* = 3. Altı tespit:

![Tablo](gorsel/k1-tab-03.png)

- *τ* = 0,5: *d*₁ → *g*₁ TP. *d*₂ → *g*₃ TP. *d*₃: *g*₁ zaten alınmış; başka gerçek kutu ≥ 0,5 değil: FP. *d*₄: 0,30 `< 0,5`: FP. *d*₅: FP. *d*₆ → *g*₂ (0,72): TP.
- Sıra (skora göre): TP TP FP FP FP TP. TPₖ: 1, 2, 2, 2, 2, 3. FPₖ: 0, 0, 1, 2, 3, 3. *r*ₖ = TPₖ/3: 0,333; 0,667; 0,667; 0,667; 0,667; 1. *p*ₖ: 1; 1; 0,667; 0,5; 0,4; 0,5.
- Zarf `p̃_k = max_(j≥k) p_j` (sağdan en büyük): *p̃*₆ = 0,5; *p̃*₅ = max(0,4; 0,5) = 0,5; *p̃*₄ = max(0,5; 0,4; 0,5) = 0,5; *p̃*₃ = max(0,667; 0,5; 0,4; 0,5) = 0,667; *p̃*₂ = 1; *p̃*₁ = 1. Zarf (1; 1; 0,667; 0,5; 0,5; 0,5).
- 101 nokta: her *r*ⱼ için *r*ₖ ≥ *r*ⱼ olan *ilk* *k*'yı bul, `max_(j′≥k) p_(j′)`'yi al. *r*ⱼ ≤ 1/3 (*j* = 0, …, 33, 34 nokta): ilk *k* = 1; değer *p̃*₁ = 1. \(1/32/3\) (*j* = 67, …, 100, 34 nokta): ilk *k* = 6 (*r*₆ = 1); değer *p̃*₆ = 0,5. Toplam 34·1 + 33·1 + 34·0,5 = 84. AP₅₀ = 84/101 = 0,831683 (kod).

#### Adım 5: bütün eşikler ve mAP

Eşleme her eşikte yeniden yapılır. *d*₁ IoU 0,82 olduğu için *τ* ≤ 0,80'e kadar TP; *d*₂ (0,62) *τ* ≤ 0,60'a kadar; *d*₆ (0,72) *τ* ≤ 0,70'e kadar; *d*₃, *d*₄, *d*₅ hiçbir eşikte TP olamaz (*d*₃: *g*₁ *d*₁'in elinde ya da *d*₃'ün 0,57'si eşiğin altında).

![Tablo](gorsel/k1-tab-04.png)

*τ* = 0,65 için: sıra TP FP FP FP FP TP; *r*: 1/3 beş kez, sonra 2/3; *p*: 1; 0,5; 0,333; 0,25; 0,2; 0,333; zarf (1; 0,5; 0,333; 0,333; 0,333; 0,333). *r*ⱼ ≤ 1/3: 34 nokta, *p̃* = 1. \(1/3

2/3\): ulaşılamaz, 0. AP = (34 + 33·0,3333)/101.

`mAP_([.5:.95]) = (3·0,831683 + 2·0,445545 + 2·0,336634 + 3·0)/10 = 4,059405/10 = 0,405941` (kod). AP\_50'den mAP'ye düşüş yerelleştirmeden gelir: üç TP'nin IoU'ları 0,82; 0,62; 0,72 ve yüksek eşikte TP olmaktan çıkarlar.

#### Adım 6: crowd bölgesi

Görüntü 2'ye crowd kutusu *g*₄ = (400, 400, 800, 800) eklenir. *d*₅ = (500, 500, 600, 600) bu bölgenin içindedir: |*d*₅ ∩ *g*₄| = |*d*₅|, `IoU_(crowd) = 1`. *d*₅ ne TP ne FP sayılır; *G* hâlâ 3. *τ* = 0,5: sıra (*d*₅ çıkarılmış) TP TP FP FP TP; *p*: 1; 1; 0,667; 0,5; 0,6; zarf (1; 1; 0,6; 0,6; 0,6). 34 nokta 1, 33 nokta 1, 34 nokta 0,6: (67 + 34·0,6)/101 = 87,4/101 = 0,865347 (kod). mAP = 0,420396.

#### Adım 7: F1 ve eşik seçimi

Adım 4'ün *τ* = 0,5 dizisinde eşiği skorlar boyunca indir (*G* = 3, *F*₁ = 2TP/(2TP + FP + FN)):

![Tablo](gorsel/k1-tab-05.png)

En iyi F1 eşiği 0,8'dir (*F*₁ = 0,8). Dikkat: bu eşik AP'nin içinden çıkmaz; AP yüksek, F1'in tepesi başka noktada olabilir.

#### Adım 8: 101 nokta ve "TP anındaki kesinlik ortalaması"

Sıra TP FP TP FP, *G* = 2: *p* = (1; 0,5; 0,667; 0,5), *r* = (0,5; 0,5; 1; 1), zarf (1; 0,667; 0,667; 0,5). *r*ⱼ ≤ 0,5 (51 nokta): 1. \(0{,}5

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0014_tespit_degerlendirme.py`. Çalıştırma: `asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe -X utf8 -u asama-5\kod\0014_tespit_degerlendirme.py`. GPU yalnız YOLO11n ileri geçişinde (tepe 0,17 GiB) ve NMS gecikme ölçümünde kullanılır; tek çalıştırma yaklaşık 75 saniyedir (GPU kilidi bekleme hariç). Tohum sabit (`manual_seed(0)`, `default_rng(0)`). Ortam: torch 2.15.0+cu132, torchvision 0.29.2+cu132, pycocotools 2.0.11, ultralytics 8.4.223. Veri: COCO val2017'den 500 görüntü (`asama-5/veri/coco/val2017`), MOT17-09 ilk 300 kare (`asama-5/veri/MOT17`). Ağırlık: `yolo11n.pt` (eğitimli; bu derste yalnız ileri geçiş).

**İşlevler.**

- `xyxy_xywh`, `xywh_xyxy`, `xyxy_cxcywh`, `cxcywh_xyxy`: Bölüm 1 dönüşümleri; `box_convert` ile fark 0,0.
- `kesisim_birlesim`, `iou`, `kapsayan`, `giou`, `diou`, `ciou`: *N*×*M* matris; *α* `no_grad` içinde. `torchvision.ops` ile fark 0,0.
- `nms_acgozlu`, `nms_sinif_bazli`, `nms_kaydirma`, `soft_nms`: Bölüm 4. `soft_nms("sert")` = `ops.nms`.
- `coco_bbox_iou`, `_eslestir`, `coco_degerlendir`: Bölüm 5-9. `coco_degerlendir(gt, tespitler, img_ids=None, kat_ids=None)` bir sözlük döndürür: `stats` (12 sayı), `precision`, `recall`. Ders 0015 ve 0016 bu arayüzü çağırır.
- `letterbox`, `adaylar`, `yolo_calistir`, `geri_olcekle`, `tespitlere_cevir`, `sonislem`: YOLO11n ham çıktısı (84 × 8400: 4 kutu + 80 sınıf) → çok etiketli aday listesi → NMS → COCO sonuç listesi.

**Bölümler.**

1. Kutu dönüşümleri ve gidiş-dönüş.
2. IoU ailesi: elle örnek, 400×300 matris karşılaştırması, kayıp ve gradyan tablosu, Şekil 2.
3. NMS: elle örnek, 20 rastgele kümede `nms` ve `batched_nms` ile eşitlik, gecikme.
4. mAP elle örnek (Adım 4-6): `pycocotools` ile karşılaştırma.
5. COCO alt kümesi: YOLO11n, Ultralytics sonişlemiyle eşitlik, 12 sayının `pycocotools` ile karşılaştırması, sınıf başına AP, PR eğrisi (Şekil 6).
6. Ayarların etkisi: `maxDets`, güven eşiği, crowd, alan, NMS türleri, duyarlılık tavanı (Şekil 5).
7. Video: MOT17-09, F1, kopma sayısı (Şekil 7).

Gerçek çıktı (bu makinede çalıştırıldı; `asama-5/kod/cikti/0014_cikti.txt` dosyasından birebir):

```
torch 2.15.0+cu132, torchvision 0.29.2+cu132, pycocotools 2.0.11, ultralytics 8.4.223, cihaz cuda

=== 1. Kutu gösterimleri ===
xyxy    [10.0, 20.0, 50.0, 80.0]
xywh    [10.0, 20.0, 40.0, 60.0]
cxcywh  [30.0, 50.0, 40.0, 60.0]
gidiş-dönüş farkı xywh 5.7e-14, cxcywh 1.1e-13; box_convert farkı cxcywh 0.0e+00, xywh 0.0e+00
eşik 1e-12: GEÇTİ

=== 2. IoU, GIoU, DIoU, CIoU ===
elle örnek: kesişim 6.000000, birleşim 34.000000
  IoU   0.176471
  GIoU  0.026471
  DIoU  0.064111
  CIoU  0.063814
  v = 0.015792, alfa = 0.018815
matris (400x300) torchvision.ops farkı: IoU 0.0e+00, GIoU 0.0e+00, DIoU 0.0e+00, CIoU 0.0e+00
eşik 1e-12: GEÇTİ
kayıp = 1 - ölçü, torchvision kayıplarıyla fark: GIoU 2.0e-11, DIoU 1.2e-11, CIoU 1.1e-11
eşik 1e-6 (torchvision kayıpta birleşime de eps ekler): GEÇTİ
aralık: IoU [0.000, 0.835], GIoU [-0.997, 0.831], DIoU [-0.939, 0.834]
kutu x ekseninde kayıyor (gt [0,0,4,4], tahmin [d,0,d+4,4]); kayıp ve dL/dd:
   d     1-IoU  dIoU   1-GIoU dGIoU  1-DIoU dDIoU  1-CIoU dCIoU
 -8.0  1.000 +0.000  1.333 -0.056  1.400 -0.040  1.400 -0.040
 -4.0  1.000 +0.000  1.000 -0.125  1.200 -0.060  1.200 -0.060
 -2.0  0.667 -0.222  0.667 -0.222  0.744 -0.281  0.744 -0.281
  0.0  0.000 +0.000  0.000 +0.000  0.000 +0.000  0.000 +0.000
  2.0  0.667 +0.222  0.667 +0.222  0.744 +0.281  0.744 +0.281
  6.0  1.000 +0.000  1.200 +0.080  1.310 +0.050  1.310 +0.050

=== 3. NMS ===
elle örnek IoU(b1,b2) 0.818182, IoU(b1,b3) 0.333333, IoU(b2,b3) 0.428571
açgözlü NMS (0.5) tutulan: [1, 3, 4]
Soft-NMS gauss   : b1 0.900000, b4 0.600000, b3 0.560516, b2 0.145245
Soft-NMS dogrusal: b1 0.900000, b4 0.600000, b3 0.466667, b2 0.083117
20 rastgele küme (2000 kutu, 5 sınıf): nms, batched_nms (döngü ve kaydırma), Soft-NMS 'sert' aynı indisler: 20/20 -> GEÇTİ
NMS süresi (ms, n kutu, tek sınıf, IoU eşiği 0.7; torchvision 20, NumPy 3 tekrarın ortancası):
  n= 1000: tutulan   976; NumPy (bu ders)    24.13, torchvision CPU    0.66, torchvision cuda   0.40
  n= 5000: tutulan  4560; NumPy (bu ders)   180.11, torchvision CPU   14.60, torchvision cuda   2.26
  n=20000: tutulan 15638; NumPy (bu ders)  1862.96, torchvision CPU  226.40, torchvision cuda  17.02

=== 4. mAP elle örnek ===
eşik   AP (bu ders)  AP (pycocotools)
0.50   0.831683      0.831683
0.55   0.831683      0.831683
0.60   0.831683      0.831683
0.65   0.445545      0.445545
0.70   0.445545      0.445545
0.75   0.336634      0.336634
0.80   0.336634      0.336634
0.85   0.000000      0.000000
0.90   0.000000      0.000000
0.95   0.000000      0.000000
mAP@[.5:.95] 0.405941 (pycocotools 0.405941); mAP@.5 0.831683
IoU 0.5: skor 0.9 0.8 0.7 0.6 0.5 0.4 | TP 110001 | R 0.333 0.667 0.667 0.667 0.667 1.000 | P 1.000 1.000 0.667 0.500 0.400 0.500
crowd bölgesi eklenince (d5 yok sayılır): AP@.5 0.865347 (pycocotools 0.865347), mAP 0.420396 (pycocotools 0.420396)
elle örnek precision dizisi farkı 0.0e+00: GEÇTİ

=== 5. COCO val2017 alt kümesi: YOLO11n + kendi sonişlem + mAP ===
500 görüntü, 3541 gerçek kutu (37 crowd), 78 sınıf
GT örneği: {'segmentation': '[çokgen...]', 'area': 88.52115000000006, 'iscrowd': 0, 'image_id': 37777, 'bbox': [102.49, 118.47, 7.9, 17.31], 'category_id': 64, 'id': 22328}
crowd örneği: iscrowd 1 segmentation anahtarları ['counts', 'size'] bbox [320, 103, 39, 26] area 747
alan sınıfı (küçük/orta/büyük) 'area' ile [1469, 1200, 872], bbox w*h ile [1104, 1235, 1202]
YOLO11n ileri geçiş + aday süzme: 10.3 s; aday sayısı (güven > 0.001) ortanca 510, en çok 5290; güven > 0.25 ortanca 27
Ultralytics non_max_suppression ile aynı tespit kümesi: bizim float64 sonişlem 15/20, float32 + kaydırma hilesiyle 20/20
gerçek adaylarda kendi NMS = torchvision batched_nms: 50/50 görüntü
tespit sayısı 82212; ilk tespit: {'image_id': 139, 'category_id': 72, 'bbox': [5.785919189453125, 167.317626953125, 148.94976806640625, 94.38427734375], 'score': 0.936937153339386}
süre: bu ders 1.9 s, pycocotools 4.4 s
ölçü                         bu ders  pycocotools
AP @[.50:.95] all  100      0.428736     0.428736
AP @.50       all  100      0.583824     0.583824
AP @.75       all  100      0.475941     0.475941
AP @[.50:.95] small 100     0.243871     0.243871
AP @[.50:.95] medium 100    0.470508     0.470508
AP @[.50:.95] large 100     0.601713     0.601713
AR @[.50:.95] all    1      0.344602     0.344602
AR @[.50:.95] all   10      0.576265     0.576265
AR @[.50:.95] all  100      0.621315     0.621315
AR @[.50:.95] small 100     0.415537     0.415537
AR @[.50:.95] medium 100    0.676947     0.676947
AR @[.50:.95] large 100     0.798659     0.798659
en büyük fark: stats 0.0e+00, precision dizisi (10x101x80x4x3) 0.0e+00, recall 0.0e+00
eşik 1e-12: GEÇTİ
skorlar 0.1 adımına yuvarlanınca (eşitlikler): mAP 0.410541 / 0.410541, fark 0.0e+00 -> GEÇTİ
sınıf başına AP (en iyi 3 ve en kötü 3): giraffe 0.903 (AP50 1.000); bear 0.862 (AP50 1.000); cat 0.832 (AP50 0.976); spoon 0.074 (AP50 0.118); toothbrush 0.000 (AP50 0.000); scissors 0.000 (AP50 0.000)
GT'si olan sınıf sayısı 78; mAP = bunların ortalaması 0.428736
person IoU 0.50: 1069 GT, son duyarlılık 0.8962, AP 0.768942
person IoU 0.75: 1069 GT, son duyarlılık 0.7063, AP 0.555599

=== 6. Değerlendirme ayarlarının etkisi ===
maxDets etkisi, AP@[.5:.95]: 1 -> 0.2967, 10 -> 0.4226, 100 -> 0.4287
güven eşiği 0.25 ile süzüp değerlendirme: mAP 0.3712 (0.001 ile 0.4287), AP50 0.4873 (0.5838); tespit 2679 / 82212
crowd'u normal kutu sayınca: mAP 0.4259 (doğrusu 0.4287), AR100 0.6195 (0.6213)
'area' yerine bbox w*h: AP küçük/orta/büyük 0.1980/0.3960/0.5876 (doğrusu 0.2439/0.4705/0.6017)
sonişlem türü      mAP      AP50     AR100
NMS 0.5            0.4243   0.5937   0.5909
NMS 0.6            0.4271   0.5897   0.6065
NMS 0.7            0.4287   0.5838   0.6213
NMS 0.8            0.4254   0.5727   0.6278
NMS 0.7 sınıfsız   0.4174   0.5674   0.5654
Soft-NMS gauss     0.4234   0.5789   0.6188
Soft-NMS doğrusal  0.4280   0.5882   0.6188
aynı sınıftan GT çifti: IoU > 0.5 olan 28, IoU > 0.7 olan 6 (3504 GT)
kusursuz dedektör + NMS: eşik -> silinen doğru kutu (duyarlılık tavanı) : 0.3: 94 (0.9732), 0.4: 45 (0.9872), 0.5: 23 (0.9934), 0.6: 13 (0.9963), 0.7: 6 (0.9983), 0.8: 4 (0.9989)

=== 7. Video: kare bazlı değerlendirme ve güven eşiği (MOT17-09, ilk 300 kare) ===
300 kare, 2917 hedef kutu, 2018 yok sayılan kutu
AP50 0.7090 (pycocotools 0.7090), AP@[.5:.95] 0.4244 (pycocotools 0.4244)
 eşik    kesinlik  duyarlılık  F1      kopma
 0.100  0.5959    0.7295      0.6560  60
 0.250  0.7838    0.7021      0.7407  67
 0.433  0.8987    0.6661      0.7651  76
 0.500  0.9348    0.6294      0.7523  103
 0.700  0.9648    0.4601      0.6230  71
F1'i en büyük yapan eşik 0.433 (F1 0.7651); iz sayısı 17
eşik 0.250: kare başına duyarlılık ortalama 0.7103, std 0.1312, en düşük 0.4167
eşik 0.433: kare başına duyarlılık ortalama 0.6744, std 0.1435, en düşük 0.2857

tepe GPU belleği 0.17 GiB
toplam süre 75 s
```

**Çıktıdan okunanlar.**

- Bölüm 1-3: dönüşüm ve IoU ailesi ≤ 10⁻¹³, `torchvision.ops` matris farkı 0,0; kayıp farkı 10⁻¹¹ (torchvision kayıp birleşime *ε* ekler). NMS ve Soft-NMS "sert", 20 rastgele kümede torchvision ile aynı indisler.
- Bölüm 4: elle örneğin 10 eşiğin hepsinde fark 0,0; `precision` dizisi birebir.
- Bölüm 5: 12 özet sayının hepsi `pycocotools` ile aynı; 10×101×80×4×3 `precision` dizisinin farkı 0,0. Skorlar 0,1 adımına yuvarlanıp çok sayıda eşitlik üretilince de fark 0,0: eşit skorlu sıralama (kararlı `mergesort`) `pycocotools` ile aynıdır. Süre: bu ders 1,9 s, `pycocotools` 4,4 s (alt küme).
- Ultralytics `non_max_suppression` ile aynı tespit kümesi: float64 sonişlemde 15/20, float32 + kaydırma hilesiyle 20/20 (Bölüm 4'teki uyarı).
- Not: kodun Bölüm 3'ündeki gecikme ölçümü her çalıştırmada birkaç yüzde oynar; diğer bütün sayılar tohumla sabittir.

Bu derste eğitim yoktur; model YOLO11n bir hazır ağdır. Amaç modelin kalitesi değil, değerlendiricinin doğruluğudur: sıfırdan yazılan değerlendirici ile `pycocotools` arasında sıfır fark.

### Sık yapılan hatalar

**Hata 1: Kesişimi sıfıra kırpmamak.** Belirti: uzak kutuların IoU'su 0'dan büyük; NMS birbirinden çok uzak kutuları siler; ya da kayıp negatif çıkar. Neden: ayrık kutularda min(*x*₂) − max(*x*₁) ve min(*y*₂) − max(*y*₁) negatiftir; iki negatif sayının çarpımı pozitif "kesişim" üretir. Düzeltme: her boyutta `clamp(min=0)` (Bölüm 2). Test: ayrık iki kutunun IoU'su tam 0 olmalı.

**Hata 2: Güven eşiği yüksekken mAP ölçmek.** Belirti: mAP, makalenin ya da `model.val()`'in sayısından birkaç puan düşük. Neden: AP'ye alt skorlu tespitler yalnız katkı yapar (Bölüm 8, teorem); eşiği 0,25'e çekmek 82212 tespiti 2679'a indirir ve mAP'yi 0,4287'den 0,3712'ye düşürür. Düzeltme: değerlendirmede güven eşiği 0,001, NMS sonrası en çok 100-300 tespit. Üretim eşiğini ayrıca seç (Bölüm 11).

**Hata 3: Sonuç dosyasında biçim ve kimlik hatası.** Belirti: mAP 0'a yakın, hata vermeden. Neden: (a) `bbox` xyxy yazılmış, xywh bekleniyor: *w*, *h* çok büyük; (b) `category_id` 0-79, COCO kimlikleri 1-90 aralığında seyrek; (c) kutu letterbox'lı 640 koordinatında, özgün görüntüde değil. Düzeltme: `coco80_to_coco91_class`, `xyxy_xywh`, `geri_olcekle`. Sağlama: gerçek kutuları (crowd'suz) skor 1'le tespit olarak yaz ve değerlendir; AP tam 1,0 çıkmalı (ilk 100 görüntüde bu dersin değerlendiricisi 1,0 verdi).

**Hata 4: Sınıf bağımsız NMS ile ölçmek.** Belirti: kalabalık ve karışık sahnelerde (insan + sırt çantası) AR düşük. Neden: farklı sınıfların kutuları birbirini siler. Ölçüm: sınıfsız NMS mAP'yi 0,4287'den 0,4174'e, AR@100'ü 0,6213'ten 0,5654'e indirir. Düzeltme: `batched_nms` ya da sınıf başına NMS. Dikkat: kaydırma hilesi float32'de 0,06 piksel yuvarlar (Bölüm 4).

**Hata 5: Küçük/orta/büyük sınırını w·h ile çizmek.** Belirti: AP\_*S* ve AP\_*L* makale tablosundan farklı. Neden: COCO `area` alanı maske alanıdır, kutu alanı değil (Bölüm 7). Ölçüm: AP\_*S* 0,2439 yerine 0,1980. Düzeltme: GT'nin `area` alanını kullan. Tespit alanı ise *w*·*h*'dir.

**Hata 6: Soft-NMS çıktısını yeniden sıralamamak.** Belirti: Soft-NMS ile mAP düşer ya da değişmez. Neden: skor değiştikten sonra kutuların sırası değişir; çıktıyı seçim sırasıyla bırakmak AP'nin dayandığı skor sırasını bozar. Düzeltme: yeni skora göre sırala, max det sınırını sıralamadan sonra uygula. Eşik altına inen kutuyu (*s* ≤ 0,001) çıkar.

**Hata 7: Eşiği test karelerinde seçmek, AP'yi eşik gibi okumak.** Belirti: videoda saha başarımı rapordaki F1'den düşük; AP yüksek ama canlıda çok yanlış alarm. Neden: (a) eşik, raporlanan aynı karelerde en iyi F1'e göre seçilmiştir: iyimser. (b) AP bütün eşikleri ortalar, hiçbir eşiğin başarımı değildir (Bölüm 11: AP\_50 0,7090, ama eşik 0,433'te F1 0,7651 ve duyarlılık 0,6661). Düzeltme: eşiği doğrulama karelerinde seç, ayrı karelerde raporla; kopma sayısını da yaz.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *A* = (0, 0, 10, 10) ve *B* = (5, 5, 15, 15) kutularının GIoU'su nedir?

a) 0,1429

b) −0,0794

c) −0,2222

d) 0,3333

**Soru 2.** Üç kutu, skorlar 0,9; 0,8; 0,7. IoU(*b*₁, *b*₂) = 0,6, IoU(*b*₂, *b*₃) = 0,6, IoU(*b*₁, *b*₃) = 0,33. Açgözlü NMS, *ε* = 0,5, hangi kutuları tutar?

a) Yalnız *b*₁

b) *b*₁ ve *b*₂

c) *b*₁ ve *b*₃

d) Yalnız *b*₂, çünkü orta kutu iki komşuyla da örtüşür

**Soru 3.** Bir sınıfın sıralı tespitleri TP, FP, TP, FP; gerçek kutu sayısı 2; IoU eşiği sabit. COCO'nun 101 noktalı AP'si nedir?

a) 0,8350

b) 0,8333

c) 0,6667

d) 0,5000

**Soru 4.** Aynı modelin çıktısında güven eşiğini 0,001'den 0,25'e çekip mAP'yi yeniden hesaplıyorsun. Ne beklersin?

a) mAP artar, çünkü düşük skorlu FP'ler kalkar

b) mAP aynı kalır, çünkü AP skorlara değil sıraya bakar

c) Yalnız AP\_50 değişir

d) mAP azalır ya da aynı kalır, çünkü sıranın sonundaki tespitler çıkar

**Soru 5.** Bir crowd (`iscrowd=1`) bölgesinin tamamen içinde üç tespit var; başka gerçek kutuyla eşleşmiyorlar. COCO değerlendirmesinde ne olurlar?

a) Biri TP, ikisi FP

b) Üçü de FP

c) Üçü de yok sayılır: ne TP ne FP; crowd kutusu duyarlılık paydasına girmez

d) Üçü de TP, crowd kutusu paydaya girer

### Kendin yap

1. **Kayma ve eşik.** (a) 8×8 piksellik bir nesnede IoU ≥ 0,75 için yatay kayma en çok kaç piksel olabilir? 64×64 için? (b) Köşegen kayma (*δ*, *δ*) için IoU'yu *w* ve *δ* ile yaz; *w* = 8, *δ* = 1 için değerini bul. (c) Küçük nesne AP'sinin düşük olmasını bununla açıkla. **Cevap:**  (a) *δ* ≤ *w*(1 − *τ*)/(1 + *τ*). *w* = 8: 8·0,25/1,75 = 1,143 piksel. *w* = 64: 9,143 piksel. Kayma oranı aynı (%14,3) ama mutlak hata payı 8 kat farklı. (b) Kesişim (*w* − *δ*)²; birleşim 2*w*² − (*w* − *δ*)². *w* = 8, *δ* = 1: 49/(128 − 49) = 49/79 = 0,6203. Köşegen 1 piksellik kayma bile 0,75'in altına düşürür. (c) Küçük nesnede 1 piksel (merdiven etkisi, etiket gürültüsü, ağın adım 8-32'lik çözünürlüğü) IoU'yu *τ* altına iter; aynı mutlak hata büyük nesnede önemsizdir. Üstelik adım *s*'li öznitelik haritası kutuyu *s*/2 piksel yakınlıkta yerleştirebilir (Ders 0015). Kodun Bölüm 5 çıktısında AP\_*S* 0,2439, AP\_*L* 0,6017'dir.
2. **NMS ve Soft-NMS elle.** *b*₁ = (0, 0, 10, 10) 0,9; *b*₂ = (2,5, 0, 12,5, 10) 0,8; *b*₃ = (5, 0, 15, 10) 0,7. (a) IoU'ları bul. (b) *ε* = 0,5 NMS'in çıktısı? (c) Soft-NMS Gauss (*σ* = 0,5) sonunda üç kutunun skoru ve sırası? Kodun `soft_nms` işleviyle doğrula. **Cevap:**  (a) Kayma 2,5: (10 − 2,5)/(10 + 2,5) = 0,6 hem (*b*₁, *b*₂) hem (*b*₂, *b*₃) için; kayma 5: 5/15 = 0,3333 (*b*₁, *b*₃) için. (b) *b*₁ tutulur; *b*₂ (0,6) silinir; *b*₃ (0,333) kalır ve tutulur. Çıktı {*b*₁, *b*₃}. (c) *b*₁ seçilir. *b*₂: `f = e^(−0,36/0,5) = e^(−0,72) = 0,486752`, skor 0,8·0,486752 = 0,389402. *b*₃: `f=e^(−0,111111/0,5)=0,800737`, skor 0,560516. *b*₃ seçilir (0,5605 > 0,3894). *b*₂: IoU(*b*₂, *b*₃) = 0,6: 0,389402·0,486752 = 0,189542. Sıra *b*₁ (0,9), *b*₃ (0,5605), *b*₂ (0,1895). Kod: [1, 3, 2] ve [0,9; 0,560516; 0,189542]. NMS *b*₂'yi tamamen siler; Soft-NMS 0,19 skorla tutar: AP'de bu kutu sıranın dibinde olur, bir FP ise zarara az, bir TP ise duyarlılığa katkı yapar.
3. **AP'yi elle hesapla.** Bir sınıf, *G* = 5, IoU 0,5. Skor sırasıyla yedi tespit: TP, TP, FP, TP, FP, FP, TP. (a) *r*ₖ, *p*ₖ ve zarfı yaz. (b) 101 noktalı AP'yi bul. (c) Eşiği 4. tespitin altına çekersen (ilk dört tespit kalır) AP ne olur? Kodun `coco_degerlendir` işleviyle tek görüntülük bir kümeyle doğrula. **Cevap:**  (a) TPₖ: 1, 2, 2, 3, 3, 3, 4. FPₖ: 0, 0, 1, 1, 2, 3, 3. *r*ₖ: 0,2; 0,4; 0,4; 0,6; 0,6; 0,6; 0,8. *p*ₖ: 1; 1; 0,667; 0,75; 0,6; 0,5; 0,571. Zarf (sağdan en büyük): (1; 1; 0,75; 0,75; 0,6; 0,571; 0,571). (b) *r*ⱼ ≤ 0,2 (21 nokta): 1. \(0{,}20{,}8\) (20 nokta): 0. AP = (21 + 20 + 15 + 11,43)/101 = 67,43/101 = 0,6676 (kod 0,667610). Kayan nokta uyarısı: *r* = 0,6 ve 3/5 eşit çıkmalıdır; `linspace` ve bölme farklı yuvarlarsa tek bir nokta kayar. (c) Ilk dört tespit: TP, TP, FP, TP; son duyarlılık 0,6; *r*ⱼ > 0,6 noktaları (40 nokta) sıfır olur; *r* ∈ (0,4; 0,6] için *p̃* = 0,75 kalır. AP = (21 + 20 + 15)/101 = 0,5545. AP düştü (0,6676 → 0,5545): Bölüm 8'in teoremi.

**Medium yazısı fikri.** Başlık: "mAP'yi sıfırdan yazdım: pycocotools'la 0,0 fark, ve düşündüğümden fazla ayar." Üç şekil: (1) elle örnekteki TP/FP dizisi, PR noktaları ve zarf (Şekil 4); (2) NMS eşiğinin mAP ve AP\_50 üzerindeki zıt etkisi ve duyarlılık tavanı (Şekil 5); (3) güven eşiği 0,25'e çekilince 0,4287 → 0,3712 düşüşü.

## Konu 2: İki aşamalı tespit: Faster R-CNN

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html)): xyxy biçimindeki *A* = (20, 10, 120, 60) ve *B* = (30, 5, 150, 85) kutularının IoU'su nedir? Açgözlü NMS bu IoU'yu nasıl kullanır?

**Soru 2.** Soru 2 ([Ders 0002](0002-alici-alan-havuzlama-derinlik-ayrik.html)): Toplam adımı *s* = 16 olan bir öznitelik haritasında hücre (*i*, *j*) görüntünün hangi noktasına karşılık gelir? Alıcı alan bu hücreden büyük mü küçük mü?

**Soru 3.** Soru 3 ([Ders 0005](0005-resnet-ailesi.html)): ResNet-50'nin dört aşamasının (conv2..conv5) çıkış kanal sayısı ve adımı nedir?

### Neden gerekli

Sınıflandırma "görüntüde ne var?" sorusunu cevaplar. Nesne tespiti (object detection) iki soruyu birlikte cevaplar: "ne var?" ve "nerede?". Çıkış, her nesne için bir kutu, bir sınıf ve bir skordur. Kutu sayısı görüntüden görüntüye değişir; bu, sabit boyutlu çıkış veren bir sınıflandırıcıyla doğrudan çözülmez.

İlk derin tespit ailesi bu sorunu iki aşamaya böldü. Birinci aşama "nesne olabilecek" birkaç bin bölge önerir (region proposal). İkinci aşama her öneriyi sınıflandırır ve kutusunu düzeltir. R-CNN, Fast R-CNN ve Faster R-CNN bu fikrin üç adımıdır (D2L §32.8). Faster R-CNN birinci aşamayı da sinir ağıyla yapar; ILSVRC ve COCO 2015 yarışmalarında birinci olan sistemlerin temelidir (Faster R-CNN §1).

Mühendis için üç pratik neden var. (1) torchvision, Detectron2 ve MMDetection'daki iki aşamalı modellerin her parçası bu derste kurulur: çapa, RPN, RoIAlign, FPN. (2) Aynı parçalar başka görevlerde de çalışır: Mask R-CNN (Ders 0025) aynı iskelete maske dalı ekler; RoIAlign poz tahmini ve takipte de kullanılır. (3) Çapa, kutu kodlaması, eşleme eşiği ve smooth L1, tek aşamalı modellerde de aynıdır (Ders 0016). Bu derste öğrenilen hatalar (yanlış en-boy oranı kuralı, yarım piksel kayması, kod çözmede taşma) her tespit kodunda tekrar karşına çıkar.

### Sezgi

**Önce nerede, sonra ne.** Bir fotoğrafta nesneler toplam alanın küçük bir kısmını kaplar. Her olası kutuyu her sınıf için ayrıntılı incelemek pahalıdır. İki aşamalı tespit, ucuz bir süzgeçle "nesneye benzeyen" bölgeleri seçer; pahalı inceleme yalnız bu bölgelere yapılır. Faster R-CNN'de süzgeç RPN'dir; makale onu birleşik ağın "dikkat" mekanizması diye anlatır: RPN, Fast R-CNN'e nereye bakacağını söyler (Faster R-CNN §3).

**Çapa: referans kutu.** Ağ kutuyu sıfırdan tahmin etmez. Öznitelik haritasının her hücresine birkaç sabit kutu yerleşir: farklı boyut ve en-boy oranında. Bunlara çapa (anchor) denir. Ağ her çapa için iki şey söyler: "bu çapa bir nesne mi?" (nesnelik, objectness) ve "nesneye uymak için çapa ne kadar kaymalı ve büyümeli?" (kutu regresyonu, box regression). Çapalar bir "regresyon referansları piramidi"dir: görüntü piramidi ya da filtre piramidi kurmadan çok ölçekli kutu verir (Faster R-CNN §3.1.1, Şekil 1).

**Öneriden özniteliğe.** İkinci aşama her öneri için sabit boyutlu bir öznitelik ister: tam bağlı katmanlar sabit girdi boyu bekler. RoI Pooling (Fast R-CNN) öneriyi 7×7 bölmeye ayırıp her bölmenin en büyüğünü alır; ama koordinatları tam sayıya yuvarlar. RoIAlign (Mask R-CNN) yuvarlamaz; ara noktaları çift doğrusal ara değerlemeyle okur. Yarım hücrelik hata adım 16'da 8 pikseldir: küçük nesnede kutuyu kaydırır.

**Ölçek sorunu ve FPN.** Küçük nesne derin katmanda birkaç hücreye sığar; büyük nesne sığ katmanda bağlamsız kalır. Öznitelik piramidi ağı (FPN) her ölçekte anlamca güçlü bir harita üretir: derin haritayı yukarı örnekleyip sığ haritaya ekler. Küçük öneri ince haritadan, büyük öneri kaba haritadan okunur (FPN §3-4).

![Faster R-CNN akışı: omurga ve FPN, RPN önerileri, RoIAlign, kafa ve son işleme](gorsel/k2-sek-01.png)

*Şekil 1. Faster R-CNN, FPN'li sürüm (Faster R-CNN Şekil 2; FPN §4). Omurga ve FPN görüntü başına bir kez çalışır. RPN aynı haritalardan sınıfsız öneri üretir. RoIAlign her öneriye uygun piramit seviyesinden 7×7 öznitelik keser. Kafa sınıfı ve sınıfa özgü kutu düzeltmesini verir. Sayılar bu dersin kodundaki 139 numaralı COCO görüntüsünden gelir.*

### Matematik: adım adım

**Gösterim.** Kutu köşe biçiminde (*x*₁, *y*₁, *x*₂, *y*₂) (xyxy) ya da merkez biçiminde (*x*, *y*, *w*, *h*): *w* = *x*₂ − *x*₁, *h* = *y*₂ − *y*₁, *x* = *x*₁ + *w*/2, *y* = *y*₁ + *h*/2 (Ders 0014). Çapa *a*, gerçek kutu (ground truth) *g*, tahmin edilen kutu *b̂*. Alt indis *a* çapanın, yıldız gerçek kutunun değeridir (makalenin *x*ₐ, *x*\* yazımı). Toplam adım (stride) *s*. Konum başına çapa sayısı *k* (makalenin simgesi). Sınıf sayısı *C*; arka plan ayrı bir sınıftır, kafada *C* + 1 çıkış vardır. Kayıp *L*. Logaritma doğal logaritmadır, ln; seviye formülünde taban 2 gerekir, log₂.

#### 1. Görev ve iki aşamanın işi

![Türetme kartı: 1. Görev ve iki aşamanın işi](gorsel/k2-tur-01.png)

*Türetme kartı: Görev ve iki aşamanın işi (adımlar numaralı).*

#### 2. R-CNN ve Fast R-CNN'in darboğazı

![Türetme kartı: 2. R-CNN ve Fast R-CNN'in darboğazı](gorsel/k2-tur-02.png)

*Türetme kartı: R-CNN ve Fast R-CNN'in darboğazı (adımlar numaralı).*

#### 3. Çapa kutuları: ölçek, en-boy oranı, yerleşim

![Türetme kartı: 3. Çapa kutuları: ölçek, en-boy oranı, yerleşim](gorsel/k2-tur-03.png)

*Türetme kartı: Çapa kutuları: ölçek, en-boy oranı, yerleşim (adımlar numaralı).*

**Dikkat: oran kuralı kütüphaneye göre değişir.** torchvision *r* = *h*/*w* kullanır (`AnchorGenerator` belgesi: "aspect ratio = height / width"). D2L §32.4.1 *r*'yi genişlik/yükseklik diye tanımlar: genişlik ∝ *s*√*r*. Makale yalnız "1:1, 1:2, 2:1" yazar. Üç oranın kümesi simetrik olduğu için çapa kümesi aynıdır; ama tek bir oran (ör. yalnız 2) verirsen iki kütüphane birbirine dik kutular üretir.

#### 4. Bölge öneri ağı (RPN)

![Türetme kartı: 4. Bölge öneri ağı (RPN)](gorsel/k2-tur-04.png)

*Türetme kartı: Bölge öneri ağı (RPN) (adımlar numaralı).*

#### 5. Kutu kodlaması ve kod çözme

Faster R-CNN denklem (2), R-CNN'in parametreleştirmesini izler:

![Formül: t_x = \frac{x - x_a}{w_a},\quad t_y = \frac{y - y_a}{h_a},\quad t_w = \ln\frac{w}{w_a},\quad t_h = \ln\frac{h}{h_a},](gorsel/k2-form-01.png)

![Formül: t^*_x = \frac{x^* - x_a}{w_a},\quad t^*_y = \frac{y^* - y_a}{h_a},\quad t^*_w = \ln\frac{w^*}{w_a},\quad t^*_h = \ln\frac{h^*}{h_a}.](gorsel/k2-form-02.png)

![Türetme kartı: 5. Kutu kodlaması ve kod çözme](gorsel/k2-tur-05.png)

*Türetme kartı: Kutu kodlaması ve kod çözme (adımlar numaralı).*

![Çapa ve gerçek kutu: merkezler arası kayma ve boyut oranları](gorsel/k2-sek-02.png)

*Şekil 2. Elle örneğin geometrisi (Adım 2-3). Mavi çerçeve çapa, turuncu kesikli çerçeve gerçek kutu. Ok, çapa merkezinden gerçek kutu merkezine giden kaymadır; `t_x, t_y` bu kaymanın çapa boyuna oranı, `t_w, t_h` boyut oranının logaritmasıdır (Faster R-CNN denklem (2)).*

#### 6. Eşleme eşikleri ve pozitif/negatif örnekleme

![Türetme kartı: 6. Eşleme eşikleri ve pozitif/negatif örnekleme](gorsel/k2-tur-06.png)

*Türetme kartı: Eşleme eşikleri ve pozitif/negatif örnekleme (adımlar numaralı).*

**Dikkat: 1:1 mi 1:3 mü?.** İki oran iki ayrı aşamaya aittir. RPN: 256 çapa, en çok 1:1 (Faster R-CNN §3.1.3). İkinci aşama: 512 (ya da 128) RoI, %25 pozitif, yani 1:3 (Fast R-CNN'den gelir; torchvision varsayılanı). Bir kaynakta "1:3" görürsen RPN'e değil kafaya bak.

#### 7. RPN kaybı

Faster R-CNN denklem (1), bir görüntü için:

![Formül: L(\{p_i\}, \{t_i\}) = \frac{1}{N_{cls}}\sum_i L_{cls}(p_i, p_i^*) + \lambda\,\frac{1}{N_{reg}}\sum_i p_i^*\, L_{reg}(t_i, t_i^*).](gorsel/k2-form-03.png)

![Türetme kartı: 7. RPN kaybı](gorsel/k2-tur-07.png)

*Türetme kartı: RPN kaybı (adımlar numaralı).*

#### 8. Smooth L1 kaybı

Fast R-CNN'in tanımı (Faster R-CNN §3.1.2 onu "[2]'de tanımlanan dayanıklı kayıp" diye anar):

![Formül: \mathrm{smooth}_{L_1}(x) = \begin{cases} 0{,}5\,x^2, & |x| < 1 \\ |x| - 0{,}5, & \text{aksi hâlde.} \end{cases}](gorsel/k2-form-04.png)

![Türetme kartı: 8. Smooth L1 kaybı](gorsel/k2-tur-08.png)

*Türetme kartı: Smooth L1 kaybı (adımlar numaralı).*

#### 9. RoI Pooling ve nicemleme hatası

![Türetme kartı: 9. RoI Pooling ve nicemleme hatası](gorsel/k2-tur-09.png)

*Türetme kartı: RoI Pooling ve nicemleme hatası (adımlar numaralı).*

#### 10. RoIAlign ve çift doğrusal ara değerleme

![Türetme kartı: 10. RoIAlign ve çift doğrusal ara değerleme](gorsel/k2-tur-10.png)

*Türetme kartı: RoIAlign ve çift doğrusal ara değerleme (adımlar numaralı).*

![RoI Pooling ve RoIAlign karşılaştırması: nicemlenmiş bölmeler ve örnek noktaları](gorsel/k2-sek-03.png)

*Şekil 3. Elle örnek Adım 6'nın geometrisi; ızgara çizgileri hücre merkezlerinden geçer (hücre *j* merkezi *x* = *j*). Görüntüde 8..40 piksellik kutu, adım 16'da hücre indisi 0..2'ye düşer. RoI Pooling köşeleri 0,5 → 1 ve 2,5 → 3 diye yuvarlar ve 3×3 hücreyi (turuncu) okur: bir hücre sağa ve aşağı kayar. RoIAlign gerçek kutuyu (mavi) dört bölmeye ayırır ve her bölmede dört noktayı ara değerler.*

#### 11. Öznitelik piramidi ağı (FPN)

![Türetme kartı: 11. Öznitelik piramidi ağı (FPN)](gorsel/k2-tur-11.png)

*Türetme kartı: Öznitelik piramidi ağı (FPN) (adımlar numaralı).*

![FPN: aşağıdan yukarı yol, yanal 1x1 bağlantılar, yukarıdan aşağı yol ve 3x3 düzeltme](gorsel/k2-sek-04.png)

*Şekil 4. FPN yapı taşı (FPN §3, Şekil 3). Sol: omurganın aşamaları, adım 4'ten 32'ye. Turuncu oklar: kanalları 256'ya indiren 1×1 yanal evrişim. Mavi oklar: *M*ₗ₊₁'in en yakın komşuyla 2 kat yukarı örneklenip Latₗ(*C*ₗ)'ye eklenmesi. Sağ: her *M*ₗ'den 3×3 evrişimle *P*ₗ. Kod bu akışı sıfırdan yazar ve torchvision'un FPN çıkışıyla aynı sayıyı alır.*

#### 12. İki aşamalı kayıp ve eğitim

![Türetme kartı: 12. İki aşamalı kayıp ve eğitim](gorsel/k2-tur-12.png)

*Türetme kartı: İki aşamalı kayıp ve eğitim (adımlar numaralı).*

#### 13. Çıkarım akışı

Kodun 7. bölümü bu adımları sıfırdan yazar. Sayılar 139 numaralı COCO görüntüsünden (426×640) ve torchvision R50-FPN varsayılanlarından gelir.

![Türetme kartı: 13. Çıkarım akışı](gorsel/k2-tur-13.png)

*Türetme kartı: Çıkarım akışı (adımlar numaralı).*

#### 14. Mask R-CNN'e uzanım

![Türetme kartı: 14. Mask R-CNN'e uzanım](gorsel/k2-tur-14.png)

*Türetme kartı: Mask R-CNN'e uzanım (adımlar numaralı).*

#### 15. İki aşamalı tespitin hız-doğruluk konumu

![Türetme kartı: 15. İki aşamalı tespitin hız-doğruluk konumu](gorsel/k2-tur-15.png)

*Türetme kartı: İki aşamalı tespitin hız-doğruluk konumu (adımlar numaralı).*

### Elle örnek

Yedi küçük hesap. Her ara sonucu kâğıda yaz; kodun 1. bölümü aynı sayıları basar (kod çıktısında ondalık ayırıcı noktadır).

#### Adım 1: bir konumdaki üç çapa

- *S* = 128, *r* ∈ {0,5; 1; 2}, *r* = *h*/*w*. √(0,5) = 0,707107, 1/√(0,5) = 1,414214.
- *r* = 0,5: *w* = 128·1,414214 = 181,019, *h* = 128·0,707107 = 90,510. Yarılar 90,510 ve 45,255. Yuvarla: (−91, −45, 91, 45).
- *r* = 1: (−64, −64, 64, 64). *r* = 2: *w* ile *h* yer değiştirir: (−45, −91, 45, 91).
- Alanlar: 182·90 = 16380, 128·128 = 16384, 90·182 = 16380. Yuvarlama alanı 4/16384 = %0,02 bozar.
- Adım 16, hücre (*i*, *j*) = (2, 3): kaydırma (*js*, *is*) = (48, 32). Çapalar (−43, −13, 139, 77), (−16, −32, 112, 96), (3, −59, 93, 123). Görüntünün dışına taşan köşeler normaldir; RPN tahmini kırpılır.

#### Adım 2: kodlama ve kod çözme

- Çapa *a* = (20, 10, 120, 60): *w*ₐ = 100, *h*ₐ = 50, *x*ₐ = 20 + 50 = 70, *y*ₐ = 10 + 25 = 35.
- Gerçek kutu *g* = (30, 5, 150, 85): *w*\* = 120, *h*\* = 80, *x*\* = 30 + 60 = 90, *y*\* = 5 + 40 = 45.
- *t*ₓ\* = (90 − 70)/100 = 0,2. `t_y* = (45 − 35)/50 = 0,2`. `t_w* = ln(120/100) = ln 1,2 = 0,182322`. *t*ₕ\* = ln(80/50) = ln 1,6 = 0,470004.
- Ağırlık (10, 10, 5, 5): (2; 2; 0,911608; 2,350018).
- Kod çözme: *x* = 70 + 0,2·100 = 90, *y* = 35 + 0,2·50 = 45, `w = 100 e^(0,182322) = 120`, `h = 50 e^(0,470004) = 80`. Köşeler: 90 ∓ 60, 45 ∓ 40: (30, 5, 150, 85). Gidiş-dönüş tam.

#### Adım 3: IoU matrisi ve eşleme

Gerçek kutular *g*₁ = (30, 5, 150, 85), *g*₂ = (200, 100, 260, 160). Çapalar *a*₁ = (20, 10, 120, 60), *a*₂ = (40, 0, 150, 90), *a*₃ = (190, 90, 250, 150), *a*₄ = (300, 300, 400, 400).

- IoU(*g*₁, *a*₁) = 0,445545 (Soru 1).
- IoU(*g*₁, *a*₂): kesişim *x* [40, 150] = 110, *y* [5, 85] = 80, alan 8800. *a*₂ alanı 110·90 = 9900, *g*₁ alanı 9600. Birleşim 9900 + 9600 − 8800 = 10700. IoU = 8800/10700 = 0,822430.
- IoU(*g*₂, *a*₃): kesişim [200, 250]×[100, 150] = 50·50 = 2500. İki alan 3600. Birleşim 4700. IoU = 0,531915. Diğer bütün çiftler 0.
- RPN (0,7/0,3): *a*₁ en iyi 0,4455 → [0,3; 0,7) → yok sayılır (−2). *a*₂: 0,8224 → pozitif, *g*₁. *a*₃: 0,5319 → normalde yok sayılır; ama *g*₂'nin en iyi çapası *a*₃'tür → kural (i) ile pozitif, *g*₂. *a*₄: 0 → negatif. Sonuç (−2, 0, 1, −1). Kural (i) kapalıyken (−2, 0, −2, −1): *g*₂'nin hiç pozitifi kalmaz.
- Kafa (0,5/0,5): *a*₁ negatif (0,4455 < 0,5), *a*₂ pozitif, *a*₃ pozitif (0,5319 ≥ 0,5), *a*₄ negatif: (−1, 0, 1, −1).

#### Adım 4: smooth L1

- *β* = 1: *x* = 0,05 → 0,5·0,0025 = 0,00125; *x* = 0,5 → 0,125; *x* = 2 → 2 − 0,5 = 1,5. Türevler 0,05; 0,5; 1.
- *β* = 1/9 = 0,111111: *x* = 0,05 < *β* → 0,5·0,0025·9 = 0,01125, türev 0,05·9 = 0,45. *x* = 0,5 ≥ *β* → 0,5 − 0,055556 = 0,444444, türev 1. *x* = 2 → 1,944444, türev 1.
- Adım 2'deki çapa için RPN tahmini *t* = (0,1; 0,25; 0,2; 0,3) olsun. Fark *t* − *t*\* = (−0,1; 0,05; 0,017678; −0,170004). Hepsi |*x*| < 1: *β* = 1'de kayıp 0,5 Σ *x*² = 0,5(0,01 + 0,0025 + 0,000313 + 0,028901) = 0,020857.
- *β* = 1/9: ilk üç terim |*x*| < *β*: 4,5*x*²: 0,045; 0,01125; 0,001406. Dördüncü |*x*| = 0,170004 ≥ *β*: 0,170004 − 0,055556 = 0,114448. Toplam 0,172104.

#### Adım 5: çift doğrusal ara değerleme

3×3 harita, satır *y*, sütun *x*: `V = [1 2 0; 3 5 4; 0 6 2]`. Nokta (*x*, *y*) = (0,6; 1,3).

- *x*₀ = 0, *l*ₓ = 0,6; *y*₀ = 1, `l_y = 0,3`. Komşular: `f_00 = V_(1,0) = 3`, `f_01 = V_(1,1) = 5`, `f_10 = V_(2,0) = 0`, `f_11 = V_(2,1) = 6`.
- *x* yönünde: satır 1'de 3 + 0,6(5 − 3) = 4,2; satır 2'de 0 + 0,6(6 − 0) = 3,6.
- *y* yönünde: 4,2 + 0,3(3,6 − 4,2) = 4,02.
- Ağırlıklarla: 0,7·0,4·3 + 0,7·0,6·5 + 0,3·0,4·0 + 0,3·0,6·6 = 0,84 + 2,10 + 0 + 1,08 = 4,02. Ağırlık toplamı 0,28 + 0,42 + 0,12 + 0,18 = 1.

#### Adım 6: RoI Pooling ve RoIAlign, 4×4 harita

Harita *x*ᵢⱼ = 4*i* + *j* (D2L §32.8.2'deki `arange(16)`). Adım *s* = 16. Kutu görüntüde (8, 8, 40, 40). Çıkış 2×2.

- Gerçek konum: *X*/*s* − 0,5 (Bölüm 10): 8/16 − 0,5 = 0, 40/16 − 0,5 = 2. Kutu hücre indisi 0..2'yi kaplar; bölme merkezleri 0,5 ve 1,5.
- RoI Pooling: 8/16 = 0,5 → 1, 40/16 = 2,5 → 3 (yarım sıfırdan uzağa). Genişlik 3 − 1 + 1 = 3 hücre; bölme boyu 1,5. Bölme 0: ⌊0⌋ = 0'dan ⌈1,5⌉ = 2'ye → hücre 1, 2. Bölme 1: ⌊1,5⌋ = 1'den ⌈3⌉ = 3'e → hücre 2, 3. En büyükler: *x*₂₂ = 10, *x*₂₃ = 11, *x*₃₂ = 14, *x*₃₃ = 15. Çıkış `[10 11; 14 15]`. Okunan bölge gerçek bölgeden bir hücre sağda ve aşağıda.
- RoIAlign, `aligned=True`, *g* = 2: *x*₁′ = 0, *x*₂′ = 2, bölme boyu 1. Örnekler 0,25; 0,75 (bölme 0) ve 1,25; 1,75 (bölme 1). *f* doğrusal olduğu için ortalama, bölme merkezindeki değerdir (Bölüm 10, madde 3): *f*(0,5; 0,5) = 4·0,5 + 0,5 = 2,5; *f*(*x* = 1,5; *y* = 0,5) = 3,5; *f*(0,5; 1,5) = 6,5; *f*(1,5; 1,5) = 7,5.
- RoIAlign, `aligned=False`: *x*₁′ = 0,5, *x*₂′ = 2,5; bölme merkezleri 1 ve 2: *f* = 5; 6; 9; 10. Hepsi yarım hücre (8 piksel) kaymıştır: her biri 2,5 fazladır ( = 4·0,5 + 0,5).

#### Adım 7: FPN seviyesi

- √(*wh*) = 112: 4 + log₂(0,5) = 3 → *P*₃.
- √(*wh*) = 300: log₂(300/224) = log₂ 1,3393 = 0,4215; 4,4215 → 4.
- 600×500: √(300000) = 547,72; log₂ 2,4452 = 1,2899; 5,29 → 5.
- 32×32: log₂(1/7) = −2,8074; 1,19 → 1; kırpılır → 2. Çok küçük RoI'ler de *P*₂'den okunur.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0015_faster_rcnn.py`. Ortam: `asama-5\.venv-gpu` (torch 2.15.0+cu132, torchvision 0.29.2+cu132, pycocotools 2.0.11), RTX 5070 Ti. Çalıştırma (depo kökünden):

```
asama-1\.venv\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe -X utf8 asama-5\kod\0015_faster_rcnn.py > asama-5\kod\cikti\0015_cikti.txt
```

Ağırlıklar `asama-5/agirlik` altına iner. Veri: COCO val2017'nin sıralı ilk 500 görüntüsü. Eğitim yoktur; modeller hazır torchvision ağırlıklarıdır. Amaç: her parçayı sıfırdan yazıp torchvision ile karşılaştırmak.

**Bölümler.**

1. Elle örnekler (float64): çapa, kutu kodlama, IoU ve eşleme, smooth L1, çift doğrusal ara değerleme, RoI Pooling ve RoIAlign, FPN seviyesi.
2. Çapa üretici: torchvision ile birebir; çapa sayıları.
3. Kutu kodlama ve kod çözme: gidiş-dönüş hatası, `BoxCoder` ile karşılaştırma.
4. Eşleme ve örnekleme: `Matcher` (0,7/0,3), 1:1 ve 1:3 örnekleme.
5. Smooth L1: `F.smooth_l1_loss` ile değer ve gradyan.
6. RoIAlign ve RoI Pooling: `torchvision.ops` ile; nicemleme deneyi.
7. Çıkarım akışı: FPN, RPN, RoIAlign, kafa, son işleme; `model(x)` ile karşılaştırma; iki aşamalı kayıp.
8. COCO alt kümesi: kendi değerlendirici ve `pycocotools`; dört modelde hız-doğruluk; RPN geri çağırması.

**Kodun ana parçaları** (dosyadan birebir).

Çapa üretimi (Bölüm 2): `taban_capalar` ve `capa_uret`; torchvision `AnchorGenerator` ile `torch.equal` eşit.

```
def taban_capalar(boyutlar, oranlar, dtype=torch.float32):
    """Bir konumdaki çapalar, merkez (0, 0). oran r = h / w (torchvision kuralı).
    h = s*sqrt(r), w = s/sqrt(r): alan s^2 korunur. Köşeler tam sayıya yuvarlanır."""
    s = torch.as_tensor(boyutlar, dtype=dtype)
    r = torch.as_tensor(oranlar, dtype=dtype)
    h_or = torch.sqrt(r)
    w_or = 1 / h_or
    ws = (w_or[:, None] * s[None, :]).reshape(-1)          # sıra: önce oran, sonra boyut
    hs = (h_or[:, None] * s[None, :]).reshape(-1)
    return (torch.stack([-ws, -hs, ws, hs], dim=1) / 2).round()

def capa_uret(boyutlar, oranlar, izgaralar, adimlar, dtype=torch.float32):
    """Her seviye için (H*W*A, 4) çapa; sıra (y, x, çapa). Kaydırma = indis * adım."""
    hepsi = []
    for boy, (H, W), (sh, sw) in zip(boyutlar, izgaralar, adimlar):
        taban = taban_capalar(boy, oranlar, dtype)
        xs = torch.arange(W, dtype=torch.int32) * sw
        ys = torch.arange(H, dtype=torch.int32) * sh
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        kay = torch.stack([xx.reshape(-1), yy.reshape(-1), xx.reshape(-1), yy.reshape(-1)], 1)
        hepsi.append((kay.view(-1, 1, 4) + taban.view(1, -1, 4)).reshape(-1, 4))
    return hepsi
```

Kutu kodlama ve kod çözme (Bölüm 3): `kodla`, `coz`; `KIRPMA` ln(1000/16).

```
def kodla(gercek, capa, w=(1.0, 1.0, 1.0, 1.0)):
    """Faster R-CNN denklem (2): t = ((x-xa)/wa, (y-ya)/ha, ln(w/wa), ln(h/ha)), ağırlıklı."""
    wa = capa[:, 2] - capa[:, 0]; ha = capa[:, 3] - capa[:, 1]
    xa = capa[:, 0] + 0.5 * wa;   ya = capa[:, 1] + 0.5 * ha
    wg = gercek[:, 2] - gercek[:, 0]; hg = gercek[:, 3] - gercek[:, 1]
    xg = gercek[:, 0] + 0.5 * wg;     yg = gercek[:, 1] + 0.5 * hg
    return torch.stack([w[0] * (xg - xa) / wa, w[1] * (yg - ya) / ha,
                        w[2] * torch.log(wg / wa), w[3] * torch.log(hg / ha)], dim=1)

KIRPMA = math.log(1000.0 / 16)                            # exp taşmasını önleyen üst sınır

def coz(t, capa, w=(1.0, 1.0, 1.0, 1.0)):
    """kodla'nın tersi. t: (K, 4*S) (sınıf başına S kutu olabilir); çıkış (K, 4*S)."""
    wa = capa[:, 2] - capa[:, 0]; ha = capa[:, 3] - capa[:, 1]
    xa = capa[:, 0] + 0.5 * wa;   ya = capa[:, 1] + 0.5 * ha
    dx = t[:, 0::4] / w[0]; dy = t[:, 1::4] / w[1]
    dw = (t[:, 2::4] / w[2]).clamp(max=KIRPMA); dh = (t[:, 3::4] / w[3]).clamp(max=KIRPMA)
    x = dx * wa[:, None] + xa[:, None]; y = dy * ha[:, None] + ya[:, None]
    ww = torch.exp(dw) * wa[:, None];   hh = torch.exp(dh) * ha[:, None]
    return torch.stack([x - 0.5 * ww, y - 0.5 * hh, x + 0.5 * ww, y + 0.5 * hh], dim=2).flatten(1)
```

Eşleme ve örnekleme (Bölüm 4): `esle`, `ornekle`.

```
def esle(iou, yuksek, dusuk, dusuk_kalite):
    """iou: (G, A). Çıkış (A,): eşleşen gerçek kutu indisi; -1 negatif, -2 yok sayılan.
    dusuk_kalite: her gerçek kutunun en yüksek IoU'lu çapa(lar)ı eşiğe bakmadan pozitif."""
    en_iyi, idx = iou.max(dim=0)
    sonuc = idx.clone()
    sonuc[en_iyi < dusuk] = -1
    sonuc[(en_iyi >= dusuk) & (en_iyi < yuksek)] = -2
    if dusuk_kalite:
        gt_en_iyi = iou.max(dim=1).values                   # her gerçek kutunun en iyi IoU'su
        _, capa_idx = torch.where(iou == gt_en_iyi[:, None])  # eşitlikleri de al
        sonuc[capa_idx] = idx[capa_idx]
    return sonuc

def ornekle(etiket, toplam, poz_oran):
    """etiket: >=1 pozitif, 0 negatif, <0 yok. torchvision ile aynı rastgele çağrı sırası."""
    poz = torch.where(etiket >= 1)[0]
    neg = torch.where(etiket == 0)[0]
    n_poz = min(poz.numel(), int(toplam * poz_oran))
    n_neg = min(neg.numel(), toplam - n_poz)
    p = poz[torch.randperm(poz.numel(), device=poz.device)[:n_poz]]
    n = neg[torch.randperm(neg.numel(), device=neg.device)[:n_neg]]
    return p, n
```

RoIAlign sıfırdan (Bölüm 6): bölme başına örnek noktaları, çift doğrusal ara değerleme, `aligned` bayrağı.

```
def roi_align_sifirdan(x, rois, cikis, olcek, ornek, hizali, parca=128):
    """x: (N, C, H, W); rois: (K, 5) = (görüntü no, x1, y1, x2, y2) görüntü koordinatında.
    ornek > 0: bölme başına ornek x ornek nokta; ornek <= 0: ceil(roi_boy / cikis) (uyarlamalı).
    hizali=True: koordinattan 0,5 çıkarılır (piksel merkezi kuralı)."""
    N, C, H, W = x.shape
    ph, pw = cikis
    ofs = 0.5 if hizali else 0.0
    b = rois[:, 0].long()
    x1 = rois[:, 1] * olcek - ofs; y1 = rois[:, 2] * olcek - ofs
    x2 = rois[:, 3] * olcek - ofs; y2 = rois[:, 4] * olcek - ofs
    rw = x2 - x1; rh = y2 - y1
    if not hizali:                                          # eski davranış: en az 1 hücre
        rw = rw.clamp(min=1.0); rh = rh.clamp(min=1.0)
    bw = rw / pw; bh = rh / ph
    if ornek > 0:
        gh = torch.full_like(b, ornek); gw = torch.full_like(b, ornek)
    else:
        gh = torch.ceil(rh / ph).long(); gw = torch.ceil(rw / pw).long()
    duz = x.permute(0, 2, 3, 1).reshape(N * H * W, C)       # satır = (görüntü, y, x)
    cik = x.new_zeros(rois.shape[0], C, ph, pw)
    ciftler = torch.unique(torch.stack([gh, gw], 1), dim=0)
    for g_h, g_w in ciftler.tolist():
        if g_h == 0 or g_w == 0:
            continue                                       # örnek nokta yok: çıkış 0
        tum = torch.where((gh == g_h) & (gw == g_w))[0]
        for bas in range(0, tum.numel(), parca):
            i = tum[bas:bas + parca]
            iy = torch.arange(g_h, device=x.device, dtype=x.dtype)
            ix = torch.arange(g_w, device=x.device, dtype=x.dtype)
            py = torch.arange(ph, device=x.device, dtype=x.dtype)
            px = torch.arange(pw, device=x.device, dtype=x.dtype)
            # y: (k, ph, gh); x: (k, pw, gw) — torchvision ile aynı ifade sırası
            Y = (y1[i, None, None] + py[None, :, None] * bh[i, None, None]
                 + (iy[None, None, :] + 0.5) * bh[i, None, None] / g_h)
            X = (x1[i, None, None] + px[None, :, None] * bw[i, None, None]
                 + (ix[None, None, :] + 0.5) * bw[i, None, None] / g_w)
            Y = Y[:, :, :, None, None].expand(-1, ph, g_h, pw, g_w)
            X = X[:, None, None, :, :].expand(-1, ph, g_h, pw, g_w)
            gecerli = ~((Y < -1.0) | (Y > H) | (X < -1.0) | (X > W))
            Yc = Y.clamp(min=0); Xc = X.clamp(min=0)
            y0 = Yc.floor().long(); x0 = Xc.floor().long()
            uy = y0 >= H - 1; ux = x0 >= W - 1
            y0 = torch.where(uy, H - 1, y0); x0 = torch.where(ux, W - 1, x0)
            Yc = torch.where(uy, y0.to(x.dtype), Yc); Xc = torch.where(ux, x0.to(x.dtype), Xc)
            y1i = torch.where(uy, y0, y0 + 1); x1i = torch.where(ux, x0, x0 + 1)
            ly = Yc - y0; lx = Xc - x0; hy = 1 - ly; hx = 1 - lx
            taban = (b[i] * H * W)[:, None, None, None, None]
            def al(yy, xx):
                return duz[(taban + yy * W + xx).reshape(-1)].view(*yy.shape, C)
            deger = ((hy * hx * gecerli)[..., None] * al(y0, x0) + (hy * lx * gecerli)[..., None] * al(y0, x1i)
                     + (ly * hx * gecerli)[..., None] * al(y1i, x0) + (ly * lx * gecerli)[..., None] * al(y1i, x1i))
            # deger: (k, ph, gh, pw, gw, C) -> bölme içi ortalama
            cik[i] = (deger.sum(dim=(2, 4)) / max(g_h * g_w, 1)).permute(0, 3, 1, 2)
    return cik
```

RoI Pooling sıfırdan (Bölüm 6): köşe ve bölme sınırları tam sayıya nicemlenir.

```
def c_yuvarla(v):
    """C round(): yarımı sıfırdan uzağa yuvarlar (torch.round yarımı çifte yuvarlar)."""
    return math.floor(v + 0.5) if v >= 0 else -math.floor(-v + 0.5)

def roi_pool_sifirdan(x, rois, cikis, olcek):
    """Fast R-CNN RoI Pooling (torchvision kuralı): köşe ve bölme sınırları tam sayıya nicemlenir."""
    N, C, H, W = x.shape
    ph, pw = cikis
    cik = x.new_zeros(rois.shape[0], C, ph, pw)
    for k, (b, xa, ya, xb, yb) in enumerate(rois.tolist()):
        xs, ys = c_yuvarla(xa * olcek), c_yuvarla(ya * olcek)
        xe, ye = c_yuvarla(xb * olcek), c_yuvarla(yb * olcek)
        rw = max(xe - xs + 1, 1); rh = max(ye - ys + 1, 1)
        bh = rh / ph; bw = rw / pw
        for i in range(ph):
            h0 = min(max(math.floor(i * bh) + ys, 0), H); h1 = min(max(math.ceil((i + 1) * bh) + ys, 0), H)
            for j in range(pw):
                w0 = min(max(math.floor(j * bw) + xs, 0), W); w1 = min(max(math.ceil((j + 1) * bw) + xs, 0), W)
                if h1 > h0 and w1 > w0:
                    cik[k, :, i, j] = x[int(b), :, h0:h1, w0:w1].amax(dim=(1, 2))
    return cik
```

FPN seviye ataması ve çok ölçekli RoIAlign (Bölüm 1g, 7).

```
def seviye_ata(kutular, k0=4, kanonik=224, kmin=2, kmax=5):
    """FPN denklem (1): k = floor(k0 + log2(sqrt(wh)/224)), [kmin, kmax]'a kırpılır."""
    s = torch.sqrt((kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1]))
    k = torch.floor(k0 + torch.log2(s / kanonik) + torch.tensor(1e-6, dtype=s.dtype))
    return k.clamp(kmin, kmax)

def coklu_roi_align(P4, oneriler, boyut):
    """MultiScaleRoIAlign: her öneriyi FPN denklem (1) ile P2..P5'ten birine ata, 7x7 RoIAlign."""
    sev = seviye_ata(oneriler)
    cik = P4[0].new_zeros(len(oneriler), P4[0].shape[1], 7, 7)
    for k in range(2, 6):
        i = torch.where(sev == k)[0]
        if len(i):
            r = torch.cat([torch.zeros(len(i), 1, device=oneriler.device), oneriler[i]], 1)
            cik[i] = roi_align_sifirdan(P4[k - 2], r, (7, 7), 1 / 2 ** k, 2, False)
    return cik, sev
```

FPN, RPN ve çıkarım akışı (Bölüm 7).

```
def fpn_sifirdan(govde_cik, fpn):
    """Yukarıdan aşağı yol + yanal 1x1 + 3x3 düzeltme + P6 (adım 2 alt örnekleme)."""
    C = list(govde_cik.values())                             # C2..C5
    son = fpn.inner_blocks[-1](C[-1])                        # yanal 1x1 (C5)
    P = [fpn.layer_blocks[-1](son)]
    for i in range(len(C) - 2, -1, -1):
        yanal = fpn.inner_blocks[i](C[i])
        yukaridan = F.interpolate(son, size=yanal.shape[-2:], mode="nearest")
        son = yanal + yukaridan
        P.insert(0, fpn.layer_blocks[i](son))
    P.append(F.max_pool2d(P[-1], kernel_size=1, stride=2))  # P6
    return P

def rpn_sifirdan(model, il, P, on_n, son_n, nms_esik=0.7):
    """Çapa -> nesnelik ve t -> kod çözme -> seviye başına en iyi on_n -> kırp, küçükleri at,
    seviye içinde NMS -> en iyi son_n. Ara sayıları da döndürür."""
    nes, t_liste = model.rpn.head(P)
    A = 3
    nes_d, t_d, seviye = [], [], []
    for l, (o, t) in enumerate(zip(nes, t_liste)):
        N, _, H, W = o.shape
        nes_d.append(o.view(N, A, 1, H, W).permute(0, 3, 4, 1, 2).reshape(-1))   # sıra (y, x, a)
        t_d.append(t.view(N, A, 4, H, W).permute(0, 3, 4, 1, 2).reshape(-1, 4))
        seviye.append(torch.full((H * W * A,), l, device=o.device))
    izg = [p.shape[-2:] for p in P]
    adim = [(il.tensors.shape[-2] // h, il.tensors.shape[-1] // w) for h, w in izg]
    cap = [c.to(P[0].device) for c in capa_uret(((32,), (64,), (128,), (256,), (512,)), (0.5, 1., 2.),
                                                 [tuple(s) for s in izg], adim)]
    sayi = [len(c) for c in cap]
    cap = torch.cat(cap); nes_t = torch.cat(nes_d); t_t = torch.cat(t_d); sev = torch.cat(seviye)
    kutu = coz(t_t.detach(), cap)                           # RPN ağırlıkları (1, 1, 1, 1)
    sec = []
    bas = 0
    for n in sayi:                                          # seviye başına en iyi on_n logit
        k = min(on_n, n)
        sec.append(nes_t[bas:bas + n].topk(k).indices + bas)
        bas += n
    sec = torch.cat(sec)
    n_topk = len(sec)
    k_kutu, k_skor, k_sev = kutu[sec], torch.sigmoid(nes_t[sec]), sev[sec]
    h, w = il.image_sizes[0]
    k_kutu = torch.stack([k_kutu[:, 0].clamp(0, w), k_kutu[:, 1].clamp(0, h),
                          k_kutu[:, 2].clamp(0, w), k_kutu[:, 3].clamp(0, h)], 1)
    kalsin = torch.where(((k_kutu[:, 2] - k_kutu[:, 0]) >= 1e-3) & ((k_kutu[:, 3] - k_kutu[:, 1]) >= 1e-3))[0]
    k_kutu, k_skor, k_sev, sec = k_kutu[kalsin], k_skor[kalsin], k_sev[kalsin], sec[kalsin]
    n_kucuk = len(kalsin)
    kalsin = box_ops.batched_nms(k_kutu, k_skor, k_sev, nms_esik)[:son_n]
    ara = {"capa_seviye": sayi, "topk": n_topk,
           "kucuk_sonrasi": n_kucuk, "son": len(kalsin), "nes_logit": nes_t, "t": t_t, "capa": cap}
    return k_kutu[kalsin], k_skor[kalsin], cap[sec[kalsin]], ara

def akis_sifirdan(model, x_img, on_n=1000, son_n=1000):
    il, _ = model.transform([x_img])
    govde = model.backbone.body(il.tensors)
    P = fpn_sifirdan(govde, model.backbone.fpn)
    oneri, oneri_skor, oneri_capa, ara = rpn_sifirdan(model, il, P, on_n, son_n)
    oz_kutu, sev = coklu_roi_align(P[:4], oneri, il.image_sizes[0])
    kutu, skor, etiket, ara2, _, _ = kafa_son_isle(model, oz_kutu, oneri, il.image_sizes[0])
    kutu = boyut_geri(kutu, il.image_sizes[0], tuple(x_img.shape[-2:]))
    return kutu, skor, etiket, oneri, oneri_capa, il, P, ara, ara2, sev
```

Gerçek çıktı (bu makinede çalıştırıldı; `asama-5/kod/cikti/0015_cikti.txt` dosyasından birebir):

```
torch 2.15.0+cu132, torchvision 0.29.2+cu132, pycocotools 2.0.11, cihaz cuda
GPU: NVIDIA GeForce RTX 5070 Ti

=== 1. Elle örnekler (float64) ===
1a. taban çapalar, s=128, r=h/w=(0.5, 1, 2):
 [[-91. -45.  91.  45.]
 [-64. -64.  64.  64.]
 [-45. -91.  45.  91.]]
    yuvarlamasız r=0.5: w = 128/sqrt(0.5) = 181.01933598375615  h = 90.50966799187809
    alanlar (yuvarlanmış): [16380. 16384. 16380.]
    konum (i=2, j=3), adım 16 -> kaydırma (48, 32):
 [[-43. -13. 139.  77.]
 [-16. -32. 112.  96.]
 [  3. -59.  93. 123.]]
1b. t (ağırlık 1)       = [0.2      0.2      0.182322 0.470004]
    t (ağırlık 10,10,5,5) = [2.       2.       0.911608 2.350018]
    kod çözme (ağırlık 1) = [ 30.   5. 150.  85.]  (10,10,5,5) = [ 30.   5. 150.  85.]
1c. IoU (satır: g1, g2; sütun: a1..a4):
 [[0.445545 0.82243  0.       0.      ]
 [0.       0.       0.531915 0.      ]]
    RPN eşleme (0.7/0.3, düşük kalite açık): [-2, 0, 1, -1]  kapalı: [-2, 0, -2, -1]
    kafa eşleme (0.5/0.5): [-1, 0, 1, -1]   (-1 negatif, -2 yok sayılan)
1d. smooth L1, beta=1.000000: değer [0.00125 0.125   1.5    ]  gradyan [0.05 0.5  1.  ]
1d. smooth L1, beta=0.111111: değer [0.01125  0.444444 1.944444]  gradyan [0.45 1.   1.  ]
    tahmin - hedef = [-0.1       0.05      0.017678 -0.170004]  L_reg(beta=1) = 0.02085688065545546  L2 yarısı = 0.02085688065545546
    terimler (beta=1/9) = [0.045    0.01125  0.001406 0.114448]  L_reg(beta=1/9) = 0.17210444678403228
1e. çift doğrusal f(x=0.6, y=1.3) = 4.02  roi_align ile = 4.0200000000000005
1f. harita x_ij = 4i + j:
 [[ 0.  1.  2.  3.]
 [ 4.  5.  6.  7.]
 [ 8.  9. 10. 11.]
 [12. 13. 14. 15.]]
    RoI Pooling 2x2 (sıfırdan): [10. 11. 14. 15.]  torchvision: [10. 11. 14. 15.]
    RoIAlign aligned=True (sıfırdan): [2.5 3.5 6.5 7.5]  torchvision: [2.5 3.5 6.5 7.5]
    RoIAlign aligned=False (sıfırdan): [ 5.  6.  9. 10.]  torchvision: [ 5.  6.  9. 10.]
1g. FPN seviyesi: kenar sqrt(wh) = [  32.    112.    224.    300.    448.    547.72 1000.  ] 
    k0 + log2(s/224) = [1.192645 3.       4.       4.421464 5.       5.289947 6.158429] 
    k = [2. 3. 4. 4. 5. 5. 5.]  torchvision LevelMapper = [2 3 4 4 5 5 5]

=== 2. Çapa üretici ===
adımlar (y, x): [(4, 4), (8, 8), (16, 16), (32, 32), (61, 64)]  seviye başına çapa: [182400, 45600, 11400, 2850, 741]  toplam: 242991
torchvision ile birebir eşit: True -> GEÇTİ
P2 ilk 3 çapa (konum 0,0):
 [[-23. -11.  23.  11.]
 [-16. -16.  16.  16.]
 [-11. -23.  11.  23.]] 
P2 konum (0,1) ilk çapa: [-19. -11.  27.  11.]
tek ölçek 600x1000 (38x63 ızgara, k=9): 21546 çapa, sınırı aşmayan 8044

=== 3. Kutu kodlama ve kod çözme ===
ağırlık (1.0, 1.0, 1.0, 1.0): gidiş-dönüş en büyük hata 3.411e-13; BoxCoder kodlama farkı 0.000e+00, kod çözme farkı 0.000e+00; |t| ort. [2.320966 2.315762 0.805966 0.80422 ]
ağırlık (10.0, 10.0, 5.0, 5.0): gidiş-dönüş en büyük hata 4.547e-13; BoxCoder kodlama farkı 0.000e+00, kod çözme farkı 0.000e+00; |t| ort. [23.209662 23.157619  4.029831  4.021098]
float32 gidiş-dönüş en büyük hata 1.831e-04 px (eşik 1e-3) -> GEÇTİ
t_w = t_h = 10 kırpılır: kutu = [-492. -492.  508.  508.]  (en büyük 16 * 1000/16 = 1000)

=== Model ve örnek görüntü ===
görüntü 139: boyut (426, 640), gerçek kutu 20

=== 4. Eşleme ve örnekleme ===
yeniden boyut (800, 1201), dolgulu tensör (800, 1216), çapa 242991
RPN eşleme torchvision Matcher ile aynı: True -> GEÇTİ
pozitif 83 (yalnız IoU>=0.7: 30), negatif 240250, yok sayılan 2658
her gerçek kutunun en iyi çapa IoU'su: [0.596 0.686 0.726 0.804 0.731 0.528 0.78  0.603 0.531 0.792 0.405 0.558
 0.508 0.763 0.708 0.85  0.42  0.778 0.567 0.597] 
0.7'ye ulaşmayan gerçek kutu: 11 / 20
RPN örnekleme (256, %50): pozitif 83, negatif 173; torchvision ile aynı: True
kafa: öneri 1000 + gerçek 20; IoU>=0.5 pozitif 164; örnek (512, %25): pozitif 128, negatif 384, oran 1:3.00

=== 5. Smooth L1 ===
beta=1.0000: değer farkı 0.0e+00, gradyan farkı 0.0e+00, |gradyan| en büyük 1.000
beta=0.1111: değer farkı 0.0e+00, gradyan farkı 1.1e-16, |gradyan| en büyük 1.000

=== 6. RoIAlign ve RoI Pooling sıfırdan ===
CPU float64 aligned=False sampling=2: en büyük fark 4.44e-16
CPU float64 aligned=False sampling=uyarlamalı: en büyük fark 4.44e-16
CPU float64 aligned=True  sampling=2: en büyük fark 4.44e-16
CPU float64 aligned=True  sampling=uyarlamalı: en büyük fark 2.22e-16
RoI Pooling CPU float64: en büyük fark 0.00e+00
cuda float32 (256 kanal, 200 RoI): en büyük fark 1.54e-05 (eşik 1e-4) -> GEÇTİ
RoI Pooling başlangıç nicemleme hatası: en küçük -7.75 px, en büyük 8.00 px (yarım adım = 8 px); 0..32 px kaymada RoIPool çıkışının farklı değer sayısı 3, RoIAlign'ınki 129

=== 7. Faster R-CNN çıkarım akışı sıfırdan ===
FPN seviyeleri (ad, şekil, adım):
     0: (1, 256, 200, 304), adım  4, sıfırdan FPN farkı 0.0e+00
     1: (1, 256, 100, 152), adım  8, sıfırdan FPN farkı 0.0e+00
     2: (1, 256, 50, 76), adım 16, sıfırdan FPN farkı 0.0e+00
     3: (1, 256, 25, 38), adım 32, sıfırdan FPN farkı 0.0e+00
  pool: (1, 256, 13, 19), adım 64, sıfırdan FPN farkı 0.0e+00
RPN: çapa/seviye [182400, 45600, 11400, 2850, 741] (toplam 242991); seviye başına en iyi 1000 -> 4741; küçük kutu sonrası 4741; NMS 0.7 ve ilk 1000 -> 1000
öneriler torchvision RPN ile: sayı 1000 / 1000, en büyük koordinat farkı 0.00e+00
önerilerin FPN seviyesi (P2..P5): [626, 275, 78, 21]
MultiScaleRoIAlign farkı 4.14e-05; kafa: aday kutu 90000 (1000 öneri x 90 sınıf), skor>0.05 617, NMS 0.5 + ilk 100 -> 88
son tespit: model(x) 88, sıfırdan 88; etiketler aynı True; kutu farkı 6.10e-05 px, skor farkı 8.64e-07 -> GEÇTİ
         chair skor 0.997 kutu [291.4 216.7 352.8 317.6]
         chair skor 0.992 kutu [371.2 216.5 425.7 316.7]
            tv skor 0.992 kutu [  6.4 168.4 154.7 264.8]
  potted plant skor 0.985 kutu [230.9 174.8 266.8 213.8]
        person skor 0.984 kutu [425.3 159.8 464.8 299.5]
kayıp (görüntü 139; RPN örnek 83 poz + 173 neg; kafa 128 poz + 384 neg):
    loss_objectness: torchvision 0.112563  sıfırdan 0.112563  fark 0.0e+00
   loss_rpn_box_reg: torchvision 0.110404  sıfırdan 0.110404  fark 7.5e-09
    loss_classifier: torchvision 0.352664  sıfırdan 0.352664  fark 6.0e-08
       loss_box_reg: torchvision 0.432955  sıfırdan 0.432955  fark 0.0e+00
  toplam 1.008586; en büyük fark 6.0e-08 (eşik 1e-4) -> GEÇTİ

=== 8. COCO val2017 alt kümesi: değerlendirici ve hız-doğruluk ===
500 görüntü (ilk id 139, son id 56545), kalabalık olmayan kutu 3504

Faster R-CNN R50-FPN: 17231 tespit, gecikme medyan 60.6 ms (batch 1), değerlendirme süresi sıfırdan 1.9 s / pycocotools 2.8 s
  sıfırdan   : AP=0.4142 AP50=0.6319 AP75=0.4568 APs=0.2887 APm=0.4325 APl=0.5038 AR1=0.3369 AR10=0.5220 AR100=0.5366 ARs=0.3826 ARm=0.5474 ARl=0.6587
  pycocotools: AP=0.4142 AP50=0.6319 AP75=0.4568 APs=0.2887 APm=0.4325 APl=0.5038 AR1=0.3369 AR10=0.5220 AR100=0.5366 ARs=0.3826 ARm=0.5474 ARl=0.6587
  en büyük fark 0.0e+00

Faster R-CNN R50-FPN v2: 15935 tespit, gecikme medyan 75.7 ms (batch 1), değerlendirme süresi sıfırdan 1.9 s / pycocotools 2.7 s
  sıfırdan   : AP=0.5127 AP50=0.7072 AP75=0.5715 APs=0.3305 APm=0.5576 APl=0.6326 AR1=0.4005 AR10=0.6168 AR100=0.6345 ARs=0.4416 ARm=0.6626 ARl=0.7440
  pycocotools: AP=0.5127 AP50=0.7072 AP75=0.5715 APs=0.3305 APm=0.5576 APl=0.6326 AR1=0.4005 AR10=0.6168 AR100=0.6345 ARs=0.4416 ARm=0.6626 ARl=0.7440
  en büyük fark 0.0e+00

RetinaNet R50-FPN (tek aşama): 64654 tespit, gecikme medyan 123.4 ms (batch 1), değerlendirme süresi sıfırdan 5.0 s / pycocotools 4.9 s
  sıfırdan   : AP=0.4044 AP50=0.6012 AP75=0.4325 APs=0.2428 APm=0.4333 APl=0.5464 AR1=0.3451 AR10=0.5384 AR100=0.5676 ARs=0.3833 ARm=0.5959 ARl=0.7142
  pycocotools: AP=0.4044 AP50=0.6012 AP75=0.4325 APs=0.2428 APm=0.4333 APl=0.5464 AR1=0.3451 AR10=0.5384 AR100=0.5676 ARs=0.3833 ARm=0.5959 ARl=0.7142
  en büyük fark 0.0e+00

Faster R-CNN MobileNetV3-FPN: 14966 tespit, gecikme medyan 20.3 ms (batch 1), değerlendirme süresi sıfırdan 1.4 s / pycocotools 1.8 s
  sıfırdan   : AP=0.3559 AP50=0.5581 AP75=0.3686 APs=0.1569 APm=0.4020 APl=0.5016 AR1=0.3014 AR10=0.4519 AR100=0.4645 ARs=0.2319 ARm=0.5022 ARl=0.6359
  pycocotools: AP=0.3559 AP50=0.5581 AP75=0.3686 APs=0.1569 APm=0.4020 APl=0.5016 AR1=0.3014 AR10=0.4519 AR100=0.4645 ARs=0.2319 ARm=0.5022 ARl=0.6359
  en büyük fark 0.0e+00

sıfırdan değerlendirici ile pycocotools, 4 model x 12 sayı: en büyük fark 0.0e+00 (eşik 1e-12) -> GEÇTİ

sıfırdan çıkarım akışı (500 görüntü): AP 0.4142, AP50 0.6319; model(x) ile AP farkı 2.3e-07
RPN geri çağırması (3504 gerçek kutu, yeniden boyutlu koordinatta):
                             ilk 100 öneri: IoU>=0.5 0.811, IoU>=0.7 0.668
                            ilk 1000 öneri: IoU>=0.5 0.928, IoU>=0.7 0.811
  aynı 1000 önerinin çapası (regresyonsuz): IoU>=0.5 0.810, IoU>=0.7 0.267
tepe GPU belleği 3.37 GiB

hız-doğruluk tablosu (500 görüntü, batch 1, RTX 5070 Ti):
                         model      AP  AP (meta, 5000 görüntü)      ms  parametre (M)   GFLOPS
          Faster R-CNN R50-FPN  0.4142                    0.370    60.6           41.8    134.4
       Faster R-CNN R50-FPN v2  0.5127                    0.467    75.7           43.7    280.4
 RetinaNet R50-FPN (tek aşama)  0.4044                    0.364   123.4           34.0    151.5
  Faster R-CNN MobileNetV3-FPN  0.3559                    0.328    20.3           19.4      4.5

toplam süre 231 s
```

**Çıktıdan okunanlar.**

- Bölüm 1: elle sayılar kodla aynı. İlk taban çapa (−91, −45, 91, 45); alanlar 16380, 16384, 16380 (köşeler yuvarlandığı için). Çift doğrusal *f*(0,6; 1,3) = 4,02; `roi_align` aynı değeri verir. RoI Pooling [10, 11, 14, 15]; RoIAlign `aligned=True` [2,5; 3,5; 6,5; 7,5], `aligned=False` [5, 6, 9, 10]. FPN seviyeleri [2, 3, 4, 4, 5, 5, 5].
- Bölüm 2: seviye başına çapa 182400, 45600, 11400, 2850, 741; toplam 242991; torchvision ile `torch.equal` doğru. Tek ölçekli 600x1000 düzende 21546 çapa, görüntü içinde kalan 8044.
- Bölüm 3: gidiş-dönüş hatası float64'te en çok 4,5·10⁻¹³; float32'de 1,8·10⁻⁴ piksel. `BoxCoder` ile fark 0,0. `t_w = t_h = 10` kırpılınca kutu 1000 piksel genişliğinde kalır.
- Bölüm 4 (görüntü 139, 426x640, 20 gerçek kutu): pozitif çapa 83 (yalnız IoU ≥ 0,7 ile 30), negatif 240250, yok sayılan 2658. 20 gerçek kutunun 11'inin en iyi çapa IoU'su 0,7'nin altında (en küçüğü 0,405). RPN örnekleme 83 pozitif + 173 negatif. Kafa: 1000 öneri + 20 gerçek kutudan IoU ≥ 0,5 olan 164 pozitif aday; örnek 128 pozitif + 384 negatif (1:3).
- Bölüm 5-6: smooth L1 değer ve gradyan farkı ≤ 1,1·10⁻¹⁶. RoIAlign ve RoI Pooling CPU float64'te ≤ 4,4·10⁻¹⁶ fark; cuda float32'de 1,5·10⁻⁵. Nicemleme deneyi: 0..32 piksel kaymada RoI Pooling çıkışı 3 farklı değer alır, RoIAlign 129.
- Bölüm 7: FPN farkı 0,0. Akış: 242991 çapa, seviye başına en iyi 1000 ile 4741 aday, küçük kutu sonrası 4741, NMS 0,7 sonrası 1000 öneri; torchvision RPN ile koordinat farkı 0,0. Öneriler P2..P5'e [626, 275, 78, 21] dağılır. Kafa: 90000 aday kutu, skor > 0,05 olan 617, NMS 0,5 sonrası 88 tespit; `model(x)` ile aynı sayı ve etiket, kutu farkı 6,1·10⁻⁵ piksel. İki aşamalı kayıp (toplam 1,008586) torchvision ile en çok 6,0·10⁻⁸ farklı.
- Bölüm 8: kendi değerlendirici ile `pycocotools` 4 model x 12 sayıda aynı (fark 0,0). 500 görüntüde AP: R50-FPN 0,4142; R50-FPN v2 0,5127; RetinaNet 0,4044; MobileNetV3-FPN 0,3559. Gecikme (medyan, batch 1): 60,6; 75,7; 123,4; 20,3 ms. Meta'nın 5000 görüntülük AP'leri (0,370; 0,467; 0,364; 0,328) bundan düşüktür; alt küme ve ilk 500 görüntü farklıdır, sayılar karşılaştırılamaz.
- RPN geri çağırması (3504 gerçek kutu): ilk 100 öneride IoU ≥ 0,5 için 0,811, ilk 1000'de 0,928. Aynı 1000 önerinin regresyonsuz çapasında IoU ≥ 0,7 için 0,267; regresyonla 0,811. Regresyon kutuyu belirgin düzeltir. Tepe GPU belleği 3,37 GiB; toplam süre 231 s.
- Not: gecikme sayıları her çalıştırmada oynar; diğer sayılar tohumla sabittir.

### Sık yapılan hatalar

**Hata 1: En-boy oranı kuralını karıştırmak.** Belirti: dikey nesneler (insan, şişe) için çapalar yatay çıkar; pozitif çapa sayısı beklenenden az. Neden: torchvision *r* = *h*/*w*, D2L *r* = *w*/*h* kullanır; tek oranlı bir listede iki kütüphane dik kutular üretir (Bölüm 3). Düzeltme: çapa üretecini bir görüntü üstünde çiz; *r* = 2'nin uzun kenarı dikey mi bak. Kendi çapanı yazıyorsan kodun 2. bölümündeki gibi kütüphaneyle `torch.equal` ile karşılaştır.

**Hata 2: Kod çözmede kırpmayı ve kodlamada sıfır boylu kutuyu unutmak.** Belirti: eğitimin başında `inf` ya da `nan` kayıp; bazı kutular görüntüden binlerce piksel büyük. Neden: rastgele ilklendirilmiş regresör büyük `t_w` verir; `e^(t_w)` taşar. Genişliği 0 olan bir etiket kutusu ln 0 = −∞ hedef üretir. Düzeltme: `t_w, t_h`'yi kod çözmeden önce ln(1000/16)'da kes (torchvision `bbox_xform_clip`); veri yüklerken *w* ≤ 1 ya da *h* ≤ 1 olan kutuları at (koddaki `hedef_al`).

**Hata 3: Kural (i)'yi kapatmak.** Belirti: küçük ve ince nesnelerin geri çağırması düşük; eğitim kaybı iyi görünür. Neden: bu nesnelerin hiçbir çapası IoU 0,7'ye ulaşmaz; yalnız eşik kuralıyla pozitifleri yoktur. Kodda 139 numaralı görüntüde 20 kutunun 11'i bu durumdadır; pozitif çapa 83'ten 30'a düşer. Düzeltme: `allow_low_quality_matches=True`; kendi eşleyicinde her gerçek kutunun en iyi çapasını (eşitlikleri de) pozitif yap.

**Hata 4: Bütün çapaları kayba katmak.** Belirti: RPN her şeye düşük nesnelik verir; geri çağırma düşer. Neden: 1:2900 dengesizlikte ortalama kayıp neredeyse yalnız negatiflerden gelir; ağ "hepsi arka plan" diyerek kaybı küçültür. Düzeltme: görüntü başına 256 çapa, en çok yarısı pozitif (Faster R-CNN §3.1.3); kafada 512 RoI, %25 pozitif. Dengesizliği kayıpla çözmek ayrı bir yoldur (odak kaybı, Ders 0017).

**Hata 5: aligned bayrağını rastgele seçmek.** Belirti: önceden eğitilmiş bir model kendi RoIAlign'ınla 1-2 AP kaybeder; ya da yeni modelin kutuları sistematik olarak yarım hücre kaymış. Neden: `aligned=False` ile `aligned=True` örnekleri *s*/2 piksel farklı yerden okur (elle örnek Adım 6: her değer 2,5 fazla). Model hangisiyle eğitildiyse onunla çalışmalıdır. Düzeltme: torchvision Faster R-CNN için `aligned=False`, `sampling_ratio=2`; yeni bir model eğitirken `aligned=True` (Detectron2'nin varsayılanı) seç ve her yerde aynı tut.

**Hata 6: Öneri koordinatlarına gradyan akıtmak.** Belirti: eğitim kararsız; RPN'in kutu kaybı ikinci aşamanın kaybıyla çekişir. Neden: ikinci aşamanın kaybı önerinin koordinatına göre türev alırsa RPN'in kutusunu "sınıflandırması kolay" yöne iter; RoI Pooling'de bu türev zaten tanımsızdır. Düzeltme: önerileri `detach()` et (yaklaşık ortak eğitim, Faster R-CNN §3.2 (ii)); RPN'in kutusunu yalnız kendi kaybı eğitsin.

**Hata 7: Kutuyu özgün boya geri ölçeklemeden değerlendirmek.** Belirti: mAP neredeyse 0; görselde kutular nesneden büyük ve kaymış. Neden: model 800 kısa kenarlı görüntüde çalışır; COCO etiketi özgün boydadır. Düzeltme: son işlemde kutuyu `(W_(özgün)/W_(yeni), H_(özgün)/H_(yeni))` ile çarp (torchvision `transform.postprocess`); COCO sonuç dosyasında kutuyu xywh'ye çevir (Ders 0014).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir RPN çapası *w*ₐ = 64, *h*ₐ = 32; ağ *t* = (0,5; 0; ln 2; 0) veriyor (ağırlık 1). Çözülen kutunun merkezi ve boyu çapaya göre nasıl değişir?

a) Merkez 0,5 piksel sağa, genişlik 2 piksel artar

b) Merkez 32 piksel sağa, genişlik 64 + ln 2 olur

c) Merkez 32 piksel sağa, genişlik 128 olur, yükseklik aynı kalır

d) Merkez 16 piksel sağa, genişlik ve yükseklik iki katına çıkar

**Soru 2.** Bir gerçek kutunun en iyi çapasıyla IoU'su 0,45'tir; başka hiçbir çapa 0,45'i geçmez. Faster R-CNN RPN etiketlemesinde bu çapa ne olur?

a) Yok sayılır, çünkü IoU 0,3 ile 0,7 arasındadır

b) Pozitif olur, çünkü bu gerçek kutunun en yüksek IoU'lu çapasıdır

c) Negatif olur, çünkü 0,5'in altındadır

d) Gerçek kutu eğitimden atılır

**Soru 3.** Adım 16'lı bir haritada RoI Pooling'in köşe yuvarlaması, görüntü pikseli cinsinden en çok ne kadar hata yapar? RoIAlign bu hatayı nasıl giderir?

a) 16 piksel; RoIAlign adımı küçültür

b) 1 piksel; RoIAlign en büyük yerine ortalama alır

c) 4 piksel; RoIAlign daha çok bölme kullanır

d) 8 piksel; RoIAlign koordinatı yuvarlamaz, ara noktaları çift doğrusal ara değerlemeyle okur

**Soru 4.** FPN'de 448×448'lik bir RoI hangi seviyeye atanır? (*k*₀ = 4, seviyeler *P*₂..*P*₅)

a) *P*₅

b) *P*₄

c) *P*₆

d) *P*₃

**Soru 5.** Faster R-CNN'in ikinci aşamasında görüntü başına 512 RoI örnekleniyor, pozitif oranı 0,25. Görüntüde IoU ≥ 0,5 olan yalnız 40 öneri var. Kaç pozitif ve kaç negatif örneklenir?

a) 128 pozitif, 384 negatif; eksik pozitifler tekrar edilir

b) 40 pozitif, 120 negatif; oran 1:3 korunur

c) 40 pozitif, 472 negatif

d) 256 pozitif, 256 negatif

### Kendin yap

1. **Çapa sayısı ve kapsama.** (a) FPN'li torchvision modeli 800×1216 dolgulu girdide kaç çapa üretir? Seviye başına yaz. (b) Aynı girdide makalenin tek ölçekli düzeni (adım 16, 3 boyut × 3 oran) kaç çapa üretir? (c) 139 numaralı görüntünün gerçek kutularında en iyi çapa IoU'larının ortalaması 0,65 civarındadır. Neden kural (i) olmadan yarısından fazlası pozitif alamaz? Kodun `capa_uret` ve `esle` fonksiyonlarıyla doğrula. **Cevap:**  (a) 200·304·3 = 182400; 100·152·3 = 45600; 50·76·3 = 11400; 25·38·3 = 2850; 13·19·3 = 741. Toplam 242991 (kod çıktısı Bölüm 2). (b) 800/16 = 50, 1216/16 = 76: 50·76·9 = 34200. FPN yaklaşık 7 kat çok çapa üretir; bunların %75'i *P*₂'dedir ve 32²'lik küçük çapalardır. (c) Çapa ızgarası seyrektir: *P*₄'te merkezler 16 pikselde bir, boyutlar 2 katında bir, oranlar üç tanedir. Gerçek kutu iki boyutun ya da iki oranın arasına düştüğünde en iyi IoU 0,5-0,7 arasında kalır. Koddaki listede 20 kutunun 11'inin en iyi IoU'su 0,7'nin altındadır (en küçüğü 0,405). Kural (i) her birine en az bir pozitif verir; pozitif sayısı 30'dan 83'e çıkar. Artış 11'den büyüktür, çünkü kural eşitlikleri de alır: küçük bir gerçek kutuyu tamamen içeren birkaç aynı boyutlu çapanın IoU'su aynıdır (`alan_g/alan_a`); hepsi pozitif olur.
2. **Kod çözmenin kırpması ve hatası.** (a) Çapa 16×16, `t_w = 6` (ağırlık 1). Kırpmasız ve kırpmalı genişlik nedir? (b) Ağırlık (10, 10, 5, 5) iken kırpma `t_w`'nin hangi değerinde başlar? (c) Bir çapaya göre 100 kat geniş bir gerçek kutu kodlanıp çözülürse ne olur? Kodun `kodla`/`coz` fonksiyonlarıyla dene. **Cevap:**  (a) Kırpmasız 16*e*⁶ = 16·403,43 = 6455 piksel. Kırpmalı: `t_w` ln 62,5 = 4,135'e iner: 16·62,5 = 1000 piksel. (b) Kırpma `t_w/w_w`'ye uygulanır: `t_w/5 > 4,135 ⇔ t_w > 20,67`. (c) `t_w* = ln 100 = 4,605 > 4,135`: kodlama kırpmaz, ama kod çözme kırpar; genişlik 62,5 *w*ₐ çıkar, gerçek kutu geri gelmez. Kodun 3. bölümü bu yüzden rastgele kutularda genişlik oranını 25 ile sınırlar. Pratikte bu, çapası çok küçük kalan dev nesnede olur; FPN'in 512² çapası bunu önler.
3. **RoI Pooling'in nicemleme hatası, elle.** Adım 16. Kutunun sol kenarı *X*₁ = 100 + *δ*, *δ* ∈ [0, 32). (a) RoI Pooling'in nicemlenmiş başlangıcını piksel cinsinden *δ*'nın fonksiyonu olarak yaz. (b) Hata (16·[*X*₁/16] − *X*₁) hangi *δ*'da en büyük, hangi *δ*'da en küçüktür? (c) Şekil 5'in sol panelinde RoIPool eğrisinin neden yalnız 3 farklı değer aldığını açıkla. **Cevap:**  (a) *X*₁/16 = 6,25 + *δ*/16. Yuvarlama (yarım yukarı): *δ* ∈ [0, 4) → 6, *δ* ∈ [4, 20) → 7, *δ* ∈ [20, 32) → 8. Nicemli başlangıç 96, 112, 128 piksel. (b) Hata 96 − 100 − *δ* = −4 − *δ* (*δ* < 4); 112 − 100 − *δ* = 12 − *δ* (4 ≤ *δ* < 20); 128 − 100 − *δ* = 28 − *δ* (20 ≤ *δ* < 32). En büyük +8: *δ* = 4 ve *δ* = 20'de (yuvarlamanın yukarı sıçradığı yer). En küçük −8'e yaklaşır: *δ* → 4⁻ ve *δ* → 20⁻; 0,25 adımlı ızgarada −7,75 (kod çıktısı). (c) Başlangıç yalnız üç değer alır (6, 7, 8). Bitiş (164 + *δ*)/16 de aynı *δ* noktalarında sıçrar (10,25 + *δ*/16). Kutunun nicemli hâli yalnız üç farklıdır; bölmeler ve en büyük değerler de üç farklıdır. RoIAlign her *δ*'da farklı değer verir: 129 noktanın 129'u farklı.

**Medium yazısı fikri.** Başlık: "Faster R-CNN'i torchvision'dan söküp yeniden takmak: 242991 çapadan 88 tespite." Üç şekil: (1) Şekil 1'deki akış ve her adımdaki sayı (242991 → 4741 → 1000 → 90000 → 617 → 88); (2) Şekil 5'teki RoI Pooling basamakları ve RoIAlign'ın düz eğrisi; (3) hız-doğruluk grafiği: aynı omurgada iki aşama ile tek aşama.

## Konu 3: Tek aşamalı tespit ve YOLO ailesi

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html)): Açgözlü NMS, aynı sınıftan iki kutunun IoU'su eşiği aşarsa ne yapar? NMS eşiğini 1,0 yaparsak ne olur?

**Soru 2.** Soru 2 ([Aşama 3, Ders 0015](../../asama-3/lessons/0015-ilklendirme-xavier-kaiming.html)): Bir sigmoid çıkışının başlangıçta *π* = 0,01 olasılık vermesi için son katmanın sapması *b* ne olmalı?

**Soru 3.** Soru 3 ([Ders 0015](0015-faster-rcnn-iki-asamali-tespit.html)): Faster R-CNN'in RPN'i 242991 çapadan nasıl dengeli bir eğitim kümesi kurar? Bu çözüm tek aşamalı tespitte neden yoktur?

### Neden gerekli

İki aşamalı tespit (Ders 0015) doğrudur ama iki iş yapar: önce öneri, sonra sınıflandırma. Gecikme iki aşamanın toplamıdır. Tek aşamalı tespit (one-stage detection) bu ikisini tek ağda birleştirir: görüntüyü bir kez işler, her konum için hem "nesne var mı, hangi sınıf" hem "kutu nerede" sorusunu aynı ileri geçişte cevaplar. Video akışı, kenar cihaz ve gerçek zamanlı kullanım için bu tasarım standarttır (YOLO ailesi).

Bu tasarım üç sorunu açığa çıkarır; ders bu üç sorunun çözümlerini sırayla kurar.

1. **Dengesizlik.** Bir görüntüde yaklaşık 100 bin aday konum vardır, nesne ise onlarca. Kolay negatifler kaybı ezer. Çözümler: odak kaybı ve önsel sapma ilklendirmesi.
2. **Etiket atama.** Hangi konum hangi gerçek kutunun pozitifi olacak? Sabit IoU eşiği (RetinaNet), uyarlamalı eşik (ATSS), görev hizalı atama (TAL) ve çapasız atama (FCOS) bu sorunun yanıtlarıdır.
3. **Yinelenen tespit.** Bir nesnenin birçok pozitifi olunca aynı nesne birçok kez bulunur ve NMS gerekir. NMS gecikme ekler ve elle ayarlı eşik ister. Bire-bir atamayla eğitilen başlık NMS'yi kaldırır (YOLOv10, YOLO26).

Mühendis için pratik sonuç: Ultralytics, torchvision RetinaNet ve FCOS kodunun her parçası bu dersin bir bölümüdür. Parçaları sıfırdan yazıp kütüphaneyle karşılaştırırsın: odak kaybı `torchvision.ops.sigmoid_focal_loss` ile, TAL `TaskAlignedAssigner` ile, DFL `DFLoss` ile, mAP `pycocotools` ile eşleşir. Ayrıca ince ayar, boyut seçimi ve dilimli çıkarım kararlarını sayıyla verirsin.

### Sezgi

**Izgara: her hücre kendi bölgesinden sorumlu.** YOLOv1 görüntüyü *S*×*S* hücreye böler. Nesnenin merkezi hangi hücreye düşerse o hücre nesneyi tahmin eder. Öneri adımı yoktur; ağ tek geçişte bütün hücrelerin çıkışını verir. Sonraki sürümler bu fikri korur ve üç şey ekler: çok ölçekli ızgaralar (küçük nesne için ince, büyük nesne için kaba ızgara), daha iyi etiket atama ve daha iyi kayıp.

**Çok ölçek.** SSD (Liu ve ark. 2016) ve FPN'li RetinaNet farklı derinlikteki haritaların her birinden tahmin yapar. Adım 8'lik harita küçük nesneyi, adım 32'lik harita büyük nesneyi yakalar. YOLO26 bu düzeni kullanır: 640 girdide 80² + 40² + 20² = 8400 tahmin noktası (Ders 0014'teki 84×8400 çıktının 8400'ü).

**Dengesizlik: kolay olanı sustur.** 100 bin konumun 99 900'ü arka plan. Her biri küçük kayıp verse de toplamı yüzlerce pozitifi bastırır. Odak kaybı kolay örneğin kaybını `(1 − p_t)^γ` kadar küçültür: *p*ₜ = 0,9 olan örnek 100 kat, *p*ₜ = 0,968 olan 1000 kat az kayıp verir. Zor örnek ise neredeyse dokunulmadan kalır.

**Çapa yerine nokta.** FCOS çapa kutusu kullanmaz. Her öznitelik konumu görüntüde bir noktadır; nokta nesnenin içindeyse dört uzaklık tahmin eder: sola, yukarı, sağa, aşağı (ltrb). Çapa ızgarası, oran ve boyut seçimi ve IoU eşiği ayarları ortadan kalkar. Nesnenin kenarına yakın noktalar kötü kutu verir; merkezlilik skoru onları çıkarımda sönümler.

**Atama = öğretmen.** Eğitimde hangi konumun "pozitif" sayılacağı, ağa neyin doğru olduğunu söyler. TAL'in fikri: sınıf skoru yüksek *ve* kutusu iyi olan konumu seç; böylece sınıflandırma ve konumlama aynı konumda uyumlu olur. Atama yanlışsa ağ skoru yüksek ama kutusu kötü tahminler üretir; AP bu uyumsuzlukta kaybolur.

**NMS'siz: bire-bir.** Eğitimde her nesneye *tek* pozitif verilirse ağ "bu nesneyi başka konum da bulmasın" diye öğrenir; çıkışta yinelenen kutu kalmaz, NMS gerekmez. YOLOv10'un fikri iki başlıktır: bire-çok başlık zengin gradyan verir (yalnız eğitimde), bire-bir başlık çıkarımda çalışır. YOLO26 bu düzenin üstüne kurulur ve DFL'yi kaldırır.

**Dilim: küçük nesneyi büyüt.** 4000×3000 piksellik bir görüntüyü 640'a indirirsen 20 piksellik nesne 3 piksele düşer. Dilimli çıkarım (SAHI) görüntüyü örtüşen karolara böler, her karoyu ayrı çalıştırır, kutuları görüntü koordinatına geri taşır ve birleştirir. Nesne büyük görünür; bedel karo sayısı kadar gecikmedir. 640 piksellik COCO'da bu hile pek kazandırmaz; kodun 10. bölümü bunu ölçer.

![YOLO düzeni: görüntü, omurga, boyun (PAN), üç ölçekli başlık, bire-bir ve bire-çok dalları](gorsel/k3-sek-01.png)

*Şekil 1. Tek aşamalı YOLO düzeni (YOLO26n ölçeği, 640 girdi). Omurga üç adımda öznitelik üretir; boyun (PAN) anlamı aşağı, konumu yukarı taşır; her seviyede ortak yapılı ayrık başlık (decoupled head) kutuyu ve sınıfı ayrı dallarla verir. Toplam 6400 + 1600 + 400 = 8400 nokta. Eğitimde ek bire-çok dal (yalnız eğitimde) kullanılır; çıkarımda bire-bir dal çalışır (Matematik Bölüm 11).*

### Matematik: adım adım

#### 1. YOLOv1: ızgara, tensör ve kayıp (YOLO §2)

Kaynak: Redmon ve ark., YOLO §2 "Unified Detection". Görüntü *S*×*S* ızgaraya bölünür. Her hücre *B* kutu ve her kutu için güven tahmin eder, ayrıca hücre başına *C* sınıf olasılığı. Her kutu 5 sayıdır: *x*, *y*, *w*, *h* ve güven. Çıkış tensörü *S*×*S*×(5*B* + *C*). Makale PASCAL VOC'ta *S* = 7, *B* = 2, *C* = 20 kullanır: 7×7×(5·2 + 20) = 7×7×30 = 1470 sayı ve 7·7·2 = 98 kutu (§2.1 ve §2.3).

Kayıp toplam kareli hatadır (sum-squared error). Makale iki sorunu görür ve ikisini de düzeltir.

![Türetme kartı: 1. YOLOv1: ızgara, tensör ve kayıp (YOLO §2)](gorsel/k3-tur-01.png)

*Türetme kartı: YOLOv1: ızgara, tensör ve kayıp (YOLO §2) (adımlar numaralı).*

Tam kayıp (YOLO §2.2, numarasız denklem):

![Formül: \begin{aligned} L ={}& \lambda_{\text{coord}} \sum_{i=0}^{S^2}\sum_{j=0}^{B} \mathbb 1^{\text{obj}}_{ij}\big[(x_i-\hat x_i)^2 + (y_i-\hat y_i)^2\big] + \lambda_{\text{coord}} \sum_{i,j} \mathbb 1^{\text{obj}}_{ij}\big[(\sqrt{w_i}-\sqrt{\hat w_i})^2 + (\sqrt{h_i}-\sqrt{\hat h_i})^2\big] \\ &+ \sum_{i,j} \mathbb 1^{\text{obj}}_{ij}(C_i-\hat C_i)^2 + \lambda_{\text{noobj}} \sum_{i,j} \mathbb 1^{\text{noobj}}_{ij}(C_i-\hat C_i)^2 + \sum_{i} \mathbb 1^{\text{obj}}_{i} \sum_{c} (p_i(c)-\hat p_i(c))^2 . \end{aligned}](gorsel/k3-form-01.png)

`𝟙^(obj)_(ij) = 1`, ancak *i* hücresinin *j* kutusu o nesneden "sorumluysa": hücrede nesne var ve *j* kutusu o nesneyle en yüksek anlık IoU'ya sahip. Bu, hücre içindeki kutular arasında uzmanlaşma doğurur (boy, oran, sınıf). Kısıtlar (§2.4): hücre başına yalnız *B* kutu ve tek sınıf kümesi vardır; bir hücreye düşen küçük sürü nesneler (kuş sürüsü) bulunamaz; yeni oran ve boy kalıplarına genelleme zayıftır.

**SSD (Liu ve ark. 2016; adla).** Tek aşamalı ve çok ölçeklidir: *m* = 6 öznitelik haritasının her birinden doğrudan sınıf ve kutu ofseti tahmin eder. Harita *k* için varsayılan kutu (default box, çapa) ölçeği doğrusal artar: *s*ₖ = *s*ₘᵢₙ + ((*s*ₘₐₓ − *s*ₘᵢₙ)/(*m* − 1))(*k* − 1), *s*ₘᵢₙ = 0,2, *s*ₘₐₓ = 0,9 (görüntü kenarına oran). En-boy oranı *a* ∈ {1, 2, 3, *frac*12, *frac*13} için *w* = *s*ₖ√*a*, *h* = *s*ₖ/√*a*; ayrıca *a* = 1 için *s*′ₖ = √(*s*ₖ*s*ₖ₊₁) ölçekli bir kutu eklenir. Haritada konum başına 4 ya da 6 kutu vardır. SSD300'de 38²·4 + 19²·6 + 10²·6 + 5²·6 + 3²·4 + 1²·4 = 5776 + 2166 + 600 + 150 + 36 + 4 = 8732 kutu çıkar. Alçak çözünürlüklü derin harita büyük nesneyi, yüksek çözünürlüklü sığ harita küçük nesneyi yakalar; RetinaNet'in FPN'i ve YOLO26'nın üç adımı aynı fikrin devamıdır. Dengesizliği SSD, kolay negatifleri atarak çözer (zor negatif madenciliği: kayba göre sıralanan negatiflerden en çok negatif:pozitif = 3:1 tutulur); odak kaybı bu elle ayarlı örneklemenin yerini alır (Bölüm 4).

#### 2. YOLOv3: kutu kodlaması, nesnellik ve üç ölçek (YOLOv3 §2.1)

Kaynak: Redmon ve Farhadi, YOLOv3 §2.1 ve Şekil 2. Ağ `t_x, t_y, t_w, t_h` tahmin eder. Hücre görüntünün sol üst köşesinden `(c_x, c_y)` ofsetindeyse ve kutu önseli `(p_w, p_h)` ise:

![Formül: b_x = \sigma(t_x) + c_x,\quad b_y = \sigma(t_y) + c_y,\quad b_w = p_w e^{t_w},\quad b_h = p_h e^{t_h}.](gorsel/k3-form-02.png)

Sigmoid, merkezi hücre içinde tutar (*σ* ∈ (0, 1)). Genişlik ve yükseklik Faster R-CNN'deki gibi çapaya göre logaritmiktir (Ders 0015, denklem (2)). Nesnellik (objectness) lojistik regresyonla tahmin edilir: önsel bir gerçek kutuyla diğer önsellerden daha çok örtüşüyorsa hedef 1. En iyi olmayan ama IoU'su 0,5'i aşan önsel yok sayılır. YOLOv3 üç ölçekte tahmin eder; her ölçekte hücre başına 3 önsel: çıkış *N*×*N*×[3·(4 + 1 + 80)] = *N*×*N*×255 (COCO, 80 sınıf).

Not: çapa tabanlı YOLO'lar (v3, v5) önselleri veri kümesinden k-ortalamalarla seçer. Sonraki sürümler (v8 ve sonrası) çapasızdır; Matematik Bölüm 7.

#### 3. Dengesizlik sayısal olarak (Odak kaybı §1, §3)

Kaynak: Lin ve ark., "Focal Loss for Dense Object Detection" §1: yoğun dedektör görüntü başına yaklaşık 10⁵ konum değerlendirir; nesne sayısı onlarla ölçülür; oran 1:1000 mertebesindedir (§1). RetinaNet P3-P7'de konum başına 9 çapa kullanır ve sayıları bu mertebeye çıkarır (§4). İki aşamalı dedektörler dengesizliği iki mekanizmayla çözer: öneri aşaması (1-2 bin adaya iner) ve ayarlanmış mini-batch örneklemesi (§3.4). Tek aşamalıda ikisi de yoktur.

Çapraz entropi (CE) ikili sınıflandırma için, *y* ∈ {±1}, *p* ∈ [0, 1] modelin *y* = +1 olasılığı (denklem (1)):

![Formül: \text{CE}(p, y) = \begin{cases} -\ln p & y = +1 \\ -\ln(1-p) & \text{aksi halde.} \end{cases}](gorsel/k3-form-03.png)

Gösterimi kısaltmak için *p*ₜ = *p* (*y* = +1) ya da 1 − *p* (aksi) (denklem (2)); CE = −ln *p*ₜ. Önemli özellik: *p*ₜ ≫ 0,5 olan kolay örnekler bile sıfırdan büyük kayıp verir. 100 000 negatifin her biri *p*ₜ = 0,99 ise her biri 0,01005 kayıp verir; toplam 1005. Bir pozitifin kaybı −ln 0,01 = 4,6'dır; 100 pozitifin toplamı 461. Kolay negatifler daha baskındır; gradyan çoğunlukla "arka plan, arka plan" der.

İlk çare (§3.1): sınıf ağırlığı *α*. *α*ₜ, *p*ₜ gibi tanımlanır (*y* = +1 için *α*, aksi halde 1 − *α*); denklem (3): CE(*p*ₜ) = −*α*ₜ ln *p*ₜ. *α* pozitif/negatif dengesini ayarlar ama kolay/zor ayrımı yapmaz: kolay negatiflerin toplamı küçülür ama göreli sırası değişmez.

#### 4. Odak kaybı: tanım (§3.2) ve sayısal çarpan

Lin ve ark. CE'ye bir modülasyon çarpanı ekler (denklem (4), *γ* ≥ 0):

![Formül: \text{FL}(p_t) = -(1-p_t)^{\gamma}\ln p_t .](gorsel/k3-form-04.png)

İki özellik (§3.2). (1) Örnek yanlış sınıflandırılmışsa *p*ₜ küçüktür, çarpan 1'e yakındır; kayıp değişmez. *p*ₜ → 1 iken çarpan 0'a gider. (2) *γ* düşüşün hızını ayarlar; *γ* = 0 CE'dir. Makalenin en iyi değeri *γ* = 2. Pratik biçim, *α* ile birlikte (denklem (5)); RetinaNet bu kaybı bütün çapalarda toplar ve gerçek kutuya atanmış çapa sayısına böler (§4.1):

![Formül: \text{FL}(p_t) = -\alpha_t (1-p_t)^{\gamma}\ln p_t, \qquad \gamma = 2,\ \alpha = 0{,}25 .](gorsel/k3-form-05.png)

Not: *α* = 0,25 pozitife 0,25, negatife 0,75 ağırlık verir; yani *negatife* daha çok. Sezgiye aykırıdır; sebep şudur: *γ* kolay negatifleri zaten o kadar bastırır ki pozitifin payını daha da artırmak gerekmez, hatta küçültmek daha iyi çıkar (§5.1; *γ* = 2 için *α* = 0,25 en iyisidir). *α* ve *γ* birlikte seçilir.

CE'nin FL'ye oranı *α*'sız `1/(1 − p_t)^γ`'dır. *γ* = 2: *p*ₜ = 0,5 için 1/0,25 = 4; *p*ₜ = 0,9 için 1/0,01 = 100; *p*ₜ = 0,968 için 1/0,032² = 976,6 (makale "yaklaşık 1000"); *p*ₜ = 0,99 için 10⁴. Yanlış sınıflananlar (*p*ₜ ≤ 0,5) en çok 4 kat küçülür; makalenin cümlesi budur. Kolay olan 100-10000 kat silinir.

#### 5. Odak kaybının türevi (Ek B, denklem (9)-(10))

*x* logit, *y* ∈ {±1}, *x*ₜ = *yx* (Ek A, denklem (6)), *p*ₜ = *σ*(*x*ₜ). Sigmoidin türevi *dp*ₜ/*dx*ₜ = *p*ₜ(1 − *p*ₜ).

![Türetme kartı: 5. Odak kaybının türevi (Ek B, denklem (9)-(10))](gorsel/k3-tur-02.png)

*Türetme kartı: Odak kaybının türevi (Ek B, denklem (9)-(10)) (adımlar numaralı).*

#### 6. Önsel sapma ilklendirmesi (§3.3, §4.1)

Sapma sıfırsa model başlangıçta her konuma *σ*(0) = 0,5 verir: 100 bin konumun hepsi "nesne olma olasılığı 0,5". İlk adımda negatiflerin kaybı 100 000·ln 2 olur ve tek başına eğitimi bozar (§3.3: "kararsızlık"). Çare: son sınıflandırma katmanının sapmasını, başlangıçta her konumun nesne olasılığı *π* olacak biçimde ayarla. Ağırlıklar ≈ 0 (*σ* = 0,01 Gauss) olduğundan logit ≈ *b*; *σ*(*b*) = *π* şartı:

![Formül: b = \ln\frac{\pi}{1-\pi} = -\ln\frac{1-\pi}{\pi} .](gorsel/k3-form-06.png)

RetinaNet *π* = 0,01 kullanır (§4.1 "Initialization"; makale sonuçların *π*'nin tam değerine dayanıklı olduğunu söyler): *b* = −ln 99 = −4,595120. Bu bir *ilklendirme* değişikliğidir, kayıp fonksiyonu değişmez (§3.3); hem CE hem FL için eğitimi kararlı kılar.

Ultralytics'in yaptığı: her seviyede sınıf dalı sapması `b = ln(5/(n_c(640/s)^2))`. Anlam: 640 görüntüde ortalama 5 nesne, `n_c` sınıfa eşit dağılmış, (640/*s*)² hücreye yayılmış olsun; hücre başına sınıf olasılığı `p = 5/(n_c (640/s)^2)` çok küçüktür, bu yüzden ln(*p*/(1 − *p*)) ≈ ln *p*. Yani RetinaNet'in *π* kuralının veriye göre ayarlanmış sürümüdür. `n_c = 80` için adım 8: 5/(80·6400) = 9,766·10⁻⁶, *b* = −11,5366.

#### 7. FCOS: çapasız tespit (Tian ve ark.)

FCOS (adla anılır; metni indirilmedi) çapayı kaldırır. Adım *s* olan seviyede öznitelik konumu (*i*, *j*), görüntüde (⌊*s*/2⌋ + *js*, ⌊*s*/2⌋ + *is*) noktasına düşer. Bir gerçek kutu (*x*₀, *y*₀, *x*₁, *y*₁) için nokta (*x*, *y*)'nin hedefi dört uzaklıktır:

![Formül: l = x - x_0,\quad t = y - y_0,\quad r = x_1 - x,\quad b = y_1 - y .](gorsel/k3-form-07.png)

Üç kural pozitifi belirler.

![Türetme kartı: 7. FCOS: çapasız tespit (Tian ve ark.)](gorsel/k3-tur-03.png)

*Türetme kartı: FCOS: çapasız tespit (Tian ve ark.) (adımlar numaralı).*

Merkezlilik (centerness): kenara yakın noktaların kutusu kötüdür. Hedef (FCOS denklem (3)):

![Formül: \text{merkezlilik}^* = \sqrt{\frac{\min(l, r)}{\max(l, r)}\cdot\frac{\min(t, b)}{\max(t, b)}} \in [0, 1] .](gorsel/k3-form-08.png)

Merkezde 1, kenarda 0. Ağ ayrıca merkezliliği tahmin eder (BCE ile). Çıkarımda sınıf skoru merkezlilikle çarpılır; kenar noktalarının skoru söner ve NMS onları eler. Regresyon çıkışı pozitif olsun diye exp(·) ile kodlanır; kayıp IoU kaybıdır (Ders 0014).

#### 8. Etiket atama: üç kural

**(a) Sabit IoU eşiği (RetinaNet §4, "Anchors").** Çapa gerçek kutuyla IoU ≥ 0,5 ise pozitif; [0; 0,4) ise arka plan; [0,4; 0,5) yok sayılır. Zayıflık: eşik nesne boyundan ve çapa şeklinden bağımsızdır. Kare çapa ve uzun ince nesne: 80×200'lük insan kutusuna 64×64 kare çapanın IoU'su en çok 64·64/(80·200) = 0,256; eşiği hiçbir çapa aşmaz. Kodun 4. bölümünde bu durum sayıyla görünür: pozitif 0.

**(b) ATSS (Zhang ve ark. 2020; adla).** Eşiği nesne başına veriden çıkar. Her seviyede gerçek kutunun merkezine en yakın *k* = 9 çapa aday olur; adayların IoU'larının ortalaması `m_g` ve standart sapması `v_g` alınır; eşik `t_g = m_g + v_g`; `IoU ≥ t_g` ve merkezi kutunun içinde olan adaylar pozitiftir. Sezgi: IoU'lar dağınıksa (iyi bir seviye var) eşik yükselir ve yalnız iyiler kalır; hepsi benzer kötüyse eşik düşer ve nesne pozitifsiz kalmaz. Kod 80×200'lük kutuda: aday ortalaması 0,3154, std 0,1066, eşik 0,4220, pozitif 9; sabit 0,5 kuralı 0 pozitif verir.

**(c) Görev hizalı atama, TAL (Feng ve ark., TOOD 2021; adla).** Sınıflandırma ve konumlamayı birlikte ölçen bir hizalama metriği:

![Formül: t = s^{\alpha}\, u^{\beta}](gorsel/k3-form-09.png)

*s*: tahminin o gerçek kutunun sınıfı için skoru; *u*: tahmin kutusunun gerçek kutuyla IoU'su (Ultralytics CIoU kullanır, negatifse sıfıra kırpar); Ultralytics varsayılanı *α* = 0,5, *β* = 6. Adımlar:

![Türetme kartı: 8. Etiket atama: üç kural](gorsel/k3-tur-04.png)

*Türetme kartı: Etiket atama: üç kural (adımlar numaralı).*

*β* = 6 neden büyük? *u*⁶ IoU farkını keskinleştirir: *u* = 0,5887 ve *u* = 0,4899 arasındaki oran 1,2017, altıncı kuvveti 3,01. Sınıf skoru `s^(0,5)` ise yumuşak çarpandır. Metrik hangi konumun "hem iyi sınıflayan hem iyi konumlayan" olduğunu seçer; pozitif sayısı nesneye göre değişir (kodda 10, 10, 2).

#### 9. Dağılım odak kaybı, DFL (GFL; Li ve ark. 2020, adla)

Kutu kenarı *y* (adım biriminde uzaklık) tek sayı yerine {0, 1, …, *R* − 1} üzerinde bir dağılım olarak tahmin edilir; *R* = reg\_max. Ağ *R* logit verir, softmax `S_0, …, S_(R−1)`. Tahmin beklenen değerdir: *ŷ* = Σᵢ *i* *S*ᵢ. Belirsiz kenar (bulanık sınır, örtüşme) dağılımın yayılmasıyla ifade edilir.

Eğitim hedefi *y*, *y*ᵢ ≤ *y* ≤ *y*ᵢ₊₁ iki komşu tam sayı arasındadır (*y*ᵢ₊₁ = *y*ᵢ + 1). Kayıp:

![Formül: \text{DFL}(S_i, S_{i+1}) = -\big((y_{i+1}-y)\ln S_i + (y - y_i)\ln S_{i+1}\big).](gorsel/k3-form-10.png)

Türetme: bu, hedef dağılımı *q*ᵢ = *y*ᵢ₊₁ − *y*, *q*ᵢ₊₁ = *y* − *y*ᵢ (toplam 1) olan iki durumlu bir çapraz entropidir. Çapraz entropi *H*(*q*, *S*), *S* = *q* iken en küçüktür ve değeri *H*(*q*)'dur (Gibbs eşitsizliği: *H*(*q*, *S*) = *H*(*q*) + KL(*q*‖*S*) ≥ *H*(*q*)). En iyi dağılımın beklenen değeri *ŷ* = *i* *q*ᵢ + (*i* + 1) *q*ᵢ₊₁ = *i*(*y*ᵢ₊₁ − *y*) + (*i* + 1)(*y* − *y*ᵢ). *y*ᵢ = *i*, *y*ᵢ₊₁ = *i* + 1 koyarsak = *i*(*i* + 1 − *y*) + (*i* + 1)(*y* − *i*) = *y*. Yani DFL'nin en iyisi tam olarak *ŷ* = *y* verir ve ağ, hedefin iki yanındaki tam sayılara olasılık yoğunlaştırmayı öğrenir.

YOLOv8-YOLO11 bu yolu kullanır (*R* = 16); YOLO26 kaldırmıştır (kodun 6. bölümünde ölçülür: reg\_max 1; kutu dalı 4 çıkış kanalı verir, yani doğrudan ltrb regresyonu). Ultralytics belgesinin gerekçesi (bu derste yeniden sınanmadı): dağılım başlığı dışa aktarmayı zorlaştırır ve kenar cihazda ek işlem ister; kaldırınca çıkış sadeleşir.

#### 10. Omurga, boyun, başlık; CSP, PAN; mozaik

**CSP (Cross Stage Partial).** Giriş kanalları iki yola bölünür. Bir yol ham kalır; diğeri *n* dar boğaz bloktan geçer. İki yol birleştirilir (concat), 1×1 evrişim karıştırır. Yarı kanal bloklardan geçtiği için hesap yaklaşık yarıya iner ve gradyan iki farklı yoldan akar. YOLOv7'nin E-ELAN'ı (YOLOv7 §3.1) aynı ailedendir: gradyan yolunu bozmadan kardinaliteyi genişletir. YOLO11 ve YOLO26'daki C3k2 bloğu CSP'nin kısaltılmış biçimidir.

**PAN (Path Aggregation Network).** FPN yalnız yukarıdan aşağı yolu (anlamı sığ haritaya taşı) kurar. PAN ikinci bir aşağıdan yukarı yol ekler: ince haritadaki konum bilgisi kaba haritaya iner. Sonuç: üç seviyenin her biri hem anlam hem konum taşır. Şekil 1'deki boyun budur.

**Ayrık başlık.** Sınıflandırma "ne" ister, konumlama "tam nerede". İkisi aynı öznitelikle çatışır. Başlık iki dala ayrılır: kutu dalı (son katman 4·*R* kanal) ve sınıf dalı (*C* kanal). YOLO26n'de ölçülen: kutu dalı 4, sınıf dalı 80 kanal.

**Mozaik artırma (Aşama 3, Ders 0022'ye ek).** Dört eğitim görüntüsü bir tuvalde birleştirilir (tuval 2*s*×2*s*, *s* = 640; birleşme noktası rastgele), sonra rastgele afin dönüşümle *s*×*s* kesilir. Kutular görüntülerle birlikte taşınır ve kenarda kesilir. Faydaları: (1) bir örnekte dört bağlam; (2) küçük batch'te bile her adımda çok nesne ve çeşitli ölçek; (3) BatchNorm istatistiği daha zengin. Son epoch'larda (`close_mosaic`) mozaik kapatılır: ağ gerçek görüntü dağılımında son kez uyum sağlar. Etiket dönüşüm kuralı (kutuyu görüntüyle taşı, kırp, küçük kalanı at) Ders 0022 Bölüm 9'dadır.

#### 11. NMS'siz başlık: bire-çok ve bire-bir (YOLOv10; Wang ve ark. 2024, adla)

NMS'in sebebi bire-çok atamadır: TAL her nesne için *k* = 10 pozitif seçer. Hepsi eğitimde *t̂* hedefine yaklaşır; çıkarımda hepsi yüksek skor verir; yinelenen kutu doğar. Bire-bir atama her nesne için *k* = 1 pozitif seçer (en büyük *t*). Ağ yalnız o konumda yüksek skor vermeyi öğrenir; komşu konumlar negatif olduğundan bastırılır.

Tek başına bire-bir eğitim, nesne başına 1 gradyan kaynağıyla yavaş öğrenir. YOLOv10'un çözümü: *iki başlık*. Bire-çok başlık (çok pozitif) eğitimde zengin gradyan verir; bire-bir başlık (tek pozitif) çıkarımda çalışır. İki başlık aynı metriği kullanırsa (tutarlı ikili atama) bire-çok başlığın iyi bulduğu konum, bire-bir başlığın da seçtiği konumdur; gradyanlar aynı yöne bakar. Ayrıntı ve ispat YOLOv10'dadır (indirilmedi; derste adla anılır).

YOLO26 bu düzeni kurar: `one2one_cv2` dalı vardır (kodun 6. bölüm çıktısı: "bire-bir dal var: True"), DFL yoktur (reg\_max 1). YOLO11 ise çıkışında NMS bekler, DFL'si vardır (reg\_max 16); kurulu sürümde iki ağırlık dosyasını açıp başlık türü ve `reg_max` okunarak doğrulandı. Ölçüm (kodun 8. bölüm çıktısı): 500 COCO görüntüsünde bire-bir başlık AP 0,4413, bire-çok + NMS başlık 0,4417; yani eşit. Gecikme (batch 1): bire-bir toplam 13,99 ms, bire-çok + NMS 16,42 ms. Fark ağda değil son işlemdedir (0,68 ms karşı 2,08 ms). NMS'i kapatınca (eşik 1,0) görüntü başına yaklaşık 141 yinelenen çift kalır: bire-çok başlığın NMS'siz kullanılamayacağının kanıtı.

#### 12. MuSGD ve Newton-Schulz dikgenleştirmesi

Muon (Jordan ve ark. 2024, adla) ağırlık matrisinin gradyanını (momentumlu) *G* alır, tekil değer ayrışımı *G* = *U*Σ*V*ᵀ için *UV*ᵀ yönünde adım atar: yani bütün tekil değerleri 1'e çeker. Sezgi: gradyan bir yönde baskınsa (büyük tekil değer) güncelleme o yönde çok gider; dikgenleştirme bütün yönleri eşitler. SVD pahalıdır; Newton-Schulz yinelemesi yalnız matris çarpımıyla yaklaşık *UV*ᵀ verir:

![Formül: X_0 = \frac{G}{\lVert G\rVert_F},\qquad X_{k+1} = aX_k + b\,(X_kX_k^{\top})X_k + c\,(X_kX_k^{\top})^{2}X_k,\quad (a,b,c) = (3{,}4445;\ -4{,}7750;\ 2{,}0315).](gorsel/k3-form-11.png)

*X*ₖ = *U*Σₖ*V*ᵀ ise yineleme her tekil değere tek değişkenli bir polinom uygular: *s* ↦ *f*(*s*) = *as* + *bs*³ + *cs*⁵. Bu bir sayı yinelemesidir; her adım tekil değerleri ayrı ayrı dönüştürür, *U* ve *V* sabit kalır. Elle okuma: (1) *f*′(0) = *a* = 3,4445. Küçük tekil değer her adımda en çok 3,4445 kat büyür; beş adımda 3,4445⁵ ≈ 485 kat. Başlangıçta *s*ₘᵢₙ/*s*ₘₐₓ ≈ 1/1536 olan bir matris 485 katla da 1'e ulaşamaz; kod bunu gösterir. (2) *f*(1) = 3,4445 − 4,7750 + 2,0315 = 0,7010. Sabit nokta 1 değildir; Muon katsayıları tekil değerleri tam 1'e değil, kabaca [0,7; 1,2] aralığına sıkıştırır (hız için bilinçli seçilmiş katsayılar). Kod (kod bölüm 7): iyi koşullu *G* için tekil değerler [0,682; 1,056].

Ultralytics `MuSGD`: Muon ve SGD güncellemelerinin karışımı (`muon = 0,5`, `sgd = 0,5` varsayılan). Sınıfın örneğinde evrişim ağırlıkları `use_muon` grubuna, diğer parametreler saf SGD grubuna girer. Kurulu sürümde `optimizer="auto"` toplam yineleme sayısı 10000'i aşarsa MuSGD, aşmazsa AdamW seçer (kaynak kod, `engine/trainer.py`); küçük ince ayarlar bu yüzden AdamW kullanır (kodun 9. bölümü gösterir).

#### 13. Boyutlar ve seçim

Ultralytics aynı mimariyi iki ölçekle (derinlik, genişlik) ve bir tavanla büyütür: n, s, m, l, x. Parametre ve GFLOPs ölçüsü (kodun 6. bölüm çıktısı) boyut seçimini sayısal yapar: n → x arası 194,4/5,5 ≈ 35 kat işlem. Seçim kuralı: önce gecikme ve bellek sınırı, sonra doğruluk; GPU sunucuda m ya da l, kenar cihazda n ya da s; küçük nesne ve yüksek çözünürlükte girdi boyunu büyütmek (ve s/m seçmek) çoğunlukla x modeline geçmekten ucuzdur. Ölçmeden karar verme: kendi verinde ve kendi donanımında dene.

#### 14. Dilimli çıkarım, SAHI (Akyon ve ark. 2022; adla)

Girdi *H*×*W*, karo *T*, örtüşme oranı *o*. Adım *d* = ⌊*T*(1 − *o*)⌋. Karo başlangıçları 0, *d*, 2*d*, … *W* − *T*'yi aşmayacak kadar; son karo kenara oturmazsa *W* − *T* eklenir (kod `dilim_baslangic`). Her karoda model çalışır; kutulara karonun başlangıç ofseti eklenir. Birleştirme iki ölçüyle yapılabilir:

- **IoU.** Ders 0014'ün sınıf bazlı NMS'i.
- **IOS (kesişim / küçük kutunun alanı).** Büyük bir nesne karo sınırında kesilir; kesik parça, tam kutunun içinde kalır. Kesik parçanın IoU'su küçüktür (alanı büyük kutuyla kıyaslanınca), ama IOS'u yüksektir (parçanın neredeyse tamamı tam kutunun içinde). IOS onu siler.

Maliyet: *K* karo + 1 tam görüntü = *K* + 1 ileri geçiş. 640×480 görüntüde *T* = 320, *o* = 0,2 → *d* = 256; *x* başlangıçları {0, 256, 320}, *y* başlangıçları {0, 160}: *K* = 6, toplam 7 geçiş. Karolar tek batch'te çalışırsa gecikme 7 kat değil, GPU'nun doluluğuna göre daha azdır (kodun 10. bölümü ölçer: tam görüntü + karolar tek batch'te ve IOS birleştirmesiyle birlikte 2,9 kat).

![FCOS: nokta, ltrb uzaklıkları ve merkezlilik; DFL dağılımı](gorsel/k3-sek-02.png)

*Şekil 2. Solda FCOS ltrb hedefi (Matematik Bölüm 7; kodun 3. bölüm çıktısındaki aynı nokta). Sağda DFL'nin dağılımı (Matematik Bölüm 9; logit (0, 2, 1, −1)). Mavi çubuk en büyük olasılık (*i* = 1); hedef *y* = 1,3 iki tam sayı (1 ve 2) arasındadır; kayıp 0,7 ln *S*₁ + 0,3 ln *S*₂'nin eksisidir.*

![Odak kaybı eğrileri ve türevi: gamma değerlerine göre kayıp, CE ile FL türevi](gorsel/k3-sek-03.png)

*Şekil 3. Solda `FL(p_t) = −(1 − p_t)^γ ln p_t` farklı *γ* için; gri bölge iyi sınıflanmış örnekler. Sağda denklem (10)'un türevi: CE (*γ* = 0) *x*ₜ büyüdükçe yavaş söner; FL (*γ* = 2) *x*ₜ > 0'dan itibaren hızla sıfırlanır. Kod 1. bölüm üretti.*

![FCOS atama: seviye ve gerçek kutuya göre pozitif noktalar, merkezlilik haritası](gorsel/k3-sek-04.png)

*Şekil 4. Kod 3. bölümün üç gerçek kutusu (A insan, B top, C çanta). Solda atama: işaret seviyeyi (P3 daire, P4 kare, P5 baklava), renk atanan kutuyu gösterir. Büyük kutu A, P4 ve P5'e düşer; küçük B ve C, P3'e. B ile C örtüşünce küçük alanlı B kazanır. Sağda pozitif noktaların merkezliliği (merkezde sarı, kenarda mor).*

### Elle örnek

Sekiz küçük hesap. Her ara sonucu kâğıda yaz; kodun ilgili bölümü aynı sayıları basar (kod çıktısında ondalık ayırıcı noktadır).

#### Adım 1: dört örnekte CE ve odak kaybı (kodun 1. bölümü)

*γ* = 2, *α* = 0,25. Dört logit: A (*x* = 2, *y* = 1), B (*x* = −1, *y* = 1), C (*x* = −4, *y* = 0), D (*x* = 1, *y* = 0). Önce *x*ₜ = *yx* için pozitifte *x*, negatifte −*x*.

- A: *x*ₜ = 2, *p*ₜ = *σ*(2) = 0,880797, CE = −ln 0,880797 = 0,126928, (1 − *p*ₜ)² = 0,119203² = 0,014209, *α*ₜ = 0,25. FL = 0,25·0,014209·0,126928 = 0,000451. Kolay pozitif 281 kat küçüldü.
- B: *x*ₜ = −1, *p*ₜ = 0,268941, CE = 1,313262, (1 − *p*ₜ)² = 0,731059² = 0,534447. FL = 0,25·0,534447·1,313262 = 0,175467. Zor pozitif CE'nin yalnız %13,4'ünü taşır (0,25·0,534447 = 0,1336).
- C: *x*ₜ = 4, *p*ₜ = 0,982014, CE = 0,018150, (1 − *p*ₜ)² = 0,017986² = 0,000324, *α*ₜ = 0,75. FL = 0,75·0,000324·0,018150 = 0,000004. Kolay negatif neredeyse sıfır.
- D: *x*ₜ = −1, *p*ₜ = 0,268941, *α*ₜ = 0,75. FL = 0,75·0,534447·1,313262 = 0,526401. Zor negatif kaybın büyük payını alır.
- Toplam: CE = 0,126928 + 1,313262 + 0,018150 + 1,313262 = 2,771602; FL = 0,000451 + 0,175467 + 0,000004 + 0,526401 = 0,702323. Kod: 2.771601 ve 0.702324 (yuvarlama).
- Türev (denklem (10), *α*ₜ'li). A için *y* = +1: (1 − *p*ₜ)² = 0,014209; *γp*ₜ ln *p*ₜ = 2·0,880797·(−0,126928) = −0,223599; *p*ₜ − 1 = −0,119203; toplam −0,342802. 0,25·(+1)·0,014209·(−0,342802) = −0,001218. D için *y*′ = −1, *α*ₜ = 0,75: 2·0,268941·(−1,313262) = −0,706386; −0,706386 − 0,731059 = −1,437445; 0,75·(−1)·0,534447·(−1,437445) = +0,576176. Autograd aynı sayıları verir.

#### Adım 2: dengesizlik ve önsel (kodun 2. bölümü)

- *n* = 100 000 konum, 100 pozitif; *π* = 0,01: *b* = −ln 99 = −4,595120; *σ*(*b*) = 0,01.
- *b* = 0, CE: her konum ln 2 = 0,693147; toplam 69 314,7; pozitif sayısına bölünce 693,1472. Negatif payı 99 900/100 000 = 0,9990.
- *b* = −4,595120, CE: pozitif 100·4,605170 = 460,517; negatif 99 900·0,010050 = 1004,0. Toplam 1464,5, bölünce 14,6455; negatif payı 0,6856.
- *b* = 0, FL: pozitif 0,25·0,25·0,693147 = 0,043322 ve negatif 0,75·0,25·0,693147 = 0,129965; toplam 100·0,043322 + 99 900·0,129965 = 12 987,8; bölünce 129,88. Önselsiz FL başlangıçta yine 129,9, yani *γ* tek başına yetmez.
- *b* önsel, FL: pozitif 0,25·0,99²·4,605170 = 1,128432; negatif 0,75·0,01²·0,010050 = 7,54·10⁻⁷. Toplam/100: 1,1284 + 0,00075 = 1,1291. Başlangıç kaybı 115 kat küçüldü (129,9/1,129); negatif payı 0,0007.
- Eğitim ortası (negatif `x ∼ N(−5; 1,5)`, pozitif `N(0; 1,5)`): *p*ₜ > 0,9 olan 96 797 kolay negatif var. CE'de kaybın %64,27'si bunlardan; pozitifin payı %4,76. FL'de kolay negatif %3,92; pozitif %27,35.

#### Adım 3: FCOS, üç nokta (kodun 3. bölümü)

Görüntü 320×320. Gerçek kutular: A (40, 60, 120, 260) insan; B (100, 200, 150, 250) top; C (90, 190, 160, 240) çanta. Seviyeler P3-P5, adımlar 8, 16, 32; aralıklar (0, 64], (64, 128], (128, ∞). Noktalar: P3 40² = 1600, P4 20² = 400, P5 10² = 100; toplam 2100.

- **P3 (108, 220).** A: *l* = 68, *t* = 160, *r* = 12, *b* = 40: en büyük 160 > 64: aralık dışı. B: (8, 20, 42, 30): içeride, en büyük 42 ∈ (0, 64], alan 50·50 = 2500. C: (18, 30, 52, 20): en büyük 52, alan 70·50 = 3500. B ve C geçerli; küçük alan B'de. Atama B, ltrb (8, 20, 42, 30). Merkezlilik √((8/42)(20/30)) = √(0,190476·0,666667) = √(0,126984) = 0,356348.
- **P4 (104, 216).** A: en büyük 156 > 128; B: en büyük 46 `< 64`; C: en büyük 56 `< 64`. Hiçbiri P4 aralığında; nokta arka plan, merkezlilik 0. Nesne var ama bu seviye o boyuta bakmıyor: ölçek kuralı iş görüyor.
- **P5 (112, 240).** A: (72, 180, 8, 20), en büyük 180 ≥ 128 geçerli, alan 16000. B: en büyük 40 `< 128`. C: *b* = 240 − 240 = 0: en küçük 0, "içeride" şartı > 0 bozuk. Atama A. Merkezlilik √((8/72)(20/180)) = √(0,111111·0,111111) = 0,111111; nokta A'nın alt kenarına yakın, skor güçlü sönüyor.
- **Pozitif sayısı (B).** P3 noktaları *x* = 4 + 8*j*. `100 < x < 150`: 108, 116, ..., 148 (6 nokta); *y* için de 6: 6·6 = 36. Kod: B için 36 (P3). C, B'nin alanından büyük olduğu için B'nin 30 noktasını kaybeder; kendi 42 geçerli noktasından 42 − 30 = 12 kalır. Kod: C için 12. A için P3 yok (160 > 64); P4'te 16, P5'te 12 (kod).

#### Adım 4: ATSS eşiği (kodun 4. bölümü)

Beş adayın IoU'su (0,60; 0,45; 0,30; 0,15; 0,05). Ortalama = 1,55/5 = 0,31. Sapmalar 0,29; 0,14; −0,01; −0,16; −0,26. Kareler 0,0841; 0,0196; 0,0001; 0,0256; 0,0676; toplam 0,1970. *n* − 1 ile varyans 0,04925, std 0,221923, eşik 0,531923. *n* ile varyans 0,0394, std 0,198494, eşik 0,508494. İki seçenek eşiği 0,023 oynatır; kodun sınıfı `torch.std` (*n* − 1) kullanır. Yalnız 0,60 bu eşiği aşar: pozitif 1 aday.

80×200 kutuda 27 aday: ortalama 0,3154, std 0,1066, eşik 0,3154 + 0,1066 = 0,4220; pozitif 9 (hepsi P4: orada en iyi IoU 0,4624). Kare çapa 64×64 (P3), 128×128 (P4), 256×256 (P5) için en iyi IoU 0,256; 0,4624; 0,2441; sabit 0,5 eşiği 0 pozitif verir.

#### Adım 5: TAL (kodun 4. bölümü, ikinci yarı)

Kodun 84 noktalı (64×64 görüntü; adımlar 8, 16, 32), 3 gerçek kutulu, rastgele skorlu bir sahnesinde *α* = 0,5, *β* = 6, *k* = 10. Gerçek kutu 0'ın en iyi pozitifi nokta (36, 12): *s* = 0,9973, *u* = 0,5887.

- `t = s^(0,5) u^6 = 0,99865·0,5887^6`. 0,5887² = 0,34657; 0,34657³ = 0,04163. *t* ≈ 0,04157; kod 0,041583 (*u* yuvarlanmamış).
- İkinci aday (24, 24): *s* = 0,9415, *u* = 0,4899, *t* = 0,013411. *s* neredeyse aynıdır (0,9973 karşı 0,9415); *t* 3,1 kat küçük: fark *u*⁶'dan gelir.
- Yumuşak hedef: *t̂* = *t*·max *u*/max *t*. max *u* = 0,5887, max *t* = 0,041583. (24, 24) için 0,013411·0,5887/0,041583 = 0,18987; kod 0,189874. En iyi noktanın hedefi max *u* = 0,5887'e eşittir: sınıf hedefi konum doğruluğuna bağlanır.
- Pozitif sayıları (gt başına): 10, 10, 2. Üçüncü kutu çok küçüktür (12×10); kenarları adımdan kısa olduğundan kutu adım boyuna genişletilir, yine de içine 10'dan az nokta düşer; bu yüzden pozitif sayısı 10'a ulaşmaz.

#### Adım 6: DFL (kodun 5. bölümü)

Logit (0, 2, 1, −1), hedef *y* = 1,3. *e*⁰ = 1, *e*² = 7,389056, *e*¹ = 2,718282, *e*⁻¹ = 0,367879; toplam 11,475217. *S* = (0,087144; 0,643914; 0,236883; 0,032059). Beklenen değer 0·0,087144 + 1·0,643914 + 2·0,236883 + 3·0,032059 = 1,213857 (kod 1,213856). *y*ᵢ = 1, *y*ᵢ₊₁ = 2; ağırlıklar 2 − 1,3 = 0,7 ve 1,3 − 1 = 0,3. ln 0,643914 = −0,440190, ln 0,236883 = −1,440190. DFL = 0,7·0,440190 + 0,3·1,440190 = 0,308133 + 0,432057 = 0,740190. En iyi dağılım (0; 0,7; 0,3; 0): −(0,7 ln 0,7 + 0,3 ln 0,3) = 0,249672 + 0,361192 = 0,610864 ve *ŷ* = 0,7 + 0,6 = 1,3. Mevcut dağılım 0,1293 fazla kayıp verir, bu KL(*q*‖*S*)'dir.

#### Adım 7: YOLO26 başlık ve boyut sayıları (kodun 6. bölümü)

- 640 girdi: 80² + 40² + 20² = 6400 + 1600 + 400 = 8400 nokta.
- Her noktada kutu dalı 4 kanal (4·reg\_max, reg\_max = 1), sınıf dalı 80 kanal: 8400×84 çıkış. YOLO11'in 4·16 = 64 kutu kanalı yok (reg\_max = 16 idi).
- Boyut oranı: GFLOPs 194,4/5,5 ≈ 35; parametre 55,726/2,409 ≈ 23. İşlem parametreden hızlı büyür: x modelinin genişliği 1,5 ve derinliği 1,0.

#### Adım 8: dilimli çıkarım sayıları (kodun 10. bölümü)

- 640×480, *T* = 320, *o* = 0,2: *d* = ⌊320·0,8⌋ = 256. *x*: 0, 256; *W* − *T* = 320 ve son başlangıç 256 ≠ 320 olduğundan 320 eklenir: {0, 256, 320}. *y*: 0 ve *H* − *T* = 160: {0, 160}. *K* = 3·2 = 6 karo; tam görüntüyle 7 geçiş. Kod ortalaması 5,78 (bazı COCO görüntüleri 640'tan küçüktür).
- İki karonun örtüştüğü bant: *x* için 256..320, genişlik 64 (= *T* − *d*). Bir kutu bu banda düşerse iki karoda da çıkar; birleştirme yinelemeyi siler.
- Karo 320, model girdisi 640: karo 2 kat büyütülür (`imgsz=640`). 20 piksellik nesne 40 piksel olur.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0016_tek_asamali_yolo.py`. Çalıştırma: `asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe -X utf8 asama-5\kod\0016_tek_asamali_yolo.py`. Ortam: torch 2.15.0+cu132, torchvision 0.29.2+cu132, ultralytics 8.4.223; tohum 0; toplam süre 256 saniye, tepe GPU belleği 2,61 GiB. Veri: COCO val2017'nin ilk 500 görüntüsü ve coco128. Ağırlık: `yolo26n.pt` (Ultralytics).

**Bölümler.**

1. Odak kaybı sıfırdan: elle örnek, `sigmoid_focal_loss` ve türev (10) ile karşılaştırma, *γ* tablosu, Şekil 3.
2. Dengesizlik ve önsel sapma; Ultralytics `bias_init` değerleri.
3. FCOS hedef ataması: vektör ve döngü sürümü, rastgele kutular, gidiş-dönüş, Şekil 4.
4. ATSS eşiği, IoU ≥ 0,5 kuralı ve TAL sıfırdan; Ultralytics `TaskAlignedAssigner` ile karşılaştırma.
5. DFL sıfırdan; `DFLoss` ve `DFL` katmanı ile karşılaştırma.
6. YOLO26 boyutları ve başlık yapısı.
7. Newton-Schulz dikgenleştirmesi sıfırdan; Ultralytics sürümüyle karşılaştırma.
8. COCO 500 görüntü: bire-bir ve bire-çok başlık, kendi değerlendirici ve `pycocotools`, gecikme, yinelenen çift.
9. coco128 üstünde 20 epoch ince ayar; mozaik örneği.
10. Dilimli çıkarım (SAHI) sıfırdan.

**Önceki derslerin kodu.** COCO değerlendiricisi Ders 0014'ün arayüzünü (görüntü, tespit, AP'ler) izler; kodda `coco_map` adıyla yeniden kurulur (101 noktalı geri çağırma, 10 IoU eşiği, `maxDets`, alan sınıfları) ve her çalıştırmada `pycocotools` ile karşılaştırılır. Fark her sette 0,00e+00'dır. IoU işlevi (`iou_xyxy`) ve CIoU (`ciou_cift`) Ders 0014'ün formülleridir.

#### Odak kaybı ve türevi

```
def odak_kaybi(x, y, alpha=0.25, gamma=2.0):
    """Lin ve ark. denklem (5): FL(p_t) = -alpha_t (1 - p_t)^gamma ln p_t. x: logit, y: 0/1."""
    xt = torch.where(y > 0, x, -x)              # (6): x_t = y' x, y' = +1 / -1
    ln_pt = -F.softplus(-xt)                    # ln sigma(x_t), taşmasız
    pt = ln_pt.exp()                            # (2): p_t
    alpha_t = alpha * y + (1 - alpha) * (1 - y)
    return -alpha_t * (1 - pt) ** gamma * ln_pt


def odak_turevi(x, y, alpha=0.25, gamma=2.0):
    """Denklem (10), alpha_t ile: dFL/dx = alpha_t y' (1-p_t)^gamma (gamma p_t ln p_t + p_t - 1)."""
    yi = 2 * y - 1
    pt = torch.sigmoid(yi * x)
    alpha_t = alpha * y + (1 - alpha) * (1 - y)
    return alpha_t * yi * (1 - pt) ** gamma * (gamma * pt * torch.log(pt) + pt - 1)
```

#### FCOS hedef ataması

```
def fcos_noktalari(H, W, adimlar=FCOS_ADIM):
    """FCOS: öznitelik konumu (i, j) -> görüntüde (floor(s/2) + j s, floor(s/2) + i s)."""
    pts, sev = [], []
    for k, s in enumerate(adimlar):
        ys, xs = torch.meshgrid(torch.arange(H // s), torch.arange(W // s), indexing="ij")
        p = torch.stack([s // 2 + xs * s, s // 2 + ys * s], -1).reshape(-1, 2).double()
        pts.append(p)
        sev.append(torch.full((len(p),), k))
    return torch.cat(pts), torch.cat(sev)


def fcos_hedef(noktalar, seviye, kutular, siniflar, araliklar=FCOS_ARALIK):
    """Vektör sürüm. Dönüş: sınıf (-1 arka plan), atanan gt indeksi, ltrb hedefi, merkezlilik."""
    x, y = noktalar[:, 0:1], noktalar[:, 1:2]                   # [P,1]
    l = x - kutular[None, :, 0]
    t = y - kutular[None, :, 1]
    r = kutular[None, :, 2] - x
    b = kutular[None, :, 3] - y
    ltrb = torch.stack([l, t, r, b], -1)                         # [P,G,4]
    icinde = ltrb.min(-1).values > 0
    m = ltrb.max(-1).values
    lo = torch.tensor([araliklar[k][0] for k in seviye.tolist()], dtype=torch.float64)[:, None]
    hi = torch.tensor([araliklar[k][1] for k in seviye.tolist()], dtype=torch.float64)[:, None]
    gecerli = icinde & (m >= lo) & (m <= hi)
    alan = ((kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1]))[None].expand_as(m).clone()
    alan[~gecerli] = math.inf
    en_kucuk, gi = alan.min(1)                                   # belirsizlik: en küçük alan
    poz = torch.isfinite(en_kucuk)
    hedef = ltrb[torch.arange(len(noktalar)), gi]
    sinif = torch.where(poz, siniflar[gi], torch.full_like(gi, -1))
    lr_ = hedef[:, [0, 2]]
    tb_ = hedef[:, [1, 3]]
    mz = torch.sqrt((lr_.min(1).values / lr_.max(1).values) * (tb_.min(1).values / tb_.max(1).values))
    mz = torch.where(poz, mz, torch.zeros_like(mz))
    return sinif, torch.where(poz, gi, torch.full_like(gi, -1)), hedef, mz
```

#### Görev hizalı atama (TAL)

```
def tal_ata(skor, tahmin, noktalar, gt_sinif, gt_kutu, topk=10, alpha=0.5, beta=6.0, adim=16, eps=1e-9):
    """Görev hizalı atama (TOOD), sıfırdan. skor [A,C] olasılık, tahmin [A,4] xyxy."""
    G, A = len(gt_kutu), len(noktalar)
    # 1) aday: nokta gt kutusunun içinde (kenarı adımdan küçük kutu adıma büyütülür)
    k = gt_kutu.clone()
    c, wh = (k[:, :2] + k[:, 2:]) / 2, k[:, 2:] - k[:, :2]
    wh = torch.where(wh < adim, torch.full_like(wh, adim), wh)
    k = torch.cat([c - wh / 2, c + wh / 2], 1)
    icinde = ((noktalar[None, :, 0] - k[:, None, 0] > eps) & (noktalar[None, :, 1] - k[:, None, 1] > eps)
              & (k[:, None, 2] - noktalar[None, :, 0] > eps) & (k[:, None, 3] - noktalar[None, :, 1] > eps))
    # 2) hizalama metriği t = s^alpha u^beta, yalnız adaylarda
    u = torch.zeros(G, A, dtype=skor.dtype)
    t = torch.zeros(G, A, dtype=skor.dtype)
    for g in range(G):
        i = icinde[g].nonzero().squeeze(1)
        ug = ciou_cift(gt_kutu[g].expand(len(i), 4), tahmin[i]).clamp(0)
        u[g, i] = ug
        t[g, i] = skor[i, gt_sinif[g]] ** alpha * ug ** beta
    # 3) her gt için en büyük k metrik
    poz = torch.zeros(G, A, dtype=torch.bool)
    for g in range(G):
        poz[g, torch.topk(t[g], topk).indices] = True
    poz &= icinde
    # 4) birden çok gt'ye atanan nokta en büyük IoU'lu gt'de kalır
    coklu = poz.sum(0) > 1
    en_iyi = u.argmax(0)
    for a in coklu.nonzero().squeeze(1).tolist():
        poz[:, a] = False
        poz[en_iyi[a], a] = True
    # 5) yumuşak hedef: t_hat = t * max(u) / max(t), gt başına
    tp, up = t * poz, u * poz
    t_hat = tp * up.amax(1, keepdim=True) / (tp.amax(1, keepdim=True) + eps)
    fg = poz.any(0)
    gidx = poz.to(torch.int64).argmax(0)
    hedef = torch.zeros(A, skor.shape[1], dtype=skor.dtype)
    hedef[fg, gt_sinif[gidx[fg]]] = t_hat.amax(0)[fg]
    return fg, gidx, hedef, t, u
```

#### Dağılım odak kaybı

```
def dfl_kayip(logit, y):
    """GFL'deki DFL: y_i <= y < y_{i+1} için -( (y_{i+1}-y) ln S_i + (y-y_i) ln S_{i+1} )."""
    R = logit.shape[-1]
    y = y.clamp(0, R - 1 - 0.01)
    i = y.floor().long()
    wl = (i + 1) - y
    wr = y - i
    logp = F.log_softmax(logit, -1)
    return -(wl * logp.gather(-1, i[..., None])[..., 0] + wr * logp.gather(-1, (i + 1)[..., None])[..., 0])
```

#### Newton-Schulz dikgenleştirmesi

```
def ns_dikgen(G, adim=5, eps=1e-7):
    """Newton-Schulz beşinci derece yineleme (Muon katsayıları), float32."""
    X = G / (G.norm() + eps)
    tr = G.shape[0] > G.shape[1]
    if tr:
        X = X.T
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(adim):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X
```

#### Dilimli çıkarım

```
def dilim_baslangic(n, T, adim):
    if n <= T:
        return [0]
    s = list(range(0, n - T + 1, adim))
    if s[-1] != n - T:
        s.append(n - T)
    return s


def birlestir_ios(kutu, skor, sinif, esik=0.5):
    """Sınıf bazlı açgözlü bastırma, ölçü IOS = kesişim / küçük kutunun alanı.
    Büyük nesnenin karoda kesilmiş parçası, tam kutunun içinde kaldığı için IOS'u yüksektir ve silinir."""
    sira = torch.argsort(skor, descending=True, stable=True)
    k, c = kutu[sira], sinif[sira]
    alan = (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])
    lt = torch.maximum(k[:, None, :2], k[None, :, :2])
    rb = torch.minimum(k[:, None, 2:], k[None, :, 2:])
    ic = (rb - lt).clamp(min=0).prod(-1)
    ios = ic / torch.minimum(alan[:, None], alan[None]).clamp(min=1e-9)
    bastir = ((ios > esik) & (c[:, None] == c[None])).numpy()
    silindi = np.zeros(len(k), dtype=bool)
    tut = []
    for i in range(len(k)):
        if silindi[i]:
            continue
        tut.append(i)
        silindi |= bastir[i]
    return sira[torch.tensor(tut, dtype=torch.long)][:300]
```

Gerçek çıktı (bu makinede çalıştırıldı; `asama-5/kod/cikti/0016_cikti.txt` dosyasından birebir, bölüm bölüm). Okuma notları her bloğun altındadır.

#### Çıktı 1-2: odak kaybı ve dengesizlik

```
torch 2.15.0+cu132, torchvision 0.29.2+cu132, ultralytics 8.4.223, cihaz cuda

=== 1. Odak kaybı ===
örnek          x      p_t        CE       (1-p_t)^2  alpha_t  FL
A kolay poz.    2.0  0.880797  0.126928  0.014209   0.25    0.000451
B zor poz.     -1.0  0.268941  1.313262  0.534447   0.25    0.175467
C kolay neg.   -4.0  0.982014  0.018150  0.000324   0.75    0.000004
D zor neg.      1.0  0.268941  1.313262  0.534447   0.75    0.526401
toplam CE 2.771601, toplam FL 0.702324
torchvision.ops.sigmoid_focal_loss ile en büyük fark 8.13e-19 (eşik 1e-12): GEÇTİ
türev (10): [-0.001218, -0.192059, 1.3e-05, 0.576176]
autograd   : [-0.001218, -0.192059, 1.3e-05, 0.576176]
türev farkı 1.11e-16 (eşik 1e-12): GEÇTİ
10 000 rastgele logit: kayıp farkı 1.17e-09, türev farkı 1.17e-09
CE / FL oranı = 1/(1-p_t)^2 (alpha'sız):
  p_t = 0.5  :      4.0
  p_t = 0.9  :    100.0
  p_t = 0.968:    976.6
  p_t = 0.99 :  10000.0

=== 2. Dengesizlik ve önsel sapma ===
pi = 0.01: b = -ln((1-pi)/pi) = -4.595120, sigma(b) = 0.010000
başlangıç (bütün logitler = b), kayıp pozitif sayısına bölünür:
kayıp  sapma      toplam/100   negatif payı
CE     b = 0       693.1472   0.9990
CE     b = önsel     14.6455   0.6856
FL     b = 0       129.8785   0.9997
FL     b = önsel      1.1291   0.0007
eğitim ortası: pozitif x ~ N(0, 1,5), negatif x ~ N(-5, 1,5); kolay negatif (p_t > 0,9) sayısı 96797
  CE        kolay negatif payı 0.6427, pozitif payı 0.0476
  CE alpha  kolay negatif payı 0.6638, pozitif payı 0.0164
  FL        kolay negatif payı 0.0392, pozitif payı 0.2735
Ultralytics bias_init: b = ln(5 / nc / (640/s)^2), nc = 80
  adım  8: hücre  6400, b = -11.5366, sigma(b) = 9.766e-06
  adım 16: hücre  1600, b = -10.1503, sigma(b) = 3.906e-05
  adım 32: hücre   400, b = -8.7641, sigma(b) = 1.562e-04
```

Okuma. Elle örnekteki sayılar aynıdır (Adım 1-2). Sıfırdan işlev `sigmoid_focal_loss`'tan 8,13·10⁻¹⁹ farklıdır; türev (10) autograd'dan 1,11·10⁻¹⁶. 10 000 rastgele logitte (ölçek 6) fark 1,17·10⁻⁹: formül *σ*'nın taşmasına karşı `softplus` ile yazıldığı için sınır değerlerde de tutar. *b* önsel iken FL'nin başlangıç kaybı 129,88 → 1,13; CE'de 693,1 → 14,6. Önsel olmadan negatifler kaybın %99,9'unu verir. Eğitim ortasında CE'nin kaybının %64'ü kolay negatiflerden gelir; FL'de %3,9. Ultralytics başlangıç sapması −11,54… − 8,76 arasındadır (*π* ≈ 10⁻⁵…10⁻⁴): COCO'nun gerçek yoğunluğuna uyar.

#### Çıktı 3: FCOS

```
=== 3. FCOS hedef ataması ===
nokta sayısı: [1600, 400, 100] toplam 2100
P3 nokta (108, 220): atanan gt B, ltrb [8.0, 20.0, 42.0, 30.0], merkezlilik 0.356348
    A: l,t,r,b = 68,160,12,40  min 12  max 160
    B: l,t,r,b = 8,20,42,30  min 8  max 42
    C: l,t,r,b = 18,30,52,20  min 18  max 52
P4 nokta (104, 216): atanan gt -, ltrb -, merkezlilik 0.000000
    A: l,t,r,b = 64,156,16,44  min 16  max 156
    B: l,t,r,b = 4,16,46,34  min 4  max 46
    C: l,t,r,b = 14,26,56,24  min 14  max 56
P5 nokta (112, 240): atanan gt A, ltrb [72.0, 180.0, 8.0, 20.0], merkezlilik 0.111111
    A: l,t,r,b = 72,180,8,20  min 8  max 180
    B: l,t,r,b = 12,40,38,10  min 10  max 40
    C: l,t,r,b = 22,50,48,0  min 0  max 50
gt A pozitif nokta sayısı P3/P4/P5: [0, 16, 12]
gt B pozitif nokta sayısı P3/P4/P5: [36, 0, 0]
gt C pozitif nokta sayısı P3/P4/P5: [12, 0, 0]
döngü ile vektör sürüm aynı: GEÇTİ
12 rastgele kutu: pozitif 266, döngü = vektör: GEÇTİ
gidiş-dönüş (ltrb -> kutu) en büyük hata 0.0e+00 (eşik 1e-9): GEÇTİ
```

Okuma. Üç nokta Adım 3'teki gibi. P4 noktası arka plandır (merkezlilik 0). Vektör ve döngü sürümü, ayrıca 12 rastgele kutuda (pozitif 266) aynı sonucu verir; gidiş-dönüş hatası tam 0. Pozitif sayıları: A (P3/P4/P5) 0/16/12; B 36/0/0; C 12/0/0.

#### Çıktı 4: ATSS ve TAL

```
=== 4. Etiket atama: IoU eşiği, ATSS, TAL ===
ATSS elle: ortalama 0.310000, std (n-1) 0.221923, eşik 0.531923; std (n) 0.198494, eşik 0.508494
ATSS gt A: 27 aday, IoU ortalama 0.3154, std 0.1066, eşik 0.4220; pozitif 9 (P3/P4/P5: [0, 9, 0])
  seviye başına en büyük aday IoU: [0.256, 0.4624, 0.2441]
IoU >= 0,5 kuralı (RetinaNet): pozitif 0, yok sayılan [0,4; 0,5) 24
TAL: 84 nokta, 3 gt, topk 10, alpha 0,5, beta 6; pozitif sayısı (gt başına) [10, 10, 2]
Ultralytics TaskAlignedAssigner ile: pozitif maske ve gt indeksi aynı True, yumuşak hedef farkı 0.00e+00 (eşik 1e-9): GEÇTİ
gt 0'ın pozitifleri: s, u, t, hedef
  nokta (36, 12): s 0.9973  u 0.5887  t 0.041583  hedef 0.588734
  nokta (24, 24): s 0.9415  u 0.4899  t 0.013411  hedef 0.189874
  nokta (8, 24): s 0.5495  u 0.5120  t 0.013351  hedef 0.189025
  nokta (20, 20): s 0.4067  u 0.5195  t 0.012538  hedef 0.177513
  gt 0: max u 0.5887, max t 0.041583
```

Okuma. Sabit IoU ≥ 0,5 kuralı 80×200'lük kutuda hiç pozitif vermez ve 24 çapayı yok sayar; ATSS aynı kutuda 9 pozitif bulur. TAL sıfırdan, Ultralytics `TaskAlignedAssigner` ile pozitif maskede, gerçek kutu indeksinde ve yumuşak hedefte birebir aynıdır (fark 0). En iyi noktanın hedefi max *u* = 0,5887'dir.

#### Çıktı 5: DFL

```
=== 5. Dağılım odak kaybı (DFL) ===
S = [0.087144, 0.643914, 0.236883, 0.032059]  E[y] = 1.213856
DFL(y = 1,3) = 0.740190
en iyi dağılım S = (0; 0,7; 0,3; 0): kayıp 0.610864, E[y] = 1.300000
Ultralytics DFLoss ile fark 0.00e+00 (eşik 1e-6): GEÇTİ
beklenen değer ile Ultralytics DFL katmanı farkı 1.91e-06
```

Okuma. Elle örnek (Adım 6) kodla aynı: 0,740190 ve 0,610864. 64×4 rastgele kenarda sıfırdan DFL, Ultralytics `DFLoss`'tan 0 farklıdır; beklenen değer işlevi `DFL` katmanından 1,9·10⁻⁶ farklıdır (float32 yuvarlaması).

#### Çıktı 6: YOLO26 boyutları

```
=== 6. YOLO26 boyutları ===
boy  derinlik genişlik  param (iki başlık)  param (bire-bir, kaynaşık)  GFLOPs (640, kaynaşık)
n    0.50     0.25         2.572 M             2.409 M                   5.5
s    0.50     0.50        10.010 M             9.496 M                  20.9
m    0.50     1.00        21.896 M            20.411 M                  68.4
l    1.00     1.00        26.300 M            24.807 M                  86.8
x    1.00     1.50        58.993 M            55.726 M                 194.4
yolo26n.pt başlığı: Detect, nc 80, reg_max 1, adımlar [8.0, 16.0, 32.0], bire-bir dal var: True
kutu dalı son katman çıkış kanalı 4 (= 4 x reg_max), sınıf dalı 80
```

Okuma. İki başlık eğitimde (bire-çok + bire-bir) parametreyi çoğaltır: n için 2,572 M; çıkarımda kaynaşık bire-bir dal 2,409 M. İşlem 5,5'ten 194,4 GFLOPs'a çıkar (x). `yolo26n.pt` başlığında `reg_max` 1: kutu dalı 4 kanal; bire-bir dal var.

#### Çıktı 7: MuSGD

```
=== 7. MuSGD: Newton-Schulz dikgenleştirmesi ===
G tekil değerleri: en büyük 8.4814, en küçük 0.005521, koşul sayısı 1536
sıfırdan (float32)      : tekil değerler [0.197, 1.201], ||X - U V^T|| / ||U V^T|| = 0.313
Ultralytics (bfloat16)  : tekil değerler [0.197, 1.201], ||X - U V^T|| / ||U V^T|| = 0.312
iyi koşullu G (randn, koşul 4.8): tekil değerler [0.682, 1.056]
iki sürümün en büyük farkı 0.011 (bfloat16 yuvarlaması)
ölçek: sqrt(max(1, satır/sütun)) = 1.4142135623730951
```

Okuma. Kötü koşullu gradyan (koşul sayısı 1536) beş adımda tam dikgen olmaz: tekil değerler [0,197; 1,201], göreli sapma 0,313. İyi koşullu *G*'de [0,682; 1,056]. Newton-Schulz küçük tekil değeri en çok 3,4445⁵ ≈ 485 katlar; 0,0055/8,48 ≈ 6,5·10⁻⁴ başlangıç değeri bu yüzden 1'e ulaşamaz. Ultralytics sürümü (bfloat16) sıfırdan sürümden 0,011 farklıdır.

#### Çıktı 8: COCO 500 görüntüde bire-bir ve bire-çok

```
=== 8. YOLO26n ön eğitimli, COCO val2017 ilk 500 görüntü ===
500 görüntü, 3541 kutu (37 kalabalık), 80 sınıf
-- bire-bir (nms=False): 72412 tespit
   kendi değerlendirici            AP 0.4413  AP50 0.6028  AP75 0.4776  APs 0.2248  APm 0.5048  APl 0.6103
   pycocotools                     AP 0.4413  AP50 0.6028  AP75 0.4776  APs 0.2248  APm 0.5048  APl 0.6103
   en büyük fark 0.00e+00 (eşik 1e-9): GEÇTİ; süre kendi 2.4 s, pycocotools 4.3 s
-- bire-çok + NMS (iou 0,7): 58512 tespit
   kendi değerlendirici            AP 0.4417  AP50 0.6047  AP75 0.4808  APs 0.2163  APm 0.4970  APl 0.6157
   pycocotools                     AP 0.4417  AP50 0.6047  AP75 0.4808  APs 0.2163  APm 0.4970  APl 0.6157
   en büyük fark 0.00e+00 (eşik 1e-9): GEÇTİ; süre kendi 3.3 s, pycocotools 4.1 s
gecikme (ms / görüntü, batch 1, 640; conf 0,25; ortanca):
  bire-bir (nms=False)         ön 0.81  ağ 12.50  son 0.68  toplam 13.99; tekrar çifti / görüntü 0.268
  bire-çok + NMS (iou 0,7)     ön 0.83  ağ 13.51  son 2.08  toplam 16.42; tekrar çifti / görüntü 0.128
  bire-çok, NMS yok (iou 1,0)  ön 0.84  ağ 12.41  son 1.94  toplam 15.18; tekrar çifti / görüntü 140.678
Ultralytics val, bire-bir (nms=False): mAP50-95 0.4362, mAP50 0.6002
Ultralytics val, bire-çok + NMS: mAP50-95 0.4437, mAP50 0.6107
```

Okuma. İki başlık eşit doğrulukta: AP 0,4413 ve 0,4417. Kendi değerlendirici `pycocotools` ile bütün 6 sayıda birebir aynı (iki durumda da fark 0). Gecikmede fark son işlemdedir: 0,68 ms karşı 2,08 ms. Yinelenen çift sayısı bire-bir başlıkta 0,268, NMS'li 0,128 (NMS iou 0,7 yalnız 0,7'yi aşanları siler; 0,6-0,7 arasındakiler kalır), NMS'siz bire-çok 140,7. Ultralytics'in kendi `val` mAP'si 0,4362 ve 0,4437; COCOeval'den bire-bir başlıkta 0,005 küçük, bire-çok + NMS'te 0,002 büyüktür. Sebep bu derste ayrıştırılmadı; raporlarda AP'nin hangi araçla hesaplandığını yaz.

#### Çıktı 9: ince ayar

```
=== 9. İnce ayar: YOLO26n, coco128, 20 epoch ===
eğitim süresi 84 s, tepe GPU belleği 2.61 GiB
epoch  1: box 1.4075  cls 1.7610  l1 0.0094
epoch 20: box 1.4498  cls 1.3616  l1 0.0099
eniyileyici: AdamW | lr0 (otomatik seçim sonrası) 0.000119
mozaik örneği: cikti/0016_mozaik.png
Ultralytics val (bire-bir) mAP50-95: önce 0.4362, sonra 0.3960; mAP50: önce 0.6002, sonra 0.5576
ince ayar sonrası, kendi           AP 0.4165  AP50 0.5794  AP75 0.4490  APs 0.2275  APm 0.4775  APl 0.5562
ince ayar sonrası, pycocotools     AP 0.4165  AP50 0.5794  AP75 0.4490  APs 0.2275  APm 0.4775  APl 0.5562
kendi - pycocotools en büyük fark 0.00e+00 (eşik 1e-9): GEÇTİ
Ultralytics val - pycocotools (AP): -0.0205
```

Okuma. 128 görüntüde 20 epoch, 84 saniye, 2,61 GiB. Sınıf kaybı 1,76'dan 1,36'ya iner; ama COCO val'de mAP 0,4362 → 0,3960 düşer: önceden COCO'nun tamamında eğitilmiş model 128 görüntüye uyarken daha genel bilgiyi unutur. Eniyileyici AdamW: Toplam yineleme sayısı (128 görüntü, 20 epoch) 10000'in çok altındadır; `auto` bu yüzden MuSGD seçmez, AdamW seçer ve öğrenme oranını (`lr0` 0,000119) kendisi belirler. Kendi değerlendirici ve `pycocotools` yine birebir aynı; Ultralytics `val` bu sefer AP'yi 0,0205 düşük gösterir (neden bu derste ayrıştırılmadı). İnce ayarın doğru kullanımı: kendi alanında (başka sınıflar, başka görünüm) yeterli veriyle; COCO'da COCO ile ince ayar yalnız boru hattını sınar. Mozaik örneği `cikti/0016_mozaik.png`.

#### Çıktı 10: dilimli çıkarım

```
=== 10. Dilimli çıkarım (SAHI), karo 320, örtüşme 0,2 ===
tam görüntü (640)                  AP 0.4413  AP50 0.6028  AP75 0.4776  APs 0.2248  APm 0.5048  APl 0.6103
tam + karolar, NMS (IoU 0,5)       AP 0.3406  AP50 0.5235  AP75 0.3430  APs 0.2749  APm 0.4249  APl 0.4017
tam + karolar, NMS (IOS 0,5)       AP 0.3270  AP50 0.5084  AP75 0.3322  APs 0.2720  APm 0.4101  APl 0.3690
SAHI (IOS) kendi - pycocotools en büyük fark 0.00e+00
görüntü başına karo sayısı ortalama 5.78; gecikme ortanca: tam 16.3 ms, karolar 33.2 ms + IOS birleştirme 10.6 ms (toplam 2.9 kat)
şekil: COCO 31296, küçük gt 32; skor > 0,3 kutu: tam 23, SAHI 35

tepe GPU belleği (süreç) 2.61 GiB
toplam süre 256 s
```

Okuma. COCO'da dilimli çıkarım toplam AP'yi düşürür: tam görüntü 0,4413; tam + karolar (IoU) 0,3406; (IOS) 0,3270. Küçük nesnede APₛ 0,2248 → 0,2720 artar (+0,047); büyük nesnede APₗ 0,6103 → 0,3690 çöker. Sebep: COCO görüntüleri zaten 640 civarındadır; 320'lik karo büyük nesneyi keser ve parçalar yanlış pozitif olur. Dilim yalnız model girdisinden çok büyük görüntülerde (dron, uydu, 4000×3000) anlamlıdır. Gecikme: 16,3 ms yerine tam görüntü + karolar tek batch'te 33,2 ms ve IOS birleştirme 10,6 ms. Ortancaların toplamı 43,8 ms (2,7 kat); kodun yazdığı 2,9 kat, görüntü başına toplamın ortancasıdır; IOS birleştirmenin kendisi Python döngüsüyle 10,6 ms ek yük.

![Tam görüntü ve dilimli çıkarım sonuçları, en çok küçük nesneli COCO görüntüsü](gorsel/k3-sek-05.png)

*Şekil 5. Aynı görüntüde tam çıkarım (solda) ve dilimli çıkarım (sağda; turkuaz kesik çizgiler karolar). Skor eşiği 0,3: tam görüntüde 23 kutu, dilimli çıkarımda 35 kutu; fazla kutuların bir bölümü küçük nesne, bir bölümü kesilmiş parçadır. Kod 10. bölüm üretti.*

![Ultralytics mozaik artırması: dört görüntü ve kutuları](gorsel/k3-sek-06.png)

*Şekil 6. Ultralytics eğitim mozaiği (coco128, ilk batch). Her kare dört görüntünün birleşimidir; kutular görüntüyle taşınmış ve kenarda kesilmiştir. Kod 9. bölüm üretti.*

### Sık yapılan hatalar

**Hata 1: Önsel sapmayı unutmak.** Belirti: eğitimin ilk adımında kayıp yüzlerce ya da binlerce; kayıp önce çok düşer, sonra tespit hiç çıkmaz ya da `nan`. Neden: *b* = 0 ile her konum 0,5 verir; 100 bin konumun kaybı baskındır. Kodda FL'nin başlangıç kaybı *b* = 0 için 129,88, önsel için 1,13; CE'de 693,1 karşı 14,6. Düzeltme: sınıf dalı son katmanının sapmasını −ln((1 − *π*)/*π*) ile ilklendir (RetinaNet *π* = 0,01; Ultralytics `ln(5/n_c/(640/s)^2)`). Kendi başlığını yazıyorsan bu satırı unutma; kütüphane başlıkları yapar.

**Hata 2: Odak kaybını yanlış normalleştirmek.** Belirti: kayıp ölçeği görüntü başına çapa sayısına göre oynar; öğrenme oranı bir veri kümesinde işe yarar, diğerinde patlar. Neden: RetinaNet kaybı bütün çapalar üzerinde toplar ve *pozitif* (gerçek kutuya atanmış) çapa sayısına böler (§4.1). Toplam çapa sayısına bölmek kaybı ∼ 10⁻³ küçültür. Kodun 2. bölümü de "kayıp pozitif sayısına bölünür" kuralıyla yazılmıştır. Düzeltme: `reduction="sum"` al ve `max(1, pozitif sayısı)`'na böl; pozitifsiz görüntüde sıfıra bölme olmasın.

**Hata 3: Ölçek aralığını ve belirsizlik kuralını atlamak.** Belirti: büyük nesne üç seviyeden de pozitif alır; küçük nesnenin noktaları büyük nesneye gider; küçük nesnede geri çağırma düşer. Neden: FCOS'ta seviye başına aralık (*m*ₖ₋₁, *m*ₖ) ve "en küçük alan" kuralı olmazsa çakışan kutularda büyük kutu küçüğün noktalarını alır. Kodda P4 (104, 216) noktası nesne içinde olduğu halde arka plandır; B ile C'nin 30 ortak noktası B'ye gider (C 42 değil 12 nokta alır). Düzeltme: iki kuralı da yaz ve döngü sürümüyle vektör sürümünü rastgele kutularda karşılaştır (kod 3. bölüm).

**Hata 4: TAL'de metriği ya da çakışmayı yanlış kurmak.** Belirti: sınıf skoru yüksek ama kutusu kötü tahminler (skor ile IoU ilişkisiz); AP değişmeden AP50 yükselir. Neden: (i) *u* negatif olabilir (CIoU) ve *u*⁶ çift kuvvet pozitif yapar; negatifi sıfıra kırp. (ii) Bir nokta iki gerçek kutuya pozitifse en büyük IoU'lu olana bırakılmazsa aynı çıktı iki hedefe çekilir. (iii) Yumuşak hedefi *t̂* = *t* max *u*/max *t* ile normalize etmeden sınıf hedefi hep 1 olur ve skor IoU'ya kalibre olmaz. Düzeltme: Ultralytics `TaskAlignedAssigner` ile aynı veriyi karşılaştır; kodda pozitif maske, indeks ve hedef birebir aynı.

**Hata 5: NMS'li ve NMS'siz başlığı karıştırmak.** Belirti: bire-bir (NMS'siz) modeli `nms=True` ile çalıştırınca küçük ama gereksiz gecikme, yanlış eşikle hafif AP kaybı; bire-çok modeli NMS'siz çalıştırınca görüntü başına yüzlerce yinelenen kutu. Kodda bire-çok başlık NMS'siz 140,7 yinelenen çift verir; bire-bir 0,268. Neden: bire-çok eğitim her nesneye *k* pozitif verir; yalnız bire-bir eğitim yinelemeyi bastırmayı öğrenir. Düzeltme: modelin hangi başlıkla eğitildiğini bil (`one2one` dalı, `end2end` bayrağı) ve çıktının biçimini (≤ 300 tespit) kontrol et.

**Hata 6: Dilimli çıkarımı her görüntüde ve yanlış birleştirmeyle kullanmak.** Belirti: dilim ekleyince büyük nesnede AP çöker; gecikme 3 kat. Kodda tam görüntü AP = 0,4413; tam + karolar 0,3406 (IoU) ve 0,3270 (IOS); APₗ 0,6103 → 0,3690. Neden: karo boyu *T* = 320 640×480 görüntüde nesnenin büyük kısmını keser; kesik parçalar yeni kutu üretir. APₛ ise 0,2248 → 0,2720 artar. Düzeltme: dilimi yalnız görüntü model girdisinden çok büyükse ve nesne küçükse aç; tam görüntü geçişini ekle ve büyük nesneyi tam geçişten al; karo boyunu en büyük nesneden büyük seç; birleştirmeyi ölçerek karşılaştır (IoU ya da IOS).

**Hata 7: Ön eğitimli modeli aynı veride küçük sette ince ayarlamak.** Belirti: eğitim kaybı düşer, doğrulama mAP'si düşer. Kodda 20 epoch coco128 ince ayarı mAP50-95'i 0,4362'den 0,3960'a indirdi. Neden: model COCO'nun tamamında eğitildi; 128 görüntüye uyarken genel bilgiyi unutuyor. Düzeltme: ince ayar yalnız alan değişince (yeni sınıf, yeni görünüm); düşük öğrenme oranı, dondurulmuş omurga ve yeterli veri; her zaman ayrı bir doğrulama kümesinde eski ve yeni sınıflarda ölç.

**Hata 8: Farklı araçların AP'sini kıyaslamak.** Belirti: aynı model Ultralytics `val`'de 0,4362, `pycocotools`'ta 0,4413; ince ayarlıda fark 0,0205. Neden: araçlar eşleme, güven eşiği, `maxDets` ve yuvarlama ayrıntılarında ayrılır (bu derste fark ayrıştırılmadı). Düzeltme: karşılaştırmada hep aynı değerlendiriciyi (bu derste kendi değerlendirici = `pycocotools`) ve aynı `conf` / `max_det` ayarını kullan.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Odak kaybında (*γ* = 2, *α*'sız) *p*ₜ = 0,9 olan kolay bir örneğin kaybı CE'ye göre kaç kat küçülür? Aynı örnekte türev CE'ye göre yaklaşık kaç kat küçülür?

a) Kayıp 10 kat, türev 10 kat

b) Kayıp 4 kat, türev 4 kat

c) Kayıp 100 kat, türev yaklaşık 34 kat

d) Kayıp 100 kat, türev 100 kat

**Soru 2.** Bir dedektörde nesne olasılığı için *π* = 0,001 önsel isteniyor. Sınıf dalı son katmanının sapması *b* başlangıçta kaç olmalı?

a) −ln 999 = −6,907

b) +ln 999 = +6,907

c) −ln 99 = −4,595

d) ln 0,001·0,5 = −3,454

**Soru 3.** FCOS'ta bir nokta gerçek kutuya (*l*, *t*, *r*, *b*) = (8, 20, 42, 30) uzaklıkta. Merkezlilik hedefi nedir?

a) 8/42 = 0,190

b) 20/30 = 0,667

c) 0,190·0,667 = 0,127

d) √(0,127) = 0,356

**Soru 4.** TAL'de (*α* = 0,5, *β* = 6) iki aday var: A için *s* = 0,9, *u* = 0,5; B için *s* = 0,4, *u* = 0,6. Hangisinin hizalama metriği büyüktür?

a) A: skoru çok yüksek olduğu için

b) B: `t_B = 0,0295`, `t_A = 0,0148`; IoU altıncı kuvvetle çarpar

c) Eşit: *α* ve *β* birbirini götürür

d) A: `s^(0,5) = 0,949` ≥ 0,632 olduğundan

**Soru 5.** YOLO26'nın çıkarımda NMS'siz çalışabilmesinin asıl nedeni nedir?

a) Başlık çıktıda her nesne için tek kutu üreten bir geometrik kısıtla kısıtlanmıştır

b) Skor eşiği çok yüksek tutulur, yinelenen kutular bu yüzden görünmez

c) Bire-bir başlık eğitimde her nesneye tek pozitif atar; komşu konumlar negatif olarak öğrenildiği için yineleme oluşmaz

d) Ağ √*w*, √*h* tahmin ettiği için kutular örtüşmez

### Kendin yap

1. **Odak kaybı, elle.** (a) *y* = 1, *x* = 0,5 için *p*ₜ, CE ve FL (*α* = 0,25, *γ* = 2) nedir? (b) *y* = 0, *x* = 3 (model yanlışlıkla "nesne" diyor) için aynıları hesapla. (c) *p*ₜ = 0,99 olan bir negatifin CE'si ile FL'sinin (*α*ₜ = 0,75) oranı nedir? 100 000 böyle negatifin toplam FL'sini bir pozitifin (*p*ₜ = 0,01, *α*ₜ = 0,25) FL'siyle kıyasla. **Cevap:**  (a) *p*ₜ = *σ*(0,5) = 0,622459; CE = 0,474077; (1 − *p*ₜ)² = 0,377541² = 0,142537; FL = 0,25·0,142537·0,474077 = 0,016893. (b) *x*ₜ = −3; *p*ₜ = *σ*(−3) = 0,047426; CE = 3,048587; (1 − *p*ₜ)² = 0,952574² = 0,907396; FL = 0,75·0,907396·3,048587 = 2,074710. Yanlış sınıflanan negatif cezasız kalmaz: FL CE'nin %68'i (0,75·0,9074). (c) CE = −ln 0,99 = 0,010050; FL = 0,75·0,01²·0,010050 = 7,54·10⁻⁷. Oran 0,010050/7,54·10⁻⁷ = 13 333 (= 1/(0,75·10⁻⁴)). 100 000 negatif: toplam FL 0,0754. Pozitif: 0,25·0,99²·4,605 = 1,1284. Kolay negatiflerin toplamı tek pozitifin %6,7'si; CE'de aynı negatiflerin toplamı 1005 olurdu: tek pozitifin CE'sinin (4,605) 218 katı.
2. **FCOS ataması, elle.** Adım 3'teki B ve C kutularıyla P3'te (116, 228) noktası: (a) hangi kutuya gider? ltrb nedir? (b) merkezlilik nedir? (c) P3 aralığı (0, 40] olsaydı B'nin P3 pozitif sayısı kaç olurdu? **Cevap:**  (a) B: (16, 28, 34, 22), en büyük 34, alan 2500. C: (26, 38, 44, 12), en büyük 44, alan 3500. İkisi de (0, 64] içinde; küçük alan B'de: atama B, ltrb (16, 28, 34, 22). (b) √((16/34)(22/28)) = √(0,470588·0,785714) = √(0,369748) = 0,608069. (c) Koşul max(*l*, *t*, *r*, *b*) ≤ 40. *x* için: 108 (*r* = 42) elenir; 116, 124, 132, 140 (*l* = 40) kalır; 148 (*l* = 48) elenir: 4 değer. *y* için aynı: 4. 4·4 = 16 (kodla sınandı). Pozitif 36'dan 16'ya düşer; 20 nokta B'den çıkar ve C'nin geçerli noktasıysa C'ye geçer, değilse arka plan olur.
3. **Dilimli çıkarım ve maliyet.** 1920×1080 bir görüntüde 20 piksellik nesne arıyorsun. Model girdisi 640. (a) Doğrudan 640'a küçültünce nesne kaç piksel olur? (b) *T* = 640, *o* = 0,2 ile karo başlangıçlarını ve toplam geçiş sayısını bul. (c) Karolar 640'a eşlenirse nesne kaç piksel olur? (d) Tam görüntü geçişi 14 ms ise tek tek çalışan karolarla gecikme üst sınırı nedir? **Cevap:**  (a) Ölçek 640/1920 = 1/3: 20/3 = 6,7 piksel. Çoğu dedektörün adım 8'lik seviyesi için çok küçük. (b) *d* = ⌊640·0,8⌋ = 512. *x*: 0, 512, 1024 (≤ 1920 − 640 = 1280); son 1024 ≠ 1280 ise 1280 eklenir: {0, 512, 1024, 1280}, 4 değer. *y*: 0 (sonraki 512 > 1080 − 640 = 440); son 0 ≠ 440 ise 440 eklenir: {0, 440}, 2 değer. *K* = 8 karo, toplam 9 geçiş (kodla sınandı). (c) Karo 640, girdi 640: ölçek 1; nesne 20 piksel kalır: 3 kat büyük görünür. (d) Üst sınır 9·14 = 126 ms (karolar sıralı) + birleştirme. Batch içinde çalıştırılırsa GPU doluluğuna göre daha azdır; kodda 7 geçiş için ortanca 2,9 kat (7 kat değil). Karşılığında APₛ artar ama büyük nesneler karoda kesilir (Hata 6).

**Medium yazısı fikri.** Başlık: "Tek aşamalı tespitin üç sorunu ve üç çözümü: dengesizlik, atama, NMS." Üç şekil: (1) Şekil 3'teki odak kaybı eğrileri ve "CE'de kaybın %64'ü kolay negatiflerden, FL'de %3,9"; (2) Şekil 4'teki FCOS ataması ve P4 noktasının arka plana düşmesi; (3) "bire-bir 0,268, bire-çok NMS'siz 140,7 yinelenen çift" tablosu ve "AP aynı, gecikme 14,0 ms karşı 16,4 ms". Son paragraf: "SAHI COCO'da neden AP düşürdü?"

## Konu 4: Sınıf dengesizliği ve uzun kuyruklu veri

### Önce hatırla

Ön koşul: [Ders 0016](0016-tek-asamali-tespit-yolo.html) (odak kaybı); [Aşama 2, Ders 0003](../../asama-2/lessons/0003-lojistik-regresyon-ve-glm.html) ve [0010](../../asama-2/lessons/0010-siniflandirma-metrikleri.html) (sınıf ağırlıkları, PR eğrisi). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Aşama 2, Ders 0003](../../asama-2/lessons/0003-lojistik-regresyon-ve-glm.html)): Lojistik regresyonda pozitif örneklere *w*₁, negatiflere *w*₀ ağırlık veriyorsun. Kestirilen log-odds ne kadar kayar? Bu kayma karar eşiğiyle nasıl ilişkilidir?

**Soru 2.** Soru 2 ([Aşama 2, Ders 0010](../../asama-2/lessons/0010-siniflandirma-metrikleri.html)): Makro ortalama ile mikro ortalama F1 arasındaki fark nedir? Sınıfların %90'ı tek sınıftaysa hangisi kuyruk sınıflarının kötü başarısını görür? ROC mu, PR eğrisi mi dengesizliğe duyarlıdır?

**Soru 3.** Soru 3 ([Ders 0016](0016-tek-asamali-tespit-yolo.html)): Odak kaybının formülünü yaz. *γ* = 2 iken *p*ₜ = 0,9 olan bir örneğin kaybı çapraz entropiye göre kaç kat küçülür? RetinaNet hangi *α*'yı kullanır?

### Neden gerekli

Gerçek veri dengeli değildir. Bir güvenlik kamerası günde 2,6 milyon kare üretir (30 kare/s). Bunların çoğunda yalnız boş koridor vardır. Kişi binlerce karede görünür; bisiklet yüzlerce karede; yere düşen biri belki bir kez, üç saniye boyunca. ImageNet, CIFAR ve COCO gibi ders kitabı veri setleri bu dengesizliği büyük ölçüde gizler. Kendi verini topladığında karşına çıkan ilk sorun budur.

Dengesiz veride düz çapraz entropiyle eğitilen ağ, çok örnekli sınıflara yaslanır. Sınıf dengeli kayıp makalesinin ifadesiyle, uzun kuyruklu veride eğitilen CNN'ler az temsil edilen sınıflarda kötü sonuç verir (CB §1). Bu dersin deneyinde aynı ResNet-32, dengesizlik oranı 100 olan CIFAR-10 alt kümesinde baş sınıflarda yüksek, kuyruk sınıflarında çok düşük doğruluk alır (kodun 5. bölümündeki tablo: 0,887 ve 0,234). Sorun "model kötü" değildir. Model, eğitim verisinin dağılımına göre doğru olanı öğrenmiştir. Ama sen dengeli bir hata istersin: nadir olayı kaçırmak, sık olayı kaçırmaktan daha az önemli değildir.

Mühendis için kazanç: bu ders sana dört ayrı düzeltme yeri verir. Veriye dokunursun (yeniden örnekleme, tekrar faktörü, kopyala-yapıştır). Kayba dokunursun (sınıf dengeli kayıp, odak kaybı, logit ayarlamalı kayıp). Eğitimden sonra dokunursun (çıkarımda logit ayarlama, cRT, sınıf başına eşik). Ölçüye dokunursun (makro ortalama, sınıf başına AP, nadir AP). Hangisinin ucuz, hangisinin etkili olduğunu aynı deneyde sayılarla görürsün. En ucuz olan, eğitilmiş modelin logitinden `ln π_y` çıkarmaktır: tek satır kod, yeniden eğitim yok.

### Sezgi

**Uzun kuyruk.** Sınıfları örnek sayısına göre büyükten küçüğe sırala. Sayı hızla düşer: birkaç sınıf verinin çoğunu alır, sınıfların çoğu birkaç örnekle kalır. Grafiğin sağında uzun, ince bir kuyruk oluşur (CB Şekil 1). Sol taraftaki birkaç sınıf baş (head), ortadakiler orta (medium), sağdakiler kuyruk (tail) sınıflarıdır. Sınır keyfidir; her çalışma kendi sınırını yazar. Bu derste CIFAR-10-LT'nin ilk üç sınıfı baş, sonraki dört sınıfı orta, son üç sınıfı kuyruktur (Şekil 1).

![CIFAR-10-LT sınıf başına örnek sayısı, logaritmik eksen, baş orta ve kuyruk grupları](gorsel/k4-sek-01.png)

*Şekil 1. Bu dersin CIFAR-10-LT kümesi: `n_c = ⌊5000·0,01^(c/9)⌋`, *c* = 0, …, 9. Eksen logaritmiktir; üstel profil logaritmik eksende düz bir merdiven olur. En büyük sınıf 5000, en küçük 50 örnek: dengesizlik oranı 100. Toplam 12 406 örnek. Mavi baş, yeşil orta, turuncu kuyruk grubudur.*

**Model neden başa yaslanır?** Ortalama kayıp her örneğe eşit oy verir. 5000 uçak örneği, 50 kamyon örneğinin yüz katı oy taşır. Emin olmadığı bir görüntüde "uçak" demek, ortalamada daha az hata yapar. Model bu bilgiyi iki yere yazar. Önsel logite girer; ama hangi parçaya yazıldığı sabit değildir. Öznitelik bilgi taşımıyorsa sapma `ln π_c`'yi öğrenir. Eğitilmiş ağda sapma önseli neredeyse hiç taşımaz (bu derste ölçülen eğim: 0,066); önsel logite genel olarak yayılır ve ağırlık vektörü sık sınıfta eğilimle daha büyük norm alır (ölçülen Spearman 0,697; tekdüze değil). Sonuç yine aynıdır: bütün logitler sık sınıf lehine kayar (Bölüm 2).

**Düzeltmenin dört yeri.** (1) Veriyi değiştir: kuyruk örneklerini daha sık göster. Bedeli: aynı 50 kamyonu her epoch onlarca kez görmek ezberi getirir. (2) Kaybı değiştir: kuyruk örneğinin hatasını daha pahalı yap ya da logite önseli ekleyerek ağın önseli öğrenmesine gerek bırakma. (3) Kararı değiştir: eğitilmiş modelin logitinden önseli çıkar ya da sınıf başına eşik seç. (4) Ölçüyü değiştir: genel doğruluk yerine her sınıfı eşit sayan ölçü kullan.

**Örnek sayısı yanıltır.** 50 kamyon görüntüsü 50 bağımsız bilgi değildir. Bazıları neredeyse aynıdır; artırma (kırpma, çevirme) her birinden zaten çok kopya üretir. Videoda bu daha belirgindir: düşme olayının 90 karesi tek bir olaydır. Sınıf dengeli kayıp bu gözlemi formüle döker: örnek sayısının yerine "etkin örnek sayısı" konur (Bölüm 5).

**Tespitte dengesizlik iki katlıdır.** Ders 0016'da odak kaybı ön plan ile arka plan arasındaki dengesizliği çözdü: bir görüntüde 100 bin çapa, birkaç nesne (odak kaybı §3, 1:1000 oranı). Bu ders ikinci katmanı ekler: ön plan sınıfları arasındaki dengesizlik. LVIS veri seti 1000'den çok sınıfla bu ikinci katmanı ölçmek için kuruldu; nadir sınıflar en çok 10 eğitim görüntüsünde geçer (Bölüm 10).

![Dengesizliğe karşı dört düzeltme yeri: veri, kayıp, karar ve ölçü](gorsel/k4-sek-02.png)

*Şekil 2. Dengesizliğe karşı dört düzeltme yeri. Veri ve kayıp düzeltmeleri modeli yeniden eğitir. Karar düzeltmeleri eğitilmiş modelin üstüne gelir: çıkarımda logit ayarlama tek satırdır, cRT yalnız son katmanı eğitir. Ölçü düzeltmesi modeli değiştirmez; yalnız neyi en iyilediğini dürüstçe gösterir.*

### Matematik: adım adım

**Gösterim.** *C* sınıf, *c* ∈ {0, …, *C* − 1}. Sınıf *c*'nin eğitim örnek sayısı `n_c`; toplam `N = Σ_c n_c`. Eğitim önseli (prior) `π_c = n_c/N`. Dengesizlik oranı (imbalance factor) `ρ = max_c n_c/min_c n_c` (CB §5.1). Örnek *i*'nin özniteliği *h*ᵢ (küresel ortalama havuzlamanın çıkışı), etiketi *y*ᵢ. Son katman `f_c (x) = w_c^T h + b_c`: logit. Softmax olasılığı `p_c (x)`. Kayıp *L*, tek örneğin kaybı ℓ. Bu derste üç simge Aşama 3 sözlüğünden farklı anlamda geçer; makalelerin simgesini korumak için: *β* sınıf dengeli kaybın parametresidir (momentum değil); *τ* logit ayarlamanın ölçeğidir (norm kırpma eşiği değil); `α_c` sınıf ağırlığıdır (Leaky ReLU eğimi değil). Logaritma doğaldır (ln).

#### 1. Uzun kuyruklu dağılım

![Türetme kartı: 1. Uzun kuyruklu dağılım](gorsel/k4-tur-01.png)

*Türetme kartı: Uzun kuyruklu dağılım (adımlar numaralı).*

#### 2. Dengesizliğin son katmana etkisi: sapma, logit kayması ve ağırlık normu

**Kayıp ve gradyan.** *L* = (1/*N*) Σᵢ ℓᵢ, `ℓ_i = −ln p_(y_i) (x_i)`, `p_c (x) = e^(f_c(x))/Σ_k e^(f_k(x))`. Softmax çapraz entropinin logite göre türevi `∂ℓ_i/∂f_c = p_ic − 1[y_i = c]` ([Aşama 3, Ders 0007](../../asama-3/lessons/0007-softmax-capraz-entropi-gradyani.html)). `f_c = w_c^T h + b_c` olduğu için zincir kuralı `∂f_c/∂b_c = 1` ve `∂f_c/∂w_c = h` verir.

![Türetme kartı: 2. Dengesizliğin son katmana etkisi: sapma, logit kayması ve ağırlık normu](gorsel/k4-tur-02.png)

*Türetme kartı: Dengesizliğin son katmana etkisi: sapma, logit kayması ve ağırlık normu (adımlar numaralı).*

#### 3. Yeniden örnekleme: sınıf dengeli, karekök, ilerlemeli

PML1 §10.3.8.2 denklem (10.97) bütün örnekleme ailesini tek formülle yazar. Bir örnek çekerken önce sınıf seçilir:

![Formül: p_c = \frac{n_c^{\,q}}{\sum_{k} n_k^{\,q}}, \qquad q \in [0, 1],](gorsel/k4-form-01.png)

sonra sınıfın içinden düzgün bir örnek seçilir. Tek bir örneğin seçilme olasılığı `p_c/n_c`'dir.

![Türetme kartı: 3. Yeniden örnekleme: sınıf dengeli, karekök, ilerlemeli](gorsel/k4-tur-03.png)

*Türetme kartı: Yeniden örnekleme: sınıf dengeli, karekök, ilerlemeli (adımlar numaralı).*

#### 4. Tespitte tekrar faktörü örneklemesi (RFS, LVIS)

Tespitte bir görüntüde birden çok sınıf vardır; "sınıf seç, sonra örnek seç" doğrudan işlemez. LVIS makalesi (Gupta, Dollár, Girshick 2019; indirilmedi, adla anılır) görüntü düzeyinde bir tekrar faktörü tanımlar.

![Türetme kartı: 4. Tespitte tekrar faktörü örneklemesi (RFS, LVIS)](gorsel/k4-tur-04.png)

*Türetme kartı: Tespitte tekrar faktörü örneklemesi (RFS, LVIS) (adımlar numaralı).*

#### 5. Etkin örnek sayısı ve sınıf dengeli kayıp

Bu bölüm CB §3-4'ü adım adım izler. Simge: makale bir sınıfın bütün olası verisinin hacmini *N* ile gösterir; bu ders *N*'yi toplam örnek için kullandığından hacme *V* der.

**Kurgu (CB §3.1).** Bir sınıfın öznitelik uzayındaki bütün olası verisi bir küme *S* oluştursun; hacmi *V* ≥ 1. Her örnek *S*'nin hacmi 1 olan bir alt kümesidir (örneğin artırmayla ulaşılabilen bütün yakın kopyaları). Örnekler rastgele çekilir ve *S*'yi örter. Tanım 1: etkin örnek sayısı (effective number of samples) *E*ₙ, *n* örneğin örttüğü beklenen hacimdir.

**Varsayımlar.** (V1) Kısmi örtüşme yoktur: yeni örnek ya bütünüyle önceki örneklerin örttüğü bölgenin içindedir (olasılık *p*) ya da bütünüyle dışındadır (olasılık 1 − *p*) (CB §3.1, Şekil 2). (V2) *p*, örtülmüş hacmin toplam hacme oranıdır: *p* = (örtülü hacim)/*V*. (V3) Bütün sınıflar aynı *V*'yi paylaşır (CB §4; sınıf başına `V_c` seçmek pratikte zordur).

**Önerme 1 (CB).** *β* = (*V* − 1)/*V* ise *E*ₙ = (1 − *β*ⁿ)/(1 − *β*).

![Türetme kartı: 5. Etkin örnek sayısı ve sınıf dengeli kayıp](gorsel/k4-tur-05.png)

*Türetme kartı: Etkin örnek sayısı ve sınıf dengeli kayıp (adımlar numaralı).*

![Rastgele örtme: hacmi V olan küme, önceki örneklerin örttüğü bölge ve yeni örneğin içeride ya da dışarıda kalması](gorsel/k4-sek-03.png)

*Şekil 3. Etkin örnek sayısının kurgusu (CB §3, Şekil 2'nin yeniden çizimi). Her örnek hacmi 1 olan bir bölgedir. Yeni örnek ya bütünüyle örtülü bölgededir (yeşil, yeni bilgi yok) ya da bütünüyle dışarıdadır (turuncu, hacim 1 artar). Örtülü hacim büyüdükçe yeni örneğin içeride kalma olasılığı artar; etkin sayı *V*'de doyar.*

**Sınıf dengeli kayıp (CB §4).**

![Türetme kartı: 5. Etkin örnek sayısı ve sınıf dengeli kayıp](gorsel/k4-tur-06.png)

*Türetme kartı: Etkin örnek sayısı ve sınıf dengeli kayıp (adımlar numaralı).*

#### 6. Odak kaybının bu çerçevedeki yeri

![Türetme kartı: 6. Odak kaybının bu çerçevedeki yeri](gorsel/k4-tur-07.png)

*Türetme kartı: Odak kaybının bu çerçevedeki yeri (adımlar numaralı).*

#### 7. Logit ayarlama: dengeli hatayı en küçükleyen kural

Logit ayarlama (logit adjustment) Menon ve ark. (2021, "Long-tail learning via logit adjustment") çalışmasının adıdır; makale indirilmedi, adla anılır. PML1 §10.3.8.2 yöntemi tek cümleyle anar; D2L §3.6.3 aynı düzeltmeyi etiket kayması (label shift) altında "Bayes logit ayarlaması" olarak verir. Türetmeyi burada tam yaparız.

**Varsayımlar.** (V1) Etiket kayması: sınıf koşullu dağılım *p*(*x* | *y*) eğitimde ve testte aynıdır; yalnız önsel değişir (D2L §3.6.3: `p_T (x | y) = p_S (x | y)`). (V2) Eğitim önseli `π_y > 0`, her sınıf için. (V3) Model ailesi yeterince zengindir: her *x* için logit vektörü serbestçe seçilebilir (nüfus düzeyinde, sonsuz veri).

**Dengeli hata.** Sınıflandırıcı *h*(*x*) ∈ {0, …, *C* − 1}. Dengeli hata (balanced error), sınıf başına hataların düz ortalamasıdır:

![Formül: \mathrm{BER}(h) = \frac1C\sum_{y} P\big(h(X) \ne y \,\big|\, Y = y\big).](gorsel/k4-form-02.png)

Standart hata `Σ_y π_yP(h(X) ≠ y | Y = y)`'dir; önselle ağırlıklıdır. Dengeli hata, test kümesi dengeli (`π′_y = 1/C`) olduğunda standart hataya eşittir. Dengeli test kümesindeki genel doğruluk, sınıf başına doğruluğun ortalaması olur.

**Önerme A.** Dengeli hatayı en küçükleyen kural `h*(x) = arg max_y p(x | y) = arg max_y[ln p(y | x) − ln π_y]`'dir.

![Türetme kartı: 7. Logit ayarlama: dengeli hatayı en küçükleyen kural](gorsel/k4-tur-08.png)

*Türetme kartı: Logit ayarlama: dengeli hatayı en küçükleyen kural (adımlar numaralı).*

**Çıkarımda logit ayarlama (post-hoc).** Model düz çapraz entropiyle eğitildi ve `f_y (x) ≈ ln p(y | x) + k(x)` (Bölüm 2, adım 3). Önerme A'ya göre karar:

![Formül: \hat y(x) = \arg\max_y\ \big[f_y(x) - \tau\ln\pi_y\big], \qquad \tau = 1 \text{ kuramsal değer}.](gorsel/k4-form-03.png)

*τ* bir hiperparametredir. Model sonsalı tam kestirmez (aşırı güvenli olabilir); *τ* doğrulama kümesinde seçilir. *τ* = 0 düz kuraldır.

**Önerme B (eğitimde logit ayarlama).** Kayıp `ℓ(f, y) = −ln(e^(f_y+τlnπ_y)/Σ_k e^(f_k+τlnπ_k))` olsun, *τ* = 1. (V3) altında nüfus riskini en küçükleyen *f*\* için `arg max_y f_y*(x)` dengeli hatayı en küçükler.

![Türetme kartı: 7. Logit ayarlama: dengeli hatayı en küçükleyen kural](gorsel/k4-tur-09.png)

*Türetme kartı: Logit ayarlama: dengeli hatayı en küçükleyen kural (adımlar numaralı).*

![İki Gauss sınıfı, önseller 0,9 ve 0,1: Bayes sınırı 2,10'da, dengeli sınır 1'de](gorsel/k4-sek-04.png)

*Şekil 4. İki sınıflı örnek: sınıf 0 ~ `N(0, 1)`, *π*₀ = 0,9; sınıf 1 ~ `N(2, 1)`, *π*₁ = 0,1. Mavi ve turuncu eğriler `π_yp(x | y)`'dir; kesiştikleri nokta Bayes sınırıdır (*x* = 2,099): standart hata en küçük, ama sınıf 1'in %53,9'u kaçar. Kesikli yeşil eğri sınıf 1'in olabilirliğini sınıf 0 ile aynı ölçekte çizer; *p*(*x* | *y*)'lerin kesiştiği *x* = 1 dengeli sınırdır. Logit ayarlama (*τ* = 1) sınırı tam buraya taşır (Elle örnek, Adım 4).*

#### 8. İki aşamalı eğitim: gösterim ve sınıflandırıcıyı ayırmak (cRT)

![Türetme kartı: 8. İki aşamalı eğitim: gösterim ve sınıflandırıcıyı ayırmak (cRT)](gorsel/k4-tur-10.png)

*Türetme kartı: İki aşamalı eğitim: gösterim ve sınıflandırıcıyı ayırmak (cRT) (adımlar numaralı).*

#### 9. Sınıf başına karar eşiği

![Türetme kartı: 9. Sınıf başına karar eşiği](gorsel/k4-tur-11.png)

*Türetme kartı: Sınıf başına karar eşiği (adımlar numaralı).*

#### 10. Değerlendirme: makro ortalama, sınıf başına AP, LVIS nadir AP'si

![Türetme kartı: 10. Değerlendirme: makro ortalama, sınıf başına AP, LVIS nadir AP'si](gorsel/k4-tur-12.png)

*Türetme kartı: Değerlendirme: makro ortalama, sınıf başına AP, LVIS nadir AP'si (adımlar numaralı).*

#### 11. Kopyala-yapıştır artırması

1. **Fikir.** Ghiasi ve ark. (2021, "Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation"; indirilmedi, adla anılır): bir görüntüdeki nesneyi maskesiyle kesip başka bir görüntüye yapıştır. İki görüntü de rastgele ölçeklenir (büyük ölçek titretmesi, large scale jittering).
2. **Kuyruk sınıfına uygulanışı.** Kaynak nesneyi kuyruk sınıflarından daha sık seç. Kuyruk nesnesi yeni arka planlarda, yeni ölçeklerde, yeni komşularla görünür. Yeniden örneklemeden farkı: aynı görüntü tekrar edilmez; nesne yeni bağlamda görünür. Ezber riski düşer. RFS ile birlikte kullanılabilir.
3. **Etiket güncellemesi.** Yapıştırılan nesne alttaki nesneleri örter. Alttaki maskelerden örtülen pikseller çıkarılır; kutular yeni maskeden yeniden hesaplanır. Bütünüyle örtülen nesne etiketten silinir.
4. **Sınırlar.** Maske gerekir; yalnız kutu etiketi varsa kutu içinin tamamı yapıştırılır ve arka plan da taşınır (gerçekçi değildir). Bağlam bozulabilir: masa üstüne yapıştırılmış bir tekne. Videoda nadir olay (düşme) bir nesne değil bir harekettir; kopyala-yapıştır onu çoğaltmaz.

### Elle örnek

Altı küçük hesap. Her ara sonucu kâğıda yaz; kodun 1. ve 2. bölümü aynı sayıları basar.

#### Adım 1: CIFAR-10-LT sayıları

- *ρ* = 100, *C* = 10: `μ = 100^(−1/9)`. ln *μ* = −ln 100/9 = −4,605170/9 = −0,511686; `μ = e^(−0,511686) = 0,599484`.
- *n*₁ = ⌊5000·0,599484⌋ = ⌊2997,42⌋ = 2997. *n*₂ = ⌊5000·0,359381⌋ = 1796. Aynı yolla: 1077, 645, 387, 232, 139, 83, 50.
- Toplam *N* = 5000 + 2997 + 1796 + 1077 + 645 + 387 + 232 + 139 + 83 + 50 = 12 406. Önseller: *π*₀ = 5000/12 406 = 0,4030; *π*₉ = 50/12 406 = 0,0040. ln *π*₀ − ln *π*₉ = ln 100 = 4,605: logit ayarlama baş ile kuyruk arasında 4,6 birimlik fark açar.
- Gruplar: baş 5000 + 2997 + 1796 = 9793 (%78,9); orta 1077 + 645 + 387 + 232 = 2341 (%18,9); kuyruk 139 + 83 + 50 = 272 (%2,2).

#### Adım 2: örnekleme tekrarları

- *q* = 1: `p_c = π_c`; her örnek epoch'ta bir kez: *r* = 1.
- *q* = 0: `p_c = 0,1`. Baş: *r*₀ = 12 406·0,1/5000 = 0,248. Kuyruk: *r*₉ = 1240,6/50 = 24,81.
- *q* = 0,5: `√(n_c)`: 70,711; 54,745; 42,379; 32,818; 25,397; 19,672; 15,232; 11,790; 9,110; 7,071. Toplam 288,925. *p*₀ = 70,711/288,925 = 0,2447; *p*₉ = 7,071/288,925 = 0,02447. *r*₀ = 12 406·0,2447/5000 = 0,607; *r*₉ = 12 406·0,02447/50 = 6,07. Karekök, kuyruk tekrarını 24,8'den 6,1'e indirir.

#### Adım 3: etkin örnek sayısı ve ağırlıklar

Üç sınıf: *n* = (1000, 100, 10). *β* = 0,99 (*V* = 100).

- *β*ⁿ: `0,99^(1000) = e^(1000ln0,99) = e^(−10,050) = 4,32×10^(−5)`; `0,99^100 = e^(−1,00503) = 0,366032`; 0,99¹⁰ = 0,904382.
- *E*ₙ = (1 − *β*ⁿ)/0,01: 99,9957; 63,3968; 9,5618. 1000 örnek ancak 100 etkin örnek eder (tavan *V* = 100); 10 örnek neredeyse 10 eder.
- 1/*E*ₙ: 0,010000; 0,015774; 0,104583. Toplam 0,130357. Normalleştir (×3/0,130357): *α* = (0,23015; 0,36301; 2,40684). Toplam 3.
- Ters sıklık: 1/*n* = (0,001; 0,01; 0,1), toplam 0,111; *α* = (0,02703; 0,27027; 2,70270). Baş/kuyruk oranı ters sıklıkta 100, *β* = 0,99'da 2,40684/0,23015 = 10,46. *β* = 0,999'da (*V* = 1000) ağırlıklar (0,0422; 0,2800; 2,6778): oran 63,5. *β* büyüdükçe ters sıklığa yaklaşılır.
- Özyineleme denetimi, *β* = 0,99: *E*₁ = 1; *E*₂ = 1 + 0,99 = 1,99; *E*₃ = 1 + 0,99·1,99 = 2,9701. Kapalı biçim: (1 − 0,970299)/0,01 = 2,9701. Aynı.

#### Adım 4: dengeli hata ve logit ayarlama

Şekil 4'ün iki sınıfı. Kural: *x* > *t* ise sınıf 1. Φ standart normalin birikimli dağılımıdır.

- Bayes sınırı: `0,9 e^(−x^2/2) = 0,1 e^(−(x−2)^2/2)`. Logaritma: ln 0,9 − *x*²/2 = ln 0,1 − (*x* − 2)²/2. (*x* − 2)²/2 − *x*²/2 = (−4*x* + 4)/2 = −2*x* + 2. Denklem: −2*x* + 2 = ln 0,1 − ln 0,9 = −ln 9 = −2,197225. *x* = 1 + 1,098612 = 2,098612.
- Hatalar: *e*₀ = 1 − Φ(2,0986) = 0,017926; *e*₁ = Φ(2,0986 − 2) = Φ(0,0986) = 0,539277. Standart hata 0,9·0,017926 + 0,1·0,539277 = 0,016133 + 0,053928 = 0,070061. Dengeli hata (0,017926 + 0,539277)/2 = 0,278601.
- Dengeli sınır: `e^(−x^2/2) = e^(−(x−2)^2/2)` ⇒ *x* = 1. *e*₀ = 1 − Φ(1) = 0,158655; *e*₁ = Φ(−1) = 0,158655. Standart hata 0,158655 (iki kat kötü); dengeli hata 0,158655 (0,279'dan çok iyi).
- Logit ayarlamalı sınır: iki sınıfta karar ln(*p*₁/*p*₀) − *τ* ln(*π*₁/*π*₀) > 0. Bayes'ten ln(*p*₁/*p*₀) = ln(*π*₁/*π*₀) + 2*x* − 2. Yerine koy: (1 − *τ*) ln(*π*₁/*π*₀) + 2*x* − 2 > 0 ⇒ *x* > 1 + (1 − *τ*) ln 9/2. *τ* = 0: 2,0986 (Bayes); *τ* = 1: 1 (dengeli); *τ* = 0,5: 1,5493. Dengeli hata *τ* = 0'da 0,279, *τ* = 0,5'te 0,193, *τ* = 1'de 0,159, *τ* = 1,5'te yeniden 0,193. En küçük *τ* = 1'de.

Üç sınıflı tek örnek: *π* = (0,7; 0,2; 0,1), model sonsalı *p* = (0,5; 0,3; 0,2).

- ln *p* = (−0,693147; −1,203973; −1,609438); ln *π* = (−0,356675; −1,609438; −2,302585).
- *τ* = 0: karar sınıf 0. *τ* = 0,5: ln *p* − 0,5 ln *π* = (−0,514810; −0,399254; −0,458145): sınıf 1. *τ* = 1: (−0,336472; 0,405465; 0,693147): sınıf 2. Olabilirlik oranları *p*/*π* = (0,714; 1,5; 2): kanıt en çok sınıf 2'yi destekler; önsel onu gizliyordu.

#### Adım 5: odak kaybı ve kolay negatifler

- Kolay negatif *p*ₜ = 0,99: −ln 0,99 = 0,010050. 1000 tanesi: 10,050336. Zor pozitif *p*ₜ = 0,1: −ln 0,1 = 2,302585. Çapraz entropide kolayların payı 10,050336/12,352921 = 0,8136.
- *γ* = 2: kolay çarpan (0,01)² = 10⁻⁴; toplam 10,050336×10⁻⁴ = 0,001005. Zor çarpan 0,9² = 0,81; 0,81·2,302585 = 1,865094. Kolayların payı 0,001005/1,866099 = 0,000539: %0,054.
- *α* bu oranı değiştirmez, yalnız ölçekler; *α* = 0,25 pozitife, 0,75 negatife verilir (odak kaybı §3.1). Kolay-zor dengesini *γ* çözer.

#### Adım 6: tekrar faktörü örneklemesi

100 görüntü: 75'inde yalnız A, 4'ünde A ve B, 1'inde yalnız B, 1'inde A ve C, 19'u boş. Küçük örnekte etkiyi görmek için *t* = 0,1 (LVIS 0,001 kullanır).

- Sıklıklar: A 80 görüntüde (`f_A = 0,8`); B 5 görüntüde (0,05); C 1 görüntüde (0,01).
- `r_A = max(1, √(0,1/0,8)) = 1`. `r_B = √(0,1/0,05) = √2 = 1,41421`. `r_C = √(10) = 3,16228`.
- Görüntü faktörleri: yalnız A ve boşlar 1 (94 görüntü); B içeren 5 görüntü 1,41421; A+C görüntüsü max(1; 3,16228) = 3,16228.
- Epoch boyu: 94 + 5·1,41421 + 3,16228 = 104,2333. C'nin payı 3,16228/104,2333 = 0,0303 (önce 0,01). B'nin payı 7,07107/104,2333 = 0,0678 (önce 0,05). Önce B/C oranı 5; sonra 0,0678/0,0303 = 2,24 ≈ √5: karekök sıkıştırma.
- A'nın payı: (75 + 4·1,41421 + 3,16228)/104,2333 = 83,8191/104,2333 = 0,8041: 0,8'den biraz artar. Birlikte görünme yan etkisi.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0017_uzun_kuyruk.py`. Çalıştırma (GPU kuralı, tek GPU süreci):

```
asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe -u asama-5\kod\0017_uzun_kuyruk.py
```

Ortam: Python 3.12, PyTorch 2.15.0+cu132, NumPy, SciPy (`norm`, `spearmanr`), scikit-learn (`average_precision_score`, `f1_score`), Matplotlib. GPU: RTX 5070 Ti (canlı uygulama yaklaşık 7 GB tutar). Toplam süre 186 saniye; yedi eğitimin her biri 21-26 saniye; tepe GPU belleği 0,50 GiB. Tohum sabit; cuDNN'in hızlı algoritma seçimi (`benchmark`) açık olduğu için eğitim sayıları çalıştırmadan çalıştırmaya son basamakta oynayabilir. Hiçbir ağırlık indirilmez; CIFAR-10 `asama-5/veri/cifar-10-batches-py` altındaki pickle dosyalarından okunur ve bütünüyle GPU'ya konur.

**Parçalar, satır satır.**

- `etkin_sayi`: denklem (2)'nin kapalı biçimi; NumPy dizisi alır. `cb_agirlik`: `1/E_(n_c)`'yi toplamı *C* olacak biçimde ölçekler (CB §4). Döngü, özyinelemeyi (*E*ₙ = 1 + *βE*ₙ₋₁) 5000 adım yürütür ve kapalı biçimle göreli farkı ölçer.
- `hatalar(t)`: iki Gauss örneğinde eşik *t*'nin sınıf başına hatası; *e*₀ = 1 − Φ(*t*), *e*₁ = Φ(*t* − 2). 50 001 noktalı ızgara, dengeli hatanın ve standart hatanın en küçüğünü kaba kuvvetle bulur; kapalı biçimli sınırlarla (1 ve 2,0986) karşılaştırılır. *τ* taraması Elle örnek, Adım 4'teki *x* = 1 + (1 − *τ*) ln 9/2 sınırını kullanır.
- Odak kaybı satırları: 1000 kolay negatif ve 1 zor pozitifin kaybını *γ* = 0 ve *γ* = 2 için toplar.
- RFS satırları: `r_c = max(1, sqrt(t/f))`; `r_i` görüntüdeki sınıfların en büyük faktörü (boş görüntüde 1). Olasılıksal yuvarlama: `floor(r) + Bernoulli(r - floor(r))`; 20 000 epoch'ta ortalama tekrar *r*ᵢ'ye yakınsamalı.
- `cifar_oku`: pickle'dan (*N*, 3, 32, 32) uint8 dizi. `n_c = int(5000 * (1/100) ** (c/9))`: Bölüm 1, adım 2. Her sınıfın görüntüleri karıştırılır, ilk `n_c` tanesi alınır. Doğrulama ve test CIFAR-10 test kümesinden ayrık parçalardır (100 + 900 / sınıf): uçak sınıfı 5000 eğitim görüntüsünün hepsini kullandığı için eğitimden doğrulama ayrılamaz.
- `hazirla`: uint8 → [0, 1] → kanal ortalaması ve standart sapmasıyla normalleştirme. Eğitimde 4 piksel sıfır dolgu, örnek başına rastgele 32×32 kırpma (gelişmiş indeksleme: `xp[b, :, iy, ix]` (*B*, 32, 32, 3) verir, `permute` ile kanal öne alınır) ve 0,5 olasılıkla yatay çevirme. Çıkış `channels_last` bellek düzenindedir.
- `Blok`, `ResNet32`: CIFAR tipi ResNet; kök 3×3, 16 kanal; üç aşama × 5 temel blok, kanal 16-32-64; aşama başında adım 2 ve 1×1 izdüşüm kısayolu; küresel ortalama havuzlama; `fc` 64 → 10 (sapmalı). Toplam katman: 1 + 3·5·2 + 1 = 32. CB makalesinin CIFAR deneyleri ResNet-32 kullanır (§5.2).
- `kayip_hesapla`: kayıp float32'de. `"cb"`: örnek başına çapraz entropi × `α_y`, batch boyuna bölünür. `"odak"`: `log_softmax`'tan `ln p_y`, `−(1 − p_y)^2 ln p_y`. `"la_kayip"`: logite ln *π* ekleyip çapraz entropi (Önerme B, *τ* = 1); çıkarımda ham logit kullanılır. Örnekleme yöntemleri düz çapraz entropi kullanır; fark yalnız `epoch_indisleri`'ndedir.
- `epoch_indisleri`: örnekleme yoksa `randperm` (her örnek bir kez). Varsa sınıf olasılığı `p_c` kurulur (*q* = 0: 1/*C*; *q* = 0,5: `√(n_c)/Σ √(n_k)`; ilerlemeli: `(1 − t/T)π_c + (t/T)/C`), örnek ağırlığı `p_c/n_c` yapılır ve `torch.multinomial` yerine koymalı *N* indis çeker.
- `egit`: SGD (momentum 0,9, Nesterov, ağırlık sönümü 5×10⁻⁴), batch 256, öğrenme oranı 0,2; ilk 2 epoch doğrusal ısınma, sonra kosinüs ile 0'a. İleri geçiş bfloat16 otomatik dönüşümle. Her yöntem aynı tohumla başlar: ağırlık ilklendirmesi ve ilk epoch'un karıştırması aynıdır. Dönüş: model, süre ve çekilişlerde kuyruk sınıflarının payı.
- `logit_al`: `eval()` kipinde, artırmasız, 1000'lik parçalarla logit.
- Bölüm 4. Çıkarımda logit ayarlama: CE modelinin logitinden `tau * LN_PI` çıkarılır. *τ* 0-2 arasında 0,1 adımla doğrulama doğruluğuna göre seçilir; *τ* = 1 ayrıca raporlanır. `crt`: CE gövdesinden öznitelik bir kez çıkarılır (artırmasız); yeni `nn.Linear(64, 10)`, sınıf dengeli örnekleme (`1/n_c` örnek ağırlığı), 30 epoch SGD, kosinüs.
- Bölüm 5. `olc`: sınıf başına doğruluk; genel doğruluk onların ortalamasıdır (test dengeli). AP: softmax olasılığıyla bire karşı hepsi `average_precision_score`. "eğt-kuy": kuyruk sınıflarının eğitim kümesindeki (artırmasız) doğruluğu.
- Bölüm 6. `fc.weight` satırlarının normu ve Spearman sıra korelasyonu. Eğim: sapmanın ve dengeli testteki ortalama logitin (sınıflar üstünde merkezlenmiş) `ln π_c`'ye en küçük kareler eğimi (`np.polyfit`, derece 1).
- Bölüm 7. Her sınıf için 0,01-0,99 arası 99 eşikte doğrulama F1'i; en iyisi `t_c`. Testte *t* = 0,5 ile `t = t_c` karşılaştırılır. Son döngü, sınıf başına yalnız 10 doğrulama örneği olsaydı kamyon eşiğinin 200 rastgele alt kümede ne kadar oynayacağını ölçer.

**Doğrulamalar ve eşikler.**

1. Etkin sayı: özyineleme ile kapalı biçim göreli farkı < 10⁻¹²; *β* = 0'da 1; *β* → 1'de *n*.
2. Dengeli hata: ızgarada en küçükleyen eşik 1 (10⁻³ içinde) ve *τ* taramasında en küçük *τ* = 1.
3. RFS: ortalama tekrar ile *r*ᵢ arasındaki göreli fark < 0,01.
4. CIFAR-10-LT: en çok / en az = 100, toplam 12 406.
5. CE'de baş ile kuyruk doğruluğu farkı > 0,30.
6. Logit ayarlamalı kayıp, çıkarımda logit ayarlama, cRT ve sınıf dengeli kayıp: kuyruk doğruluğu CE'den en az 0,10 iyi ve genel doğruluk CE'den iyi.
7. CE'de `‖w_c‖` ile `n_c` arasında Spearman > 0,8.
8. Sınıf başına eşik: testte makro F1, *t* = 0,5'e göre artmalı.

```
"""Ders 0017 — Sınıf dengesizliği ve uzun kuyruklu veri.

Bölümler:
  1. Elle örnekler (float64, CPU): etkin örnek sayısı ve sınıf dengeli ağırlık, dengeli hata ve
     logit ayarlama (iki Gauss), odak kaybının kolay negatifleri bastırması, tekrar faktörü örneklemesi
  2. CIFAR-10-LT: dengesizlik oranı 100 olan uzun kuyruklu alt küme; dengeli doğrulama kümesi
  3. Eğitim: ResNet-32, yedi yöntem (CE, sınıf dengeli kayıp, odak kaybı, logit ayarlamalı kayıp,
     sınıf dengeli / karekök / ilerlemeli örnekleme)
  4. Eğitim sonrası: logit ayarlama (çıkarımda), cRT (sınıflandırıcıyı yeniden dengeleme)
  5. Baş / orta / kuyruk doğruluk tablosu, makro F1, sınıf başına AP, kuyruk AP'si
  6. Son katman ağırlık normu ve sapma: sınıf sıklığıyla ilişki
  7. Sınıf başına karar eşiği doğrulama kümesinde
Çalıştırma (GPU için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -u asama-5/kod/0017_uzun_kuyruk.py
Tohum sabit. Veri: asama-5/veri/cifar-10-batches-py.
"""
import math
import os
import pickle
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                          # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm, spearmanr
from sklearn.metrics import average_precision_score, f1_score

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "cifar-10-batches-py"
EPOCH = int(os.environ.get("D0017_EPOCH", "25"))   # her yöntemin epoch sayısı
t_bas = time.time()
sys.stdout.reconfigure(encoding="utf-8")       # Windows konsolunda Türkçe karakter
np.set_printoptions(precision=4, suppress=True)


def tohum(s):
    # NumPy ve PyTorch (CPU + GPU) üreteçlerini aynı tohuma kur.
    np.random.seed(s)
    torch.manual_seed(s)


tohum(0)
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True          # sabit girdi boyunda en hızlı evrişim algoritması
print(f"torch {torch.__version__}, cihaz {cihaz}, epoch {EPOCH}")


def gecti(k):
    return "GEÇTİ" if k else "KALDI"


# ---------------------------------------------------------------------------
# 1. Elle örnekler
# ---------------------------------------------------------------------------
print("\n=== 1a. Etkin örnek sayısı (CB §3.2, denklem (1)-(5)) ===")


def etkin_sayi(n, beta):
    """E_n = (1 - beta^n) / (1 - beta); beta = 0 için 1."""
    n = np.asarray(n, dtype=np.float64)
    return (1.0 - beta ** n) / (1.0 - beta)


def cb_agirlik(n_sinif, beta):
    """alpha_c ∝ 1 / E_{n_c}; toplamı C olacak biçimde normalize (CB §4)."""
    a = 1.0 / etkin_sayi(n_sinif, beta)
    return a * len(n_sinif) / a.sum()


# Özyineleme E_n = 1 + beta E_{n-1} (denklem (1)) ile kapalı biçim (denklem (2)) aynı mı?
en_fark = 0.0
for beta in (0.9, 0.99, 0.999, 0.9999):
    E = 1.0                                     # E_1 = 1
    for n in range(2, 5001):
        E = 1.0 + beta * E                      # p = E_{n-1}/N ile beklenen hacim
        en_fark = max(en_fark, abs(E - etkin_sayi(n, beta)) / E)
print(f"özyineleme ile kapalı biçim, en büyük göreli fark: {en_fark:.2e}  (eşik 1e-12: {gecti(en_fark < 1e-12)})")
print(f"beta = 0: E_5000 = {etkin_sayi(5000, 0.0):.6f} (beklenen 1)")
b1 = 1 - 1e-9
print(f"beta = 1 - 1e-9: E_5000 = {etkin_sayi(5000, b1):.4f} (beklenen -> 5000; göreli fark "
      f"{abs(etkin_sayi(5000, b1) - 5000) / 5000:.2e})")
n_el = np.array([1000, 100, 10])
for beta in (0.99, 0.999):
    E = etkin_sayi(n_el, beta)
    print(f"beta = {beta}: beta^n = {[f'{v:.6g}' for v in beta ** n_el.astype(float)]}, "
          f"E_n = {[f'{v:.4f}' for v in E]}, N = 1/(1-beta) = {1 / (1 - beta):.0f}")
    print(f"   1/E_n = {[f'{v:.6f}' for v in 1 / E]}, normalize ağırlık (toplam 3) = "
          f"{[f'{v:.5f}' for v in cb_agirlik(n_el, beta)]}")
ters = (1 / n_el) * 3 / (1 / n_el).sum()
print(f"ters sıklık ağırlığı (toplam 3) = {[f'{v:.5f}' for v in ters]}")

print("\n=== 1b. Dengeli hata ve logit ayarlama: iki Gauss sınıfı ===")
# Sınıf 0 ~ N(0,1), sınıf 1 ~ N(2,1); önseller pi = (0.9, 0.1). Kural: x > t ise sınıf 1.
pi0, pi1, m1 = 0.9, 0.1, 2.0


def hatalar(t):
    e0 = 1 - norm.cdf(t)                        # sınıf 0'ın yanlış sınıflanma oranı
    e1 = norm.cdf(t - m1)                       # sınıf 1'in yanlış sınıflanma oranı
    return e0, e1


t_bayes = 1.0 + math.log(pi0 / pi1) / m1       # pi0 N(x;0) = pi1 N(x;2) çözümü
t_dengeli = m1 / 2                             # N(x;0) = N(x;2) çözümü
for ad, t in (("argmax p(y|x) (Bayes)", t_bayes), ("argmax p(x|y) (dengeli)", t_dengeli)):
    e0, e1 = hatalar(t)
    print(f"{ad:<26} t = {t:.6f}: e0 = {e0:.6f}, e1 = {e1:.6f}, "
          f"standart hata = {pi0 * e0 + pi1 * e1:.6f}, dengeli hata = {(e0 + e1) / 2:.6f}")
izgara = np.linspace(-1, 4, 50001)
e0g, e1g = hatalar(izgara)
t_min_ber = izgara[np.argmin((e0g + e1g) / 2)]
t_min_err = izgara[np.argmin(pi0 * e0g + pi1 * e1g)]
print(f"ızgarada dengeli hatayı en küçükleyen t = {t_min_ber:.4f}, standart hatayı en küçükleyen t = {t_min_err:.4f}")
# logit ayarlama: s_y(x) = ln p(y|x) - tau ln pi_y. İki sınıfta sınır: ln(p1/p0) = tau ln(pi1/pi0)
# ln(p1/p0) = ln(pi1/pi0) + 2x - 2  =>  x = 1 + (1 - tau) ln(pi0/pi1) / 2
taular = np.round(np.arange(0, 2.01, 0.25), 2)
ber_tau = []
for tau in taular:
    t = 1 + (1 - tau) * math.log(pi0 / pi1) / m1
    e0, e1 = hatalar(t)
    ber_tau.append((e0 + e1) / 2)
print("tau:          " + "  ".join(f"{t:5.2f}" for t in taular))
print("dengeli hata: " + "  ".join(f"{b:.3f}" for b in ber_tau))
tau_en = taular[int(np.argmin(ber_tau))]
print(f"dengeli hatayı en küçükleyen tau = {tau_en} (beklenen 1): "
      f"{gecti(abs(tau_en - 1) < 1e-9 and abs(t_min_ber - 1) < 1e-3)}")

print("\n=== 1c. Logit ayarlama, üç sınıf, tek örnek ===")
pi3 = np.array([0.7, 0.2, 0.1])
p3 = np.array([0.5, 0.3, 0.2])
for tau in (0.0, 0.5, 1.0):
    s = np.log(p3) - tau * np.log(pi3)
    print(f"tau = {tau}: ln p - tau ln pi = {s}, karar = sınıf {int(np.argmax(s))}")

print("\n=== 1d. Odak kaybı: 1000 kolay negatif + 1 zor pozitif ===")
for g in (0.0, 2.0):
    kolay = 1000 * (1 - 0.99) ** g * (-math.log(0.99))
    zor = (1 - 0.1) ** g * (-math.log(0.1))
    print(f"gamma = {g}: kolay toplam = {kolay:.6f}, zor = {zor:.6f}, kolayın payı = {kolay / (kolay + zor):.4%}")
print(f"(1-p_t)^2: p_t = 0.9 -> {(1 - 0.9) ** 2:.4f}; p_t = 0.968 -> {(1 - 0.968) ** 2:.6f}; p_t = 0.5 -> {(0.5) ** 2:.2f}")

print("\n=== 1e. Tekrar faktörü örneklemesi (RFS) ===")
t_rfs = 0.1                                     # küçük örnek için; LVIS t = 0.001 kullanır
f_c = {"A": 0.8, "B": 0.05, "C": 0.01}
r_c = {c: max(1.0, math.sqrt(t_rfs / f)) for c, f in f_c.items()}
print("r_c =", {c: round(r, 5) for c, r in r_c.items()})
goruntuler = [["A"]] * 75 + [["A", "B"]] * 4 + [["B"]] * 1 + [["A", "C"]] * 1 + [[]] * 19   # 19 boş görüntü
r_i = np.array([max([1.0] + [r_c[c] for c in g]) for g in goruntuler])   # r_i = max_{c in i} r_c
deger, sayi = np.unique(np.round(r_i, 5), return_counts=True)
print("100 görüntü: r_i değerleri ve sayıları:", [(float(d), int(k)) for d, k in zip(deger, sayi)])
rng = np.random.default_rng(0)
tekrar = np.floor(r_i)[None] + (rng.random((20000, len(r_i))) < (r_i - np.floor(r_i))[None])  # olasılıksal yuvarlama
ort_tekrar = tekrar.mean(0)
fark = np.max(np.abs(ort_tekrar - r_i) / r_i)
print(f"20000 epoch'ta ortalama tekrar ile r_i en büyük göreli fark: {fark:.4f} (eşik 0.01: {gecti(fark < 0.01)})")
epoch_boy = r_i.sum()
for c in "ABC":
    once = sum(c in g for g in goruntuler) / len(goruntuler)
    sonra = sum(r for g, r in zip(goruntuler, r_i) if c in g) / epoch_boy
    print(f"sınıf {c}: f_c = {once:.3f} -> RFS sonrası görüntü payı = {sonra:.4f}")
print(f"beklenen epoch boyu = {epoch_boy:.4f} görüntü (100'den)")


# ---------------------------------------------------------------------------
# 2. CIFAR-10-LT
# ---------------------------------------------------------------------------
def cifar_oku(dosyalar):
    xs, ys = [], []
    for d in dosyalar:
        with open(VERI / d, "rb") as f:
            sozluk = pickle.load(f, encoding="bytes")
        xs.append(sozluk[b"data"].reshape(-1, 3, 32, 32))
        ys.append(np.array(sozluk[b"labels"]))
    return np.concatenate(xs), np.concatenate(ys)


print("\n=== 2. CIFAR-10-LT (dengesizlik oranı 100) ===")
x_tum, y_tum = cifar_oku([f"data_batch_{i}" for i in range(1, 6)])
x_test_np, y_test_np = cifar_oku(["test_batch"])
C = 10
ORAN = 100
n_c = np.array([int(5000 * (1 / ORAN) ** (c / (C - 1))) for c in range(C)])   # n_c = n_max mu^c
rng = np.random.default_rng(0)
lt_idx, val_idx, test_idx = [], [], []
for c in range(C):
    idx = rng.permutation(np.where(y_tum == c)[0])
    lt_idx.append(idx[:n_c[c]])                 # uzun kuyruklu eğitim kümesi (sınıf 0: 5000'in hepsi)
    idx_t = rng.permutation(np.where(y_test_np == c)[0])
    val_idx.append(idx_t[:100])                 # CIFAR test kümesinden dengeli doğrulama: 100 / sınıf
    test_idx.append(idx_t[100:])                # kalan 900 / sınıf test
lt_idx, val_idx, test_idx = (np.concatenate(a) for a in (lt_idx, val_idx, test_idx))
assert len(np.intersect1d(val_idx, test_idx)) == 0
SINIF = ["uçak", "otomobil", "kuş", "kedi", "geyik", "köpek", "kurbağa", "at", "gemi", "kamyon"]
print("n_c =", n_c.tolist())
print(f"toplam {n_c.sum()}, en çok / en az = {n_c.max()} / {n_c.min()} = {n_c.max() / n_c.min():.1f} "
      f"(eşik 100: {gecti(n_c.max() / n_c.min() == 100)})")
pi = n_c / n_c.sum()
print("pi_c =", np.round(pi, 4).tolist())
BAS, ORTA, KUYRUK = [0, 1, 2], [3, 4, 5, 6], [7, 8, 9]
print(f"gruplar: baş {BAS} (n >= {n_c[2]}), orta {ORTA} ({n_c[6]}-{n_c[3]}), kuyruk {KUYRUK} (n <= {n_c[7]})")
print(f"baş grubunun eğitim payı {pi[BAS].sum():.3f}, kuyruğun {pi[KUYRUK].sum():.3f}")
print(f"doğrulama {len(val_idx)} (100 / sınıf), test {len(test_idx)} (900 / sınıf); ikisi CIFAR test kümesinden, ayrık")
for q in (1.0, 0.5, 0.0):
    p_q = n_c ** q / (n_c ** q).sum()           # p_c ∝ n_c^q
    tekrar_q = n_c.sum() * p_q / n_c            # epoch başına (N çekiliş) bir örneğin beklenen tekrarı
    print(f"q = {q}: p_c(baş, kuyruk) = ({p_q[0]:.4f}, {p_q[9]:.4f}), örnek başına tekrar "
          f"(baş, kuyruk) = ({tekrar_q[0]:.3f}, {tekrar_q[9]:.3f})")


def gpu(x, y):
    return torch.from_numpy(x).to(cihaz), torch.from_numpy(y).long().to(cihaz)


x_lt, y_lt = gpu(x_tum[lt_idx], y_tum[lt_idx])
x_val, y_val = gpu(x_test_np[val_idx], y_test_np[val_idx])
x_test, y_test = gpu(x_test_np[test_idx], y_test_np[test_idx])
ORT = torch.tensor([0.4914, 0.4822, 0.4465], device=cihaz).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616], device=cihaz).view(1, 3, 1, 1)
N = len(y_lt)


def hazirla(xb, artir):
    """uint8 -> normalize float; artir=True ise 4 piksel dolgulu rastgele kırp + yatay çevir."""
    x = xb.float() / 255.0
    if artir:
        B = x.shape[0]
        xp = F.pad(x, (4, 4, 4, 4))             # sıfır dolgu: 40x40
        oy = torch.randint(0, 9, (B,), device=x.device)
        ox = torch.randint(0, 9, (B,), device=x.device)
        ar = torch.arange(32, device=x.device)
        iy = (oy[:, None] + ar)[:, :, None]     # (B,32,1)
        ix = (ox[:, None] + ar)[:, None, :]     # (B,1,32)
        x = xp[torch.arange(B, device=x.device)[:, None, None], :, iy, ix].permute(0, 3, 1, 2)
        cev = torch.rand(B, 1, 1, 1, device=x.device) < 0.5
        x = torch.where(cev, x.flip(3), x)
    return ((x - ORT) / STD).contiguous(memory_format=torch.channels_last)


# ---------------------------------------------------------------------------
# 3. Model ve eğitim
# ---------------------------------------------------------------------------
class Blok(nn.Module):
    """CIFAR ResNet temel bloğu; kanal artınca 1x1 izdüşüm kısayolu."""

    def __init__(self, gir, cik, adim):
        super().__init__()
        self.c1 = nn.Conv2d(gir, cik, 3, adim, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cik)
        self.c2 = nn.Conv2d(cik, cik, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cik)
        self.kisa = nn.Sequential()
        if adim != 1 or gir != cik:
            self.kisa = nn.Sequential(nn.Conv2d(gir, cik, 1, adim, bias=False), nn.BatchNorm2d(cik))

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(h)) + self.kisa(x))


class ResNet32(nn.Module):
    """3 aşama x 5 blok, 16-32-64 kanal (CB makalesinin CIFAR deneylerindeki ResNet-32 düzeni)."""

    def __init__(self, C=10):
        super().__init__()
        self.kok = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
        katman, gir = [], 16
        for cik, adim in ((16, 1), (32, 2), (64, 2)):
            for b in range(5):
                katman.append(Blok(gir, cik, adim if b == 0 else 1))
                gir = cik
        self.govde = nn.Sequential(*katman)
        self.fc = nn.Linear(64, C)

    def oznitelik(self, x):
        return self.govde(self.kok(x)).mean(dim=(2, 3))   # küresel ortalama havuzlama: (B, 64)

    def forward(self, x):
        return self.fc(self.oznitelik(x))


LN_PI = torch.log(torch.tensor(pi, dtype=torch.float32, device=cihaz))


def kayip_hesapla(yontem, z, y):
    z = z.float()                               # kayıp float32'de
    if yontem in ("ce", "ornek_q0", "ornek_q05", "ornek_ilerlemeli"):
        return F.cross_entropy(z, y)
    if yontem == "cb":                          # CB denklem (8): ağırlıklı softmax CE
        w = CB_W[y]
        return (w * F.cross_entropy(z, y, reduction="none")).sum() / len(y)
    if yontem == "odak":                        # çok sınıflı odak kaybı, gamma = 2, alpha yok
        logp = F.log_softmax(z, dim=1).gather(1, y[:, None]).squeeze(1)
        return (-(1 - logp.exp()) ** 2 * logp).mean()
    if yontem == "la_kayip":                    # eğitimde logit ayarlama: f_y + tau ln pi_y, tau = 1
        return F.cross_entropy(z + LN_PI, y)
    raise ValueError(yontem)


CB_BETA = 0.9999
CB_W = torch.tensor(cb_agirlik(n_c, CB_BETA), dtype=torch.float32, device=cihaz)
n_t = torch.tensor(n_c, dtype=torch.float32, device=cihaz)


def epoch_indisleri(yontem, ep, gen):
    """Bir epoch'ta N örnek indisi. Örnekleme yöntemlerinde sınıf olasılığı p_c ∝ n_c^q (PML1 10.97)."""
    if not yontem.startswith("ornek"):
        return torch.randperm(N, generator=gen, device=cihaz)          # örnek dengeli: her örnek 1 kez
    if yontem == "ornek_q0":
        p_sinif = torch.ones(C, device=cihaz) / C
    elif yontem == "ornek_q05":
        p_sinif = n_t.sqrt() / n_t.sqrt().sum()
    else:                                       # ilerlemeli: (1 - t/T) p^IB + (t/T) p^CB
        a = ep / max(EPOCH - 1, 1)                # t/T: 0 (ilk epoch) ... 1 (son epoch)
        p_sinif = (1 - a) * n_t / n_t.sum() + a * torch.ones(C, device=cihaz) / C
    w_ornek = (p_sinif / n_t)[y_lt]             # örnek ağırlığı: p_c / n_c
    return torch.multinomial(w_ornek, N, replacement=True, generator=gen)


@torch.no_grad()
def logit_al(model, x, bs=1000):
    model.eval()
    cikis = []
    for i in range(0, len(x), bs):
        with torch.autocast(cihaz, dtype=torch.bfloat16, enabled=cihaz == "cuda"):
            cikis.append(model(hazirla(x[i:i + bs], False)).float())
    return torch.cat(cikis)


def egit(yontem, bs=256, lr=0.2, wd=5e-4):
    tohum(0)
    model = ResNet32(C).to(cihaz).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
    adim_ep = math.ceil(N / bs)
    toplam = EPOCH * adim_ep
    isinma = 2 * adim_ep
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / isinma if s < isinma else 0.5 * (1 + math.cos(math.pi * (s - isinma) / (toplam - isinma))))
    gen = torch.Generator(device=cihaz)
    gen.manual_seed(0)
    t0 = time.time()
    kuyruk_cekilis = 0
    for ep in range(EPOCH):
        model.train()
        idx = epoch_indisleri(yontem, ep, gen)
        kuyruk_cekilis += int((y_lt[idx] >= 7).sum())
        for i in range(0, N, bs):
            b = idx[i:i + bs]
            x = hazirla(x_lt[b], True)
            with torch.autocast(cihaz, dtype=torch.bfloat16, enabled=cihaz == "cuda"):
                z = model(x)
            loss = kayip_hesapla(yontem, z, y_lt[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            plan.step()
    sure = time.time() - t0
    return model, sure, kuyruk_cekilis / (EPOCH * N)


def olc(z, y):
    """Logitlerden: genel doğruluk, baş/orta/kuyruk doğruluğu, sınıf başına doğruluk."""
    tah = z.argmax(1)
    sinif_dog = torch.stack([(tah[y == c] == c).float().mean() for c in range(C)]).cpu().numpy()
    return sinif_dog


YONTEMLER = [("ce", "CE (düz çapraz entropi)"), ("cb", f"sınıf dengeli kayıp (beta={CB_BETA})"),
             ("odak", "odak kaybı (gamma=2)"), ("la_kayip", "logit ayarlamalı kayıp (tau=1)"),
             ("ornek_q0", "sınıf dengeli örnekleme (q=0)"), ("ornek_q05", "karekök örnekleme (q=0.5)"),
             ("ornek_ilerlemeli", "ilerlemeli örnekleme")]
print(f"\n=== 3. Eğitim: ResNet-32, {EPOCH} epoch, batch 256, SGD 0.2 kosinüs, bf16 ===")
modeller, sonuc = {}, {}
for kod, ad in YONTEMLER:
    if cihaz == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model, sure, kuyruk_payi = egit(kod)
    modeller[kod] = model
    z_test = logit_al(model, x_test)
    sonuc[kod] = dict(ad=ad, z_test=z_test, z_val=logit_al(model, x_val), z_lt=logit_al(model, x_lt))
    dog = olc(z_test, y_test).mean()
    tepe = torch.cuda.max_memory_allocated() / 2**30 if cihaz == "cuda" else 0.0
    print(f"{ad:<38} süre {sure:5.1f} s, tepe bellek {tepe:.2f} GiB, "
          f"çekilişlerde kuyruk payı {kuyruk_payi:.3f}, test doğruluğu {dog:.4f}")
print(f"sınıf dengeli kayıp ağırlıkları (toplam {CB_W.sum().item():.1f}): {' '.join(f'{v:.4f}' for v in CB_W.tolist())}")
print(f"q=0 örneklemede bir kuyruk örneğinin (n=50) epoch başına beklenen tekrarı: N/(C n) = {N / (C * 50):.2f}")

# ---------------------------------------------------------------------------
# 4. Eğitim sonrası düzeltmeler: çıkarımda logit ayarlama ve cRT
# ---------------------------------------------------------------------------
print("\n=== 4. Eğitim sonrası: logit ayarlama (çıkarımda) ve cRT ===")
z_ce_test, z_ce_val = sonuc["ce"]["z_test"], sonuc["ce"]["z_val"]
taular = [round(0.1 * k, 1) for k in range(0, 21)]
val_dog = [olc(z_ce_val - t * LN_PI, y_val).mean() for t in taular]
tau_val = taular[int(np.argmax(val_dog))]
print("tau:            " + " ".join(f"{t:4.1f}" for t in taular[::2]))
print("doğrulama doğr: " + " ".join(f"{v:.3f}"[1:] if v < 1 else "1.00" for v in val_dog[::2]))
print(f"doğrulamada seçilen tau = {tau_val}")
for t, kod in ((1.0, "la_sonra_1"), (tau_val, "la_sonra_val")):
    sonuc[kod] = dict(ad=f"CE + çıkarımda logit ayarlama (tau={t})", z_test=z_ce_test - t * LN_PI,
                      z_val=z_ce_val - t * LN_PI, z_lt=sonuc["ce"]["z_lt"] - t * LN_PI)


@torch.no_grad()
def oznitelik_al(model, x, bs=1000):
    model.eval()
    return torch.cat([model.oznitelik(hazirla(x[i:i + bs], False)).float() for i in range(0, len(x), bs)])


def crt(model, epoch=30, bs=128):
    """cRT: gövde dondurulur; yeni doğrusal katman sınıf dengeli örneklemeyle eğitilir (Kang ve ark. 2020)."""
    tohum(0)
    h_lt, h_val, h_test = (oznitelik_al(model, x) for x in (x_lt, x_val, x_test))
    fc = nn.Linear(64, C).to(cihaz)
    opt = torch.optim.SGD(fc.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epoch * math.ceil(N / bs))
    gen = torch.Generator(device=cihaz)
    gen.manual_seed(1)
    w_ornek = (1.0 / n_t)[y_lt]                  # p_c = 1/C
    for _ in range(epoch):
        idx = torch.multinomial(w_ornek, N, replacement=True, generator=gen)
        for i in range(0, N, bs):
            b = idx[i:i + bs]
            loss = F.cross_entropy(fc(h_lt[b]), y_lt[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            plan.step()
    with torch.no_grad():
        return fc, fc(h_test), fc(h_val), fc(h_lt)


fc_crt, zt, zv, zl = crt(modeller["ce"])
sonuc["crt"] = dict(ad="cRT (CE gövdesi + dengeli sınıflandırıcı)", z_test=zt, z_val=zv, z_lt=zl)

# ---------------------------------------------------------------------------
# 5. Tablo
# ---------------------------------------------------------------------------
print("\n=== 5. Baş / orta / kuyruk doğruluğu (dengeli test, 900 / sınıf) ===")
y_np = y_test.cpu().numpy()
y_lt_np = y_lt.cpu().numpy()
SIRA = ["ce", "cb", "odak", "la_kayip", "la_sonra_1", "la_sonra_val", "crt", "ornek_q0", "ornek_q05", "ornek_ilerlemeli"]
print(f"{'yöntem':<44}{'genel':>7}{'baş':>7}{'orta':>7}{'kuyruk':>7}{'makroF1':>8}{'mAP':>7}{'kuyrAP':>7}{'eğt-kuy':>8}")
for kod in SIRA:
    r = sonuc[kod]
    sd = olc(r["z_test"], y_test)
    olas = torch.softmax(r["z_test"], 1).cpu().numpy()
    ap = np.array([average_precision_score(y_np == c, olas[:, c]) for c in range(C)])
    mf1 = f1_score(y_np, olas.argmax(1), average="macro")
    egt = olc(r["z_lt"], y_lt)                 # eğitim kümesinde (artırmasız) sınıf başına doğruluk
    r.update(sinif=sd, ap=ap, mf1=mf1, egt=egt)
    print(f"{r['ad']:<44}{sd.mean():7.4f}{sd[BAS].mean():7.4f}{sd[ORTA].mean():7.4f}{sd[KUYRUK].mean():7.4f}"
          f"{mf1:8.4f}{ap.mean():7.4f}{ap[KUYRUK].mean():7.4f}{egt[KUYRUK].mean():8.4f}")
ce, la = sonuc["ce"], sonuc["la_sonra_1"]
print(f"CE: baş - kuyruk farkı = {ce['sinif'][BAS].mean() - ce['sinif'][KUYRUK].mean():.4f} (eşik > 0.30: "
      f"{gecti(ce['sinif'][BAS].mean() - ce['sinif'][KUYRUK].mean() > 0.30)})")
for kod in ("la_kayip", "la_sonra_1", "crt", "cb"):
    d_k = sonuc[kod]["sinif"][KUYRUK].mean() - ce["sinif"][KUYRUK].mean()
    d_g = sonuc[kod]["sinif"].mean() - ce["sinif"].mean()
    print(f"{sonuc[kod]['ad']:<44} kuyruk {d_k:+.4f}, genel {d_g:+.4f} "
          f"(eşik: kuyruk >= +0.10 ve genel > 0: {gecti(d_k >= 0.10 and d_g > 0)})")
q0 = sonuc["ornek_q0"]
print(f"q=0 örnekleme: kuyruk eğitim doğruluğu {q0['egt'][KUYRUK].mean():.4f}, test {q0['sinif'][KUYRUK].mean():.4f}, "
      f"fark {q0['egt'][KUYRUK].mean() - q0['sinif'][KUYRUK].mean():.4f}; "
      f"CE'de fark {ce['egt'][KUYRUK].mean() - ce['sinif'][KUYRUK].mean():.4f}")
print("sınıf başına test doğruluğu:")
print(f"{'':<12}" + "".join(f"{s:>9}" for s in SINIF))
for kod in ("ce", "cb", "odak", "la_kayip", "la_sonra_1", "crt", "ornek_q0"):
    print(f"{kod:<12}" + "".join(f"{v:9.3f}" for v in sonuc[kod]["sinif"]))
print("sınıf başına AP (CE):  " + " ".join(f"{v:.3f}" for v in ce["ap"]))
print("sınıf başına AP (LA):  " + " ".join(f"{v:.3f}" for v in la["ap"]))

# ---------------------------------------------------------------------------
# 6. Son katman ağırlık normu ve sapma
# ---------------------------------------------------------------------------
print("\n=== 6. Son katman: ||w_c|| ve b_c sınıf sıklığıyla ===")
normlar = {}
for kod, fc in (("ce", modeller["ce"].fc), ("la_kayip", modeller["la_kayip"].fc),
                ("ornek_q0", modeller["ornek_q0"].fc), ("crt", fc_crt)):
    w = fc.weight.detach().float().norm(dim=1).cpu().numpy()
    normlar[kod] = w
    rho = spearmanr(n_c, w)[0]
    print(f"{kod:<10} ||w_c|| = {' '.join(f'{v:.3f}' for v in w)}  baş/kuyruk = {w[BAS].mean() / w[KUYRUK].mean():.3f}, "
          f"Spearman(n_c, ||w_c||) = {rho:+.3f}")
rho_ce = spearmanr(n_c, normlar["ce"])[0]
print(f"CE'de Spearman > 0.8: {gecti(rho_ce > 0.8)}")
b = modeller["ce"].fc.bias.detach().float().cpu().numpy()
egim_b = np.polyfit(np.log(pi), b, 1)[0]
ort_logit = ce["z_test"].mean(0).cpu().numpy()
ort_logit = ort_logit - ort_logit.mean()
egim_z = np.polyfit(np.log(pi), ort_logit, 1)[0]
print(f"CE sapması b_c: {' '.join(f'{v:.3f}' for v in b)}; b_c'nin ln pi_c'ye eğimi {egim_b:.3f}")
print(f"CE dengeli testte ortalama logit (merkezli): {' '.join(f'{v:.3f}' for v in ort_logit)}; ln pi_c'ye eğimi {egim_z:.3f}")
z_la = sonuc["la_kayip"]["z_test"].mean(0).cpu().numpy()
z_la = z_la - z_la.mean()
print(f"LA kaybı ile ortalama logit (merkezli): {' '.join(f'{v:.3f}' for v in z_la)}; eğim {np.polyfit(np.log(pi), z_la, 1)[0]:.3f}")

# ---------------------------------------------------------------------------
# 7. Sınıf başına karar eşiği (bire karşı hepsi), doğrulama kümesinde
# ---------------------------------------------------------------------------
print("\n=== 7. Sınıf başına eşik: CE olasılıkları, bire karşı hepsi F1 ===")
p_val = torch.softmax(z_ce_val, 1).cpu().numpy()
p_test = torch.softmax(z_ce_test, 1).cpu().numpy()
yv = y_val.cpu().numpy()
aday = np.linspace(0.01, 0.99, 99)
esik = np.zeros(C)
f1_05, f1_ayar = np.zeros(C), np.zeros(C)
for c in range(C):
    f1s = [f1_score(yv == c, p_val[:, c] >= t, zero_division=0) for t in aday]
    esik[c] = aday[int(np.argmax(f1s))]
    f1_05[c] = f1_score(y_np == c, p_test[:, c] >= 0.5, zero_division=0)
    f1_ayar[c] = f1_score(y_np == c, p_test[:, c] >= esik[c], zero_division=0)
print("seçilen eşik t_c:   " + " ".join(f"{t:.2f}" for t in esik))
print("test F1, t = 0.5:   " + " ".join(f"{v:.3f}" for v in f1_05))
print("test F1, t = t_c:   " + " ".join(f"{v:.3f}" for v in f1_ayar))
print(f"makro F1 (bire karşı hepsi): t = 0.5 -> {f1_05.mean():.4f}, t = t_c -> {f1_ayar.mean():.4f}; "
      f"kuyruk F1: {f1_05[KUYRUK].mean():.4f} -> {f1_ayar[KUYRUK].mean():.4f} "
      f"(eşik: makro F1 artar: {gecti(f1_ayar.mean() > f1_05.mean())})")
# Doğrulama kümesi küçükse eşik gürültülü: kuyrukta 10 doğrulama örneğiyle aynı seçim
rng = np.random.default_rng(0)
secim10 = []
for tekrar in range(200):
    alt = np.concatenate([rng.choice(np.where(yv == c)[0], 10, replace=False) for c in range(C)])
    f1s = [f1_score(yv[alt] == 9, p_val[alt, 9] >= t, zero_division=0) for t in aday]
    secim10.append(aday[int(np.argmax(f1s))])
print(f"sınıf 9 (kamyon) eşiği, sınıf başına 10 doğrulama örneğiyle 200 tekrar: ortalama {np.mean(secim10):.3f}, "
      f"std {np.std(secim10):.3f} (100 örnekle seçilen {esik[9]:.2f})")

# ---------------------------------------------------------------------------
# Şekiller
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
renk = ["#1f5fbf"] * 3 + ["#7a3fb5"] * 4 + ["#c2571a"] * 3
ax[0].bar(range(C), n_c, color=renk)
ax[0].set_yscale("log")
ax[0].set_xticks(range(C), SINIF, rotation=45, ha="right")
ax[0].set_ylabel("eğitim örneği (log)")
ax[0].set_title("CIFAR-10-LT, oran 100: baş (mavi), orta (mor), kuyruk (turuncu)")
for kod, st in (("ce", "o-"), ("cb", "s-"), ("odak", "^-"), ("la_kayip", "D-"), ("la_sonra_1", "v--"), ("crt", "x--")):
    ax[1].plot(range(C), sonuc[kod]["sinif"], st, label=sonuc[kod]["ad"], ms=4)
ax[1].set_xticks(range(C), SINIF, rotation=45, ha="right")
ax[1].set_ylabel("test doğruluğu")
ax[1].set_ylim(0, 1)
ax[1].legend(fontsize=7)
ax[1].set_title("sınıf başına test doğruluğu")
fig.tight_layout()
fig.savefig(CIKTI / "0017_sinif_dogruluk.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for kod, st in (("ce", "o-"), ("la_kayip", "D-"), ("ornek_q0", "s-"), ("crt", "x--")):
    ax[0].plot(n_c, normlar[kod], st, label=kod)
ax[0].set_xscale("log")
ax[0].set_xlabel("n_c (log)")
ax[0].set_ylabel("||w_c||")
ax[0].legend()
ax[0].set_title("son katman ağırlık normu")
ax[1].plot(np.log(pi), ort_logit, "o", label="CE: ortalama logit (merkezli)")
ax[1].plot(np.log(pi), z_la, "D", label="LA kaybı: ortalama logit (merkezli)")
xx = np.array([np.log(pi).min(), np.log(pi).max()])
ax[1].plot(xx, xx - np.log(pi).mean(), "k:", label="eğim 1 (ln pi_c)")
ax[1].set_xlabel("ln pi_c")
ax[1].set_ylabel("dengeli testte ortalama logit")
ax[1].legend(fontsize=8)
ax[1].set_title("logit kayması")
fig.tight_layout()
fig.savefig(CIKTI / "0017_agirlik_logit.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
nn_ = np.logspace(0, 4, 400)
for beta in (0.0, 0.9, 0.99, 0.999, 0.9999):
    ax[0].plot(nn_, etkin_sayi(nn_, beta) if beta > 0 else np.ones_like(nn_), label=f"beta={beta}")
    ax[1].plot(nn_, (1 - beta) / (1 - beta ** nn_) if beta > 0 else np.ones_like(nn_), label=f"beta={beta}")
ax[0].plot(nn_, nn_, "k:", label="E_n = n")
for a in ax:
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("n (sınıftaki örnek)")
    a.legend(fontsize=8)
ax[0].set_ylabel("E_n")
ax[0].set_title("etkin örnek sayısı")
ax[1].set_ylabel("(1 - beta) / (1 - beta^n)")
ax[1].set_title("sınıf dengeli ağırlık terimi (CB Şekil 3)")
fig.tight_layout()
fig.savefig(CIKTI / "0017_etkin_sayi.png", dpi=120)
plt.close(fig)
print("\nşekiller: 0017_sinif_dogruluk.png, 0017_agirlik_logit.png, 0017_etkin_sayi.png")
print(f"toplam süre {time.time() - t_bas:.0f} s")
```

Çıktı (son çalıştırma, birebir):

```
torch 2.15.0+cu132, cihaz cuda, epoch 25

=== 1a. Etkin örnek sayısı (CB §3.2, denklem (1)-(5)) ===
özyineleme ile kapalı biçim, en büyük göreli fark: 2.51e-13  (eşik 1e-12: GEÇTİ)
beta = 0: E_5000 = 1.000000 (beklenen 1)
beta = 1 - 1e-9: E_5000 = 4999.9875 (beklenen -> 5000; göreli fark 2.50e-06)
beta = 0.99: beta^n = ['4.31712e-05', '0.366032', '0.904382'], E_n = ['99.9957', '63.3968', '9.5618'], N = 1/(1-beta) = 100
   1/E_n = ['0.010000', '0.015774', '0.104583'], normalize ağırlık (toplam 3) = ['0.23015', '0.36301', '2.40684']
beta = 0.999: beta^n = ['0.367695', '0.904792', '0.990045'], E_n = ['632.3046', '95.2079', '9.9551'], N = 1/(1-beta) = 1000
   1/E_n = ['0.001582', '0.010503', '0.100451'], normalize ağırlık (toplam 3) = ['0.04216', '0.28000', '2.67784']
ters sıklık ağırlığı (toplam 3) = ['0.02703', '0.27027', '2.70270']

=== 1b. Dengeli hata ve logit ayarlama: iki Gauss sınıfı ===
argmax p(y|x) (Bayes)      t = 2.098612: e0 = 0.017926, e1 = 0.539277, standart hata = 0.070061, dengeli hata = 0.278601
argmax p(x|y) (dengeli)    t = 1.000000: e0 = 0.158655, e1 = 0.158655, standart hata = 0.158655, dengeli hata = 0.158655
ızgarada dengeli hatayı en küçükleyen t = 1.0000, standart hatayı en küçükleyen t = 2.0986
tau:           0.00   0.25   0.50   0.75   1.00   1.25   1.50   1.75   2.00
dengeli hata: 0.279  0.232  0.193  0.168  0.159  0.168  0.193  0.232  0.279
dengeli hatayı en küçükleyen tau = 1.0 (beklenen 1): GEÇTİ

=== 1c. Logit ayarlama, üç sınıf, tek örnek ===
tau = 0.0: ln p - tau ln pi = [-0.6931 -1.204  -1.6094], karar = sınıf 0
tau = 0.5: ln p - tau ln pi = [-0.5148 -0.3993 -0.4581], karar = sınıf 1
tau = 1.0: ln p - tau ln pi = [-0.3365  0.4055  0.6931], karar = sınıf 2

=== 1d. Odak kaybı: 1000 kolay negatif + 1 zor pozitif ===
gamma = 0.0: kolay toplam = 10.050336, zor = 2.302585, kolayın payı = 81.3600%
gamma = 2.0: kolay toplam = 0.001005, zor = 1.865094, kolayın payı = 0.0539%
(1-p_t)^2: p_t = 0.9 -> 0.0100; p_t = 0.968 -> 0.001024; p_t = 0.5 -> 0.25

=== 1e. Tekrar faktörü örneklemesi (RFS) ===
r_c = {'A': 1.0, 'B': 1.41421, 'C': 3.16228}
100 görüntü: r_i değerleri ve sayıları: [(1.0, 94), (1.41421, 5), (3.16228, 1)]
20000 epoch'ta ortalama tekrar ile r_i en büyük göreli fark: 0.0014 (eşik 0.01: GEÇTİ)
sınıf A: f_c = 0.800 -> RFS sonrası görüntü payı = 0.8041
sınıf B: f_c = 0.050 -> RFS sonrası görüntü payı = 0.0678
sınıf C: f_c = 0.010 -> RFS sonrası görüntü payı = 0.0303
beklenen epoch boyu = 104.2333 görüntü (100'den)

=== 2. CIFAR-10-LT (dengesizlik oranı 100) ===
n_c = [5000, 2997, 1796, 1077, 645, 387, 232, 139, 83, 50]
toplam 12406, en çok / en az = 5000 / 50 = 100.0 (eşik 100: GEÇTİ)
pi_c = [0.403, 0.2416, 0.1448, 0.0868, 0.052, 0.0312, 0.0187, 0.0112, 0.0067, 0.004]
gruplar: baş [0, 1, 2] (n >= 1796), orta [3, 4, 5, 6] (232-1077), kuyruk [7, 8, 9] (n <= 139)
baş grubunun eğitim payı 0.789, kuyruğun 0.022
doğrulama 1000 (100 / sınıf), test 9000 (900 / sınıf); ikisi CIFAR test kümesinden, ayrık
q = 1.0: p_c(baş, kuyruk) = (0.4030, 0.0040), örnek başına tekrar (baş, kuyruk) = (1.000, 1.000)
q = 0.5: p_c(baş, kuyruk) = (0.2447, 0.0245), örnek başına tekrar (baş, kuyruk) = (0.607, 6.072)
q = 0.0: p_c(baş, kuyruk) = (0.1000, 0.1000), örnek başına tekrar (baş, kuyruk) = (0.248, 24.812)

=== 3. Eğitim: ResNet-32, 25 epoch, batch 256, SGD 0.2 kosinüs, bf16 ===
CE (düz çapraz entropi)                süre  25.9 s, tepe bellek 0.50 GiB, çekilişlerde kuyruk payı 0.022, test doğruluğu 0.5744
sınıf dengeli kayıp (beta=0.9999)      süre  21.0 s, tepe bellek 0.40 GiB, çekilişlerde kuyruk payı 0.022, test doğruluğu 0.5228
odak kaybı (gamma=2)                   süre  21.6 s, tepe bellek 0.41 GiB, çekilişlerde kuyruk payı 0.022, test doğruluğu 0.5570
logit ayarlamalı kayıp (tau=1)         süre  21.5 s, tepe bellek 0.41 GiB, çekilişlerde kuyruk payı 0.022, test doğruluğu 0.7082
sınıf dengeli örnekleme (q=0)          süre  20.9 s, tepe bellek 0.42 GiB, çekilişlerde kuyruk payı 0.299, test doğruluğu 0.5778
karekök örnekleme (q=0.5)              süre  21.4 s, tepe bellek 0.42 GiB, çekilişlerde kuyruk payı 0.097, test doğruluğu 0.6471
ilerlemeli örnekleme                   süre  20.9 s, tepe bellek 0.43 GiB, çekilişlerde kuyruk payı 0.160, test doğruluğu 0.6594
sınıf dengeli kayıp ağırlıkları (toplam 10.0): 0.0506 0.0769 0.1211 0.1950 0.3188 0.5246 0.8683 1.4426 2.4092 3.9927
q=0 örneklemede bir kuyruk örneğinin (n=50) epoch başına beklenen tekrarı: N/(C n) = 24.81

=== 4. Eğitim sonrası: logit ayarlama (çıkarımda) ve cRT ===
tau:             0.0  0.2  0.4  0.6  0.8  1.0  1.2  1.4  1.6  1.8  2.0
doğrulama doğr: .577 .609 .636 .667 .688 .692 .698 .691 .670 .668 .637
doğrulamada seçilen tau = 1.1

=== 5. Baş / orta / kuyruk doğruluğu (dengeli test, 900 / sınıf) ===
yöntem                                        genel    baş   orta kuyruk makroF1    mAP kuyrAP eğt-kuy
CE (düz çapraz entropi)                      0.5744 0.8874 0.5953 0.2337  0.5440 0.7490 0.7386  0.4042
sınıf dengeli kayıp (beta=0.9999)            0.5228 0.6285 0.4742 0.4819  0.5187 0.5683 0.6489  0.8336
odak kaybı (gamma=2)                         0.5570 0.8719 0.5394 0.2656  0.5345 0.7350 0.7834  0.4106
logit ayarlamalı kayıp (tau=1)               0.7082 0.8070 0.6592 0.6748  0.7079 0.7929 0.8110  0.8570
CE + çıkarımda logit ayarlama (tau=1.0)      0.6899 0.8163 0.6458 0.6222  0.6894 0.7728 0.7811  0.8258
CE + çıkarımda logit ayarlama (tau=1.1)      0.6958 0.7974 0.6472 0.6589  0.6955 0.7737 0.7829  0.8511
cRT (CE gövdesi + dengeli sınıflandırıcı)    0.6826 0.8178 0.6433 0.5996  0.6814 0.7672 0.7669  0.9093
sınıf dengeli örnekleme (q=0)                0.5778 0.8307 0.5817 0.3196  0.5650 0.6980 0.7357  1.0000
karekök örnekleme (q=0.5)                    0.6471 0.8944 0.6475 0.3993  0.6380 0.7932 0.8168  0.9933
ilerlemeli örnekleme                         0.6594 0.8748 0.6700 0.4300  0.6531 0.7857 0.8143  1.0000
CE: baş - kuyruk farkı = 0.6537 (eşik > 0.30: GEÇTİ)
logit ayarlamalı kayıp (tau=1)               kuyruk +0.4411, genel +0.1338 (eşik: kuyruk >= +0.10 ve genel > 0: GEÇTİ)
CE + çıkarımda logit ayarlama (tau=1.0)      kuyruk +0.3885, genel +0.1154 (eşik: kuyruk >= +0.10 ve genel > 0: GEÇTİ)
cRT (CE gövdesi + dengeli sınıflandırıcı)    kuyruk +0.3659, genel +0.1081 (eşik: kuyruk >= +0.10 ve genel > 0: GEÇTİ)
sınıf dengeli kayıp (beta=0.9999)            kuyruk +0.2481, genel -0.0517 (eşik: kuyruk >= +0.10 ve genel > 0: KALDI)
q=0 örnekleme: kuyruk eğitim doğruluğu 1.0000, test 0.3196, fark 0.6804; CE'de fark 0.1705
sınıf başına test doğruluğu:
                 uçak otomobil      kuş     kedi    geyik    köpek  kurbağa       at     gemi   kamyon
ce              0.947    0.971    0.744    0.680    0.691    0.471    0.539    0.397    0.142    0.162
cb              0.677    0.821    0.388    0.377    0.407    0.471    0.642    0.546    0.548    0.352
odak            0.928    0.948    0.740    0.622    0.637    0.424    0.474    0.420    0.186    0.191
la_kayip        0.834    0.882    0.704    0.574    0.726    0.647    0.690    0.603    0.752    0.669
la_sonra_1      0.844    0.901    0.703    0.573    0.691    0.621    0.698    0.563    0.671    0.632
crt             0.847    0.897    0.710    0.578    0.699    0.591    0.706    0.574    0.614    0.610
ornek_q0        0.850    0.947    0.696    0.621    0.653    0.479    0.573    0.436    0.277    0.247
sınıf başına AP (CE):  0.801 0.921 0.761 0.578 0.712 0.664 0.838 0.740 0.732 0.744
sınıf başına AP (LA):  0.827 0.928 0.778 0.590 0.742 0.678 0.842 0.757 0.787 0.799

=== 6. Son katman: ||w_c|| ve b_c sınıf sıklığıyla ===
ce         ||w_c|| = 1.968 2.072 1.648 1.594 1.745 1.619 1.578 1.436 1.657 1.535  baş/kuyruk = 1.229, Spearman(n_c, ||w_c||) = +0.697
la_kayip   ||w_c|| = 2.064 2.277 1.787 1.546 1.784 1.624 1.619 1.417 1.711 1.384  baş/kuyruk = 1.358, Spearman(n_c, ||w_c||) = +0.782
ornek_q0   ||w_c|| = 1.934 2.273 2.045 1.853 2.413 2.373 2.568 2.690 2.712 2.800  baş/kuyruk = 0.762, Spearman(n_c, ||w_c||) = -0.903
crt        ||w_c|| = 2.785 3.245 2.101 1.912 2.595 2.444 2.305 3.271 3.536 3.558  baş/kuyruk = 0.784, Spearman(n_c, ||w_c||) = -0.515
CE'de Spearman > 0.8: KALDI
CE sapması b_c: 0.301 -0.017 0.089 0.145 -0.096 -0.023 0.061 0.001 -0.194 -0.108; b_c'nin ln pi_c'ye eğimi 0.066
CE dengeli testte ortalama logit (merkezli): 1.652 0.260 1.718 1.676 0.700 -0.237 -0.923 -0.953 -1.982 -1.911; ln pi_c'ye eğimi 0.827
LA kaybı ile ortalama logit (merkezli): -0.908 -1.701 0.104 0.967 -0.127 0.158 -0.562 0.314 0.367 1.388; eğim -0.378

=== 7. Sınıf başına eşik: CE olasılıkları, bire karşı hepsi F1 ===
seçilen eşik t_c:   0.98 0.89 0.58 0.55 0.39 0.10 0.21 0.06 0.03 0.02
test F1, t = 0.5:   0.591 0.729 0.673 0.541 0.660 0.549 0.651 0.529 0.227 0.241
test F1, t = t_c:   0.722 0.805 0.673 0.546 0.667 0.596 0.726 0.655 0.654 0.674
makro F1 (bire karşı hepsi): t = 0.5 -> 0.5391, t = t_c -> 0.6717; kuyruk F1: 0.3324 -> 0.6610 (eşik: makro F1 artar: GEÇTİ)
sınıf 9 (kamyon) eşiği, sınıf başına 10 doğrulama örneğiyle 200 tekrar: ortalama 0.025, std 0.023 (100 örnekle seçilen 0.02)

şekiller: 0017_sinif_dogruluk.png, 0017_agirlik_logit.png, 0017_etkin_sayi.png
toplam süre 186 s
```

**Okuma.**

- **Bölüm 1.** Bütün elle sayılar kodla aynıdır (Elle örnek, Adım 3-6). Özyineleme ile kapalı biçim 2,5×10⁻¹³ göreli farkla örtüşür. *β* = 1 − 10⁻⁹'da *E*₅₀₀₀ = 4999,99: L'Hôpital limiti. Izgara, dengeli hatanın en küçüğünü tam *t* = 1'de, standart hatanınkini *t* = 2,0986'da bulur; *τ* taraması simetriktir ve en küçüğü *τ* = 1'dedir. RFS'de ortalama tekrar *r*ᵢ'den en çok %0,14 sapar.
- **Bölüm 2.** CIFAR-10-LT sayıları Elle örnek, Adım 1 ile aynı; oran tam 100. *q* = 0'da çekilişlerin %29,9'u kuyruktan gelir (beklenen 0,3); *q* = 0,5'te %9,7; düz eğitimde %2,2.
- **Bölüm 3-5, tablo.** Düz çapraz entropi baş sınıflarda 0,887, kuyrukta 0,234 alır: fark 0,654 (eşik 0,30). Gemi ve kamyonun doğruluğu 0,14 ve 0,16'dır; 900 test görüntüsünün çoğu başka bir sınıfa gider.  Logit ayarlamalı kayıp en iyisidir: genel 0,708 (+13,4 puan), kuyruk 0,675 (+44,1 puan). Baş sınıflar 8 puan kaybeder; dengeli hatada kazanç kayıptan büyüktür. Önerme A'nın öngördüğü değiş tokuş budur. Çıkarımda logit ayarlama, yeniden eğitim olmadan genel 0,690 (*τ* = 1) ve 0,696 (doğrulamada seçilen *τ* = 1,1) verir: eğitimde ayarlamanın kazancının %86-90'ı (11,5-12,1 puan, 13,4 puana karşı), tek satırla. Doğrulama eğrisi *τ* ∈ [0,8; 1,4] aralığında düzdür (0,688-0,698); kuramsal *τ* = 1 iyi bir varsayılandır. cRT genel 0,683, kuyruk 0,600 verir. 650 parametrelik son katmanı 30 epoch dengelemek, gövdeye dokunmadan logit ayarlamaya yakın sonuç verir. Sınıf dengeli kayıp (*β* = 0,9999) kuyruğu 24,8 puan yükseltir ama genel doğruluğu 5,2 puan düşürür; eşik (genel > CE) KALDI. Baş sınıflar 0,887'den 0,629'a çöker. Neden: *β* = 0,9999'da ağırlıklar neredeyse ters sıklıktır (en büyük/en küçük 79); eğitimin başından itibaren uçak örneklerinin gradyanı 0,05 ile çarpılır ve gösterim baş sınıflardan yeterince öğrenemez. CB Tablo 2'deki kazanç (oran 100'de %29,64'ten %25,43 hataya) 200 epoch, sigmoid/odak kaybı birleşimi ve doğrulamayla seçilmiş *β*, *γ* ile alınmıştır; bu dersin 25 epoch'luk softmax ayarı onu tekrarlamaz. Ders bu sonucu düzeltmeden raporlar: ağırlıklandırma gösterimi bozabilir. Bu, Bölüm 8'deki "gösterimi düz, sınıflandırıcıyı dengeli eğit" fikrinin gerekçesidir. Odak kaybı CE'ye yakındır (genel 0,557, kuyruk 0,266). Bölüm 6'nın öngörüsü: *γ* sınıf sıklığına bakmaz. Örnekleme: *q* = 0 kuyruğun eğitim doğruluğunu 1,000'e çıkarır, test doğruluğu 0,320'de kalır: fark 0,680 (CE'de 0,171). Ağ 272 kuyruk görüntüsünü ezberler; Bölüm 3, adım 5'teki risk sayıyla görünür. Karekök (0,647) ve ilerlemeli örnekleme (0,659) daha iyidir: baş sınıflardan gösterim öğrenmeye devam ederler. Üçü de logit ayarlamanın gerisinde kalır.
- **AP.** Sınıf başına AP doğruluktan çok daha az oynar: CE'de kuyruk doğruluğu 0,234 iken kuyruk AP 0,739'dur. Model kuyruk sınıflarını iyi sıralar; yanlış olan karar sınırıdır. Bu, logit ayarlamanın ve eşik seçiminin neden bu kadar işe yaradığının ölçüsüdür. Softmax olasılığıyla hesaplanan AP, çıkarımda ayarlamayla biraz değişir (kamyon 0,744 → 0,799): `p_c (x)`'in paydası *x*'e bağlıdır, ayarlama örnekler arasındaki sırayı değiştirebilir. Ham logitle sıralansaydı AP değişmezdi (Bölüm 10, adım 3).
- **Bölüm 6, son katman.** CE'de ağırlık normu sıklıkla artar: baş/kuyruk norm oranı 1,229, Spearman +0,697. Eşik (0,8) KALDI: ilişki var ama on sınıfta tekdüze değildir (Şekil 6, sol; ör. kedinin normu 1,594, daha az örnekli geyiğinki 1,745). Bölüm 2, adım 5 bir ispat değil, ilk adım sezgisidir; ölçüm bunu doğrular. Sınıf dengeli örnekleme ilişkiyi tersine çevirir (Spearman −0,903): kuyruk sınıfları artık en büyük normu alır. cRT de tersine çevirir (−0,515). Logit ayarlamalı kayıp normu düzeltmez (+0,782): önseli logite dışarıdan ekler, gerisini ağırlık normuna bırakır.
- **Logit kayması.** CE modelinin sapması önseli taşımaz (eğim 0,066): Olası neden (kodda ayrıca sınanmadı): ReLU özniteliğinin ortalaması sıfır değildir, `w_c^T h̄` terimi sapma gibi çalışır ve önsel oraya yazılır; ağırlık sönümü sapmaya da uygulanır ve 25 epoch durağan nokta değildir. Bölüm 2, adım 1'in eşitliği yalnız durağan noktada tutar. Ama dengeli testteki ortalama logit `ln π_c`'ye 0,827 eğimle kayar (Şekil 6, sağ): Bölüm 2, adım 3'teki "eğim yaklaşık 1" öngörüsü. Logit ayarlamalı kayıpla eğim −0,378'e döner: önsel ağın logitinden çıkmıştır; eğimin eksiye geçmesinin nedeni kodda ayrıca sınanmadı (25 epoch nüfus optimumu değildir).
- **Bölüm 7, eşik.** 0,5 eşiği kuyrukta çalışmaz: gemi ve kamyon F1'i 0,23 ve 0,24. Doğrulamada seçilen eşikler baştan kuyruğa sistemli düşer (0,98 → 0,02): kuyruk olasılıkları küçük kaldığı için eşik de küçük olmalıdır. Makro F1 0,539'dan 0,672'ye, kuyruk F1 0,332'den 0,661'e çıkar. Sınıf başına 10 doğrulama örneği olsaydı kamyon eşiği 200 tekrarda ortalama 0,025, standart sapma 0,023 ile oynardı: eşiğin kendisi kadar büyük gürültü (Hata 5).

![Sol: CIFAR-10-LT sınıf başına eğitim örneği, logaritmik eksen. Sağ: altı yöntemin sınıf başına test doğruluğu](gorsel/k4-sek-05.png)

*Şekil 5. Sol: eğitim kümesi (Şekil 1 ile aynı). Sağ: sınıf başına test doğruluğu. CE (mavi) ve odak kaybı (yeşil) kuyrukta 0,2'nin altına düşer. Logit ayarlamalı kayıp (kırmızı), çıkarımda ayarlama (mor) ve cRT (kahverengi) eğriyi düzleştirir. Sınıf dengeli kayıp (turuncu) kuyruğu yükseltir ama baş ve orta sınıfları düşürür.*

![Sol: son katman ağırlık normu sınıf örnek sayısına göre dört yöntem için. Sağ: dengeli testte ortalama logit ln pi_c'ye göre](gorsel/k4-sek-06.png)

*Şekil 6. Sol: `‖w_c‖`, `n_c`'ye göre. CE ve logit ayarlamalı kayıpta norm sıklıkla artar; sınıf dengeli örnekleme ve cRT ilişkiyi tersine çevirir. Sağ: dengeli test kümesinde her sınıfın ortalama logiti (sınıflar üstünde merkezli), `ln π_c`'ye göre. CE noktaları noktalı eğim-1 doğrusunu izler (eğim 0,827); logit ayarlamalı kayıpla bu ilişki kaybolur.*

![Sol: etkin örnek sayısı E_n, n'ye göre beş beta değeri için. Sağ: sınıf dengeli ağırlık terimi](gorsel/k4-sek-07.png)

*Şekil 7. Sol: *E*ₙ, *n*'ye göre (iki eksen logaritmik). Küçük *n*'de bütün eğriler *E*ₙ = *n* doğrusunu izler; *n* *V* = 1/(1 − *β*)'ya yaklaşınca doyar. Sağ: ağırlık terimi (1 − *β*)/(1 − *β*ⁿ) (CB Şekil 3'ün yeniden çizimi). *β* = 0 düz çizgidir (ağırlık yok); *β* büyüdükçe eğri ters sıklığa (eğim −1) yaklaşır.*

### Sık yapılan hatalar

**Hata 1: Dengesiz test kümesinde genel doğruluk raporlamak.** Belirti: model %95 doğruluk alır, sahada nadir olayı hiç yakalamaz. Neden: test kümesi eğitim gibi dengesizdir; genel doğruluk baş sınıfların doğruluğudur. "Hiç düşme yok" diyen model %99,99 alır. Düzeltme: sınıf başına doğruluk (ya da dengeli doğruluk), makro F1, sınıf başına AP ve kuyruk grubu ayrı raporlanır (Bölüm 10).

**Hata 2: Hem yeniden örnekleyip hem ağırlıklandırmak.** Belirti: kuyruk sınıfı her yerde tahmin edilir; baş sınıfın doğruluğu çöker. Neden: sınıf dengeli örnekleme beklenen değerde zaten `1/n_c` ağırlığı verir (Bölüm 3, adım 6). Üstüne ters sıklık ağırlığı eklenince etki `1/n_c^2` olur. Aynı durum logit ayarlamalı kaybın ardından çıkarımda bir kez daha ln *π* çıkarmakta da olur: düzeltme iki kez uygulanır. Düzeltme: tek bir düzeltme yerini seç; birleştiriyorsan toplam etkiyi `p_c/π_c` ve *τ* cinsinden yaz.

**Hata 3: Kuyruğu aşırı örnekleyip eğitim doğruluğuna güvenmek.** Belirti: kuyruk sınıfının eğitim doğruluğu 1, test doğruluğu düşük (kodda 1,000 ve 0,320). Neden: *q* = 0'da her kuyruk örneği epoch'ta yaklaşık 25 kez görünür; ağ 50 görüntüyü ezberler (Bölüm 3, adım 5). Düzeltme: karekök ya da ilerlemeli örnekleme, cRT (yalnız son katman dengelenir), güçlü artırma ya da kopyala-yapıştır; kuyruğun eğitim-test farkını izle.

**Hata 4: Logit ayarlamada önseli yanlış kümeden almak.** Belirti: logit ayarlama kuyruğu düzeltmez ya da aşırı düzeltir. Neden: `π_y` modelin eğitildiği kümenin önselidir. Yeniden örneklemeyle eğitilmiş modelde etkin önsel `p_c`'dir, `n_c/N` değildir; artırmayla çoğaltılmış veride sayılar değişmiştir; tespitte arka plan sınıfı softmax'ta ise önsel ön plan kutularının sayısıyla hesaplanmaz. Düzeltme: önseli eğitimde modelin gerçekten gördüğü etiket dağılımından say; *τ*'yu doğrulama kümesinde seç.

**Hata 5: Eşiği test kümesinde seçmek ya da kuyrukta az doğrulama örneğiyle seçmek.** Belirti: raporlanan F1 sahada tekrarlanmaz. Neden: test kümesinde seçilen eşik testi ezberler. Kuyrukta 10 doğrulama örneğiyle seçilen eşik gürültülüdür (kodun 7. bölümü standart sapmayı ölçer). Düzeltme: eşiği ayrı bir doğrulama kümesinde seç; kuyruk az ise sınıf başına *C* serbest eşik yerine tek parametreli logit ayarlamayı (*τ*) seç ya da eşikleri gruplara göre paylaştır.

**Hata 6: Video karelerini tek tek bağımsız örnek saymak.** Belirti: nadir olay sınıfında doğrulama sonucu çok iyi, sahada kötü. Neden: aynı olayın ardışık kareleri hem eğitimde hem doğrulamada; ayrıca "90 kare" sayısı sınıf ağırlığını şişirir (etkin sayı çok daha küçüktür). Düzeltme: bölmeyi olay ya da video düzeyinde yap ([Aşama 2, Ders 0011](../../asama-2/lessons/0011-veri-sizintisi-dogru-bolme.html)); sınıf sayısını olay sayısıyla ya da etkin sayıyla hesapla; ardışık karelerden seyrek örnekle.

**Hata 7: Sınıf dengeli kayıpta normalleştirmeyi unutmak.** Belirti: kayıp ya da öğrenme oranı yöntem değişince ayrıca ayarlanmak zorunda kalır; eğitim ıraksar. Neden: `α_c = 1/E_(n_c)` ham hâliyle çok küçük (baş) ya da 1'e yakındır; kaybın ölçeği değişir. Düzeltme: `Σ_c α_c = C` normalleştirmesi (CB §4); batch'i ağırlık toplamına değil batch boyuna böl ki kuyruk örneği az olan batch'ler şişmesin.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** CIFAR-10-LT'de (oran 100, *N* = 12 406) sınıf dengeli örnekleme (*q* = 0) kullanıyorsun. 50 örnekli kuyruk sınıfının bir görüntüsü bir epoch'ta ortalama kaç kez görünür?

a) 1

b) 6,07

c) 24,81

d) 100

**Soru 2.** Sınıf dengeli kayıpta *β*'yı 0'dan 1'e doğru büyütüyorsun. Ağırlık ne olur?

a) Ağırlıksız kayıptan (*β* = 0) ters sıklık ağırlığına (*β* → 1) sürekli geçer

b) Ters sıklıktan ağırlıksız kayba geçer

c) Bütün *β*'larda ağırlık ters sıklıkla aynıdır; yalnız ölçek değişir

d) *β* → 1'de ağırlıklar karekök ters sıklığa eşit olur

**Soru 3.** Düz çapraz entropiyle eğitilmiş modelin logitlerinden dengeli test için hangi değişiklik, kuramda dengeli hatayı en küçükler?

a) `f_y (x) + ln π_y`

b) `f_y (x)/π_y`

c) `f_y (x) − ln n_y^2`

d) `f_y (x) − ln π_y`

**Soru 4.** Odak kaybı bu derste hangi dengesizliği doğrudan çözer?

a) Sınıflar arası uzun kuyruğu: kuyruk sınıflarına sınıf sıklığına göre ağırlık verir

b) Kolay ve zor örnekler arasındaki dengesizliği: tek aşamalı dedektörde sayıca ezici kolay arka plan örneklerini bastırır

c) Eğitim ve test önseli arasındaki farkı

d) Video karelerinin birbirine benzemesini

**Soru 5.** Çıkarımda logit ayarlama (`f_y − τ ln π_y`) uyguluyorsun. Hangisi değişmez?

a) Genel doğruluk

b) Kuyruk sınıflarının doğruluğu

c) Her sınıfın bire karşı hepsi AP'si (softmax yerine logit skoruyla sıralanınca)

d) Makro F1

### Kendin yap

1. **Etkin sayı ve CIFAR-10-LT ağırlıkları.** (a) *β* = 0,999 için *E*₅₀₀₀ ve *E*₅₀'yi hesapla. (b) Baş/kuyruk ağırlık oranını ters sıklıkla (100) karşılaştır. (c) Hangi *β*'da *E*₅₀₀₀/*E*₅₀ = 10 olur? (Sayısal çöz: kodda `etkin_sayi` ile tara.) **Cevap:**  (a) `0,999^(5000) = e^(5000ln0,999) = e^(−5,0025) = 0,006721`; *E*₅₀₀₀ = 0,993279/0,001 = 993,28. `0,999^50 = e^(−0,050025) = 0,951206`; *E*₅₀ = 48,79. (b) Oran 993,28/48,79 = 20,4. Ters sıklıkta 100. *V* = 1000 olduğu için baş sınıf tavana yaklaşmıştır (993'te); 5000 örnek "1000 prototipten" fazlasını taşıyamaz. (c) Oran *β*'da artandır: *β* = 0,99'da *E*₅₀₀₀ = 100, *E*₅₀ = (1 − 0,99⁵⁰)/0,01 = (1 − 0,605006)/0,01 = 39,50; oran 2,53. *β* = 0,999'da 20,4. Arada: *β* = 0,997: *E*₅₀₀₀ ≈ 333,3 (`0,997^(5000) = e^(−15,02) ≈ 0`); `0,997^50 = e^(−0,15023) = 0,86051`, *E*₅₀ = 46,50; oran 7,17. *β* = 0,998: `E_(5000) = (1 − e^(−10,01))/0,002 = 499,98`; `0,998^50 = e^(−0,10010) = 0,904743`, *E*₅₀ = 47,63; oran 10,50. *β* ≈ 0,9979 civarında oran 10'dur.
2. **Logit ayarlama, üç Gauss.** Bir boyutta üç sınıf: `N(−2, 1)`, `N(0, 1)`, `N(2, 1)`; önseller (0,8; 0,15; 0,05). (a) Bayes kuralının (standart hata) ve dengeli kuralın karar sınırlarını bul. (b) Her kuralın sınıf başına hatasını ve dengeli hatasını hesapla. **Cevap:**  (a) Komşu sınıflar `μ_a < μ_b`, `μ_b − μ_a = 2`: sınır `π_a e^(−(x−μ_a)^2/2) = π_b e^(−(x−μ_b)^2/2)`. Logaritma: `ln(π_a/π_b) = ((x − μ_a)^2 − (x − μ_b)^2)/2 = (μ_b − μ_a)x − (μ_b^2 − μ_a^2)/2 = 2x − (μ_a + μ_b)`. Sınır `x = (μ_a + μ_b)/2 + (1/2) ln(π_a/π_b)`. Bayes: 0-1 arası −1 + (1/2) ln(0,8/0,15) = −1 + 0,83698 = −0,16302; 1-2 arası 1 + (1/2) ln 3 = 1,54931. Dengeli: −1 ve 1. (b) Bayes: sınıf 0 hatası 1 − Φ(−0,16302 + 2) = 1 − Φ(1,83698) = 0,03311. Sınıf 1: Φ(−0,16302) + 1 − Φ(1,54931) = 0,43525 + 0,06065 = 0,49591. Sınıf 2: Φ(1,54931 − 2) = Φ(−0,45069) = 0,32611. Dengeli hata (0,03311 + 0,49591 + 0,32611)/3 = 0,28504. Dengeli kural: sınıf 0 ve 2 hatası 1 − Φ(1) = 0,15866; sınıf 1: 2Φ(−1) = 0,31731. Dengeli hata 0,21154. Orta sınıf her iki komşuya yenildiği için dengeli kuralda da en zor sınıf kalır; ama Bayes kuralında yarısı kaçar.
3. **Tekrar faktörü ile kopyala-yapıştır.** Bir tespit veri setinde 100 000 görüntü var. "Yangın tüpü" 30 görüntüde, "kişi" 60 000 görüntüde geçiyor; yangın tüplerinin 20'si kişiyle aynı görüntüde. LVIS eşiği *t* = 0,001. (a) Her sınıfın `r_c`'sini bul. (b) Yangın tüpü içeren görüntülerin epoch'taki beklenen toplam görünme sayısı nedir? (c) Bu tekrarın kişi sınıfına yan etkisi nedir? (d) Kopyala-yapıştır bu sorunu nasıl hafifletir? **Cevap:**  (a) *f* = 30/100 000 = 0,0003 < *t*: *r* = √(0,001/0,0003) = √(3,333) = 1,8257. Kişi: *f* = 0,6 ≥ *t*: *r* = 1. (b) 30 görüntünün her biri *r*ᵢ = 1,8257: 30·1,8257 = 54,77 görünme (önce 30). Sıklık payı √(*tf*) = √(0,001·0,0003) = 0,000548 civarına çıkar. (c) 20 görüntüde kişi de var: kişi örnekleri 20·0,8257 = 16,5 fazladan görünür. 60 000'in yanında önemsiz; ama nadir sınıf sık bir sınıfla hep birlikte geçiyorsa (ör. yalnız mutfakta görünen bir nesne) o bağlam da çoğalır ve model bağlama yaslanabilir. (d) Yangın tüpünü maskesiyle başka görüntülere yapıştırmak tüpü yeni bağlamlarda gösterir: aynı 30 görüntüyü tekrarlamaz, bağlam bağımlılığını kırar. Bedeli maske etiketi ve gerçekçi olmayan yerleşimlerdir (Bölüm 11).

**Medium yazısı fikri.** Başlık: "Modelin kuyruk sınıfını neden görmüyor: tek satırlık düzeltme ve arkasındaki ispat." Üç şekil: (1) Şekil 1'deki uzun kuyruk ve düz çapraz entropinin sınıf başına doğruluğu; (2) Şekil 4'teki iki Gauss örneği: Bayes sınırı ile dengeli sınır arasındaki ln *π* farkı; (3) kodun tablosunda çıkarımda logit ayarlamanın yeniden eğitimsiz kazancı.

## Konu 5: Atama problemi ve Macar algoritması

### Önce hatırla

Ön koşul: [Aşama 1, Ders 0009](../../asama-1/lessons/0009-konveks-optimizasyon-dualite-kkt.html) (dualite, tümleyen gevşeklik); [Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html) (IoU, NMS); [Ders 0015](0015-faster-rcnn-iki-asamali-tespit.html) (çapa ataması). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Aşama 1, Ders 0009](../../asama-1/lessons/0009-konveks-optimizasyon-dualite-kkt.html)): Bir minimizasyon probleminin dual fonksiyonu *g*(*λ*, *ν*) neden birincil en iyi değerin `p^(⋆)` alt sınırıdır? Tümleyen gevşeklik hangi koşulu söyler?

**Soru 2.** Soru 2 ([Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html)): [0, 0, 2, 2] ve [1, 1, 3, 3] kutularının IoU'sunu hesapla. NMS bir tespit kümesinde "bir nesne, bir kutu" ilkesini nasıl sağlar? Hangi anlamda açgözlüdür?

**Soru 3.** Soru 3 ([Ders 0015](0015-faster-rcnn-iki-asamali-tespit.html)): Faster R-CNN'de çapalar gerçek kutulara nasıl atanır? Bir gerçek kutuya kaç çapa pozitif olabilir? Bu ders hangi kısıtı ekler?

### Neden gerekli

Tespit ve takipte sık sık iki küme birbirine eşlenir. Kümelerden biri tahminlerdir, diğeri gerçek nesneler (eğitimde) ya da önceki karelerin izleridir (çıkarımda). Eşleme bire bir olmalıdır: bir tahmin en çok bir nesneye, bir nesne en çok bir tahmine gider. Toplam maliyeti en küçük eşlemeyi bulmak atama problemidir (assignment problem).

- **DETR (Ders 0019).** Model sabit sayıda tahmin üretir. Eğitim kaybı, tahminleri gerçek nesnelere önce bire bir eşler: `σ̂ = argmin_(σ ∈ \mathfrak S_N) Σ_i L_(match)(y_i, ŷ_(σ(i)))`. Makale bu eşlemenin "Macar algoritmasıyla verimli biçimde hesaplandığını" yazar (DETR §3.1, denklem (1)). Eşleme her eğitim adımında, her görüntüde, her toplu işte yapılır: yavaş ya da yanlış olması bütün eğitimi bozar.
- **SORT (Modül 8).** Her karede izlerin tahmin edilen kutuları ile yeni tespitler arasında IoU uzaklığıyla maliyet matrisi kurulur; atama "Macar algoritmasıyla en iyi biçimde çözülür" ve IoU'su IOUₘᵢₙ'den küçük eşleşmeler reddedilir (SORT §3.3).

Kaba kuvvet *n*! permütasyonu dener. *n* = 20 için bu 2,43×10¹⁸ hesap eder: saniyede 10⁹ permütasyon denense yaklaşık 77 yıl sürer. Açgözlü yaklaşım hızlıdır ama en iyi sonucu vermez; hem DETR hem SORT için hatalı eşleme, hatalı kayıp ya da kimlik değişimi demektir. Macar algoritması en iyi çözümü *O*(*n*³) sürede bulur. Bu ders onu sıfırdan kurar, ispatlar ve ölçer.

### Sezgi

**İşçiler ve işler.** *n* işçi, *n* iş var. İşçi *i*'nin *j* işini yapma maliyeti *c*ᵢⱼ. Her işçiye bir iş, her işe bir işçi düşmeli. Toplam maliyeti en küçük dağıtımı arıyoruz. Maliyetlerin *n*×*n* tablosu maliyet matrisidir (cost matrix). Bir dağıtım her satırdan ve her sütundan tam bir girdi seçmektir.

**Açgözlü neden yetmez.** En ucuz girdiyi seç, o satırı ve sütunu sil, tekrarla. Şekil 1'deki 2×2 matriste en ucuz girdi *c*₀₀ = 1'dir. Seçince işçi 1'e kalan iş 100'dür; toplam 101. Oysa 2 + 2 = 4 mümkündür. "1" cazip ama sonraki seçimi mahveder. Açgözlü yöntem, bir seçimin geri kalanı nasıl kısıtladığını görmez.

![2x2 maliyet matrisinde açgözlü atama 101, en iyi atama 4](gorsel/k5-sek-01.png)

*Şekil 1. Maliyet matrisi `[1 2; 2 100]`. Açgözlü kural en küçük girdiyi (1) seçer ve 100'e mahkûm olur. En iyi atama çapraz girdileri (2 ve 2) seçer. Oran *c*₁₁ büyüdükçe sınırsız büyür.*

**Fiyat sezgisi (dualite).** Her işçi *i*'ye bir "maaş" *u*ᵢ, her işe bir "fiyat" *v*ⱼ ver. Kural: hiçbir çiftin *u*ᵢ + *v*ⱼ toplamı *c*ᵢⱼ'yi aşmasın. Bu durumda her atama en az Σᵢ *u*ᵢ + Σⱼ *v*ⱼ maliyetlidir: atamadaki her çift *c*ᵢⱼ ≥ *u*ᵢ + *v*ⱼ öder. Eğer bir atama yalnız *c*ᵢⱼ = *u*ᵢ + *v*ⱼ olan (sıkı) çiftlerden kurulabiliyorsa, maliyeti tam o alt sınıra eşittir ve en iyidir. Macar algoritması, alt sınır sertifikası Σ *u* + Σ *v*'yi adım adım yükseltir; yükseltemeyince sertifikalı atama bulunmuş olur.

**Sıfır çizgesi.** *A*ᵢⱼ = *c*ᵢⱼ − *u*ᵢ − *v*ⱼ (indirgenmiş maliyet) hiçbir zaman negatif değildir. *A*ᵢⱼ = 0 olan çiftler sıkıdır. Sıkı çiftleri kenar yapınca, satırlar ve sütunlar arasında bir çizge (iki parçalı çizge, bipartite graph) kalır. Bu çizgede mükemmel eşleme varsa iş biter. Yoksa potansiyelleri öyle değiştirirsin ki yeni bir sıkı çift doğar, eskiler bozulmaz. Şekil 2 bu döngüyü gösterir.

![Macar algoritmasının akış şeması](gorsel/k5-sek-02.png)

*Şekil 2. Macar algoritmasının döngüsü. Adım 3 ve 4 sıfır çizgesinde çalışır, adım 5 potansiyelleri değiştirir. Eşleme tamamlanınca (|M| = n) sıkı çiftlerden kurulu mükemmel eşleme bulunmuştur ve tamamlayıcı gevşeklik onu en iyi yapar.*

### Matematik: adım adım

**Gösterim.** `C = (c_(ij)) ∈ ℝ^(n× n)` maliyet matrisi; satır *i* bir tahmin (ya da işçi), sütun *j* bir gerçek nesne (ya da iş). Bir atama *σ*, {0, …, *n* − 1} kümesinin permütasyonudur: satır *i* sütun *σ*(*i*)'ye gider. Permütasyonlar kümesi `\mathfrak S_n`, `|\mathfrak S_n| = n!`. Atamayı *X* ∈ {0, 1}ⁿˣⁿ matrisiyle de yazarız: *x*ᵢⱼ = 1 ⇔ *j* = *σ*(*i*) (permütasyon matrisi). `u, v ∈ ℝ^n` potansiyeller, *A*ᵢⱼ = *c*ᵢⱼ − *u*ᵢ − *v*ⱼ indirgenmiş maliyet. Kaynak numaraları: DETR = arXiv 2005.12872; SORT = 1602.00763; BV = Boyd–Vandenberghe. Kuhn (1955) ve Munkres (1957) adla anılır.

#### 1. Problem ve *n*!

![Türetme kartı: 1. Problem ve n!](gorsel/k5-tur-01.png)

*Türetme kartı: Problem ve n! (adımlar numaralı).*

#### 2. Açgözlü eşleme ve karşı örnek

![Türetme kartı: 2. Açgözlü eşleme ve karşı örnek](gorsel/k5-tur-02.png)

*Türetme kartı: Açgözlü eşleme ve karşı örnek (adımlar numaralı).*

#### 3. Doğrusal programlama biçimi ve tam sayılı çözüm

![Türetme kartı: 3. Doğrusal programlama biçimi ve tam sayılı çözüm](gorsel/k5-tur-03.png)

*Türetme kartı: Doğrusal programlama biçimi ve tam sayılı çözüm (adımlar numaralı).*

#### 4. Dual problem, potansiyeller, tamamlayıcı gevşeklik

![Türetme kartı: 4. Dual problem, potansiyeller, tamamlayıcı gevşeklik](gorsel/k5-tur-04.png)

*Türetme kartı: Dual problem, potansiyeller, tamamlayıcı gevşeklik (adımlar numaralı).*

#### 5. İndirgeme, sıfır çizgesi ve König teoremi

![Türetme kartı: 5. İndirgeme, sıfır çizgesi ve König teoremi](gorsel/k5-tur-05.png)

*Türetme kartı: İndirgeme, sıfır çizgesi ve König teoremi (adımlar numaralı).*

#### 6. Güncelleme: yeni sıfır, dual artışı, bitiş

![Türetme kartı: 6. Güncelleme: yeni sıfır, dual artışı, bitiş](gorsel/k5-tur-06.png)

*Türetme kartı: Güncelleme: yeni sıfır, dual artışı, bitiş (adımlar numaralı).*

#### 7. *O*(*n*³) sürümü: potansiyellerle en kısa artan yol

![Türetme kartı: 7. O(n³) sürümü: potansiyellerle en kısa artan yol](gorsel/k5-tur-07.png)

*Türetme kartı: O(n³) sürümü: potansiyellerle en kısa artan yol (adımlar numaralı).*

#### 8. Dikdörtgen matris: dolgu

![Türetme kartı: 8. Dikdörtgen matris: dolgu](gorsel/k5-tur-08.png)

*Türetme kartı: Dikdörtgen matris: dolgu (adımlar numaralı).*

#### 9. Eşik üstü maliyetler: yasaklama ve büyük sabit

![Türetme kartı: 9. Eşik üstü maliyetler: yasaklama ve büyük sabit](gorsel/k5-tur-09.png)

*Türetme kartı: Eşik üstü maliyetler: yasaklama ve büyük sabit (adımlar numaralı).*

#### 10. Tespitte ve takipte kullanım

![Türetme kartı: 10. Tespitte ve takipte kullanım](gorsel/k5-tur-10.png)

*Türetme kartı: Tespitte ve takipte kullanım (adımlar numaralı).*

### Elle örnek

4×4 maliyet matrisi (satır: işçi, sütun: iş; indeksler 0'dan):

![Formül: C = \begin{pmatrix} 8 & 3 & 3 & 6\\ 6 & 7 & 8 & 3\\ 9 & 1 & 1 & 9\\ 9 & 3 & 2 & 3 \end{pmatrix}](gorsel/k5-form-01.png)

Kodun 2. ve 3. bölümü bu sayıları aynen basar.

#### Adım 1: kaba kuvvet ve açgözlü

- 24 permütasyonun maliyetleri sıralı: 13, 13, 14, 15, 15, 16, 16, 16, 17, 18, 19, 20, 20, 21, 22, 23, 23, 24, 24, 26, 26, 28, 28, 29. En küçük 13 ve iki permütasyonda görülür (eşitlik).
- Açgözlü: en küçük girdi 1, iki yerde (*c*₂₁ ve *c*₂₂); *c*₂₁ = 1 alınır (ilki). Satır 2 ve sütun 1 çıkar. Kalan en küçük *c*₃₂ = 2. Satır 3 ve sütun 2 çıkar. Kalan satır 0, 1 ve sütun 0, 3: girdiler 8, 6 ve 6, 3; en küçük *c*₁₃ = 3. Son kalan *c*₀₀ = 8. Toplam 1 + 2 + 3 + 8 = 14 > 13. Açgözlü atama (satır → sütun): [0, 3, 1, 2].

#### Adım 2: satır ve sütun indirgeme

- Satır en küçükleri *u* = (3, 3, 1, 2). Çıkar: `[5 0 0 3; 3 4 5 0; 8 0 0 8; 7 1 0 1]`.
- Sütun en küçükleri *v* = (3, 0, 0, 0) (ilk sütunda min{5, 3, 8, 7} = 3). Çıkar:

![Formül: A = \begin{pmatrix} 2 & 0 & 0 & 3\\ 0 & 4 & 5 & 0\\ 5 & 0 & 0 & 8\\ 4 & 1 & 0 & 1 \end{pmatrix}.](gorsel/k5-form-02.png)

- İlk alt sınır: Σ *u* + Σ *v* = (3 + 3 + 1 + 2) + (3 + 0 + 0 + 0) = 9 + 3 = 12. Hiçbir atama 12'den ucuz olamaz; en iyi 13 ise sertifika 1 eksiktir.

#### Adım 3: sıfır çizgesi ve en büyük eşleme

- Sıfırlar (7 tane): satır 0: sütun 1, 2; satır 1: sütun 0, 3; satır 2: sütun 1, 2; satır 3: sütun 2.
- Kuhn, satırları sırayla işler. Satır 0 → sütun 1. Satır 1 → sütun 0. Satır 2: sütun 1 dolu (satır 0'da); satır 0 başka sütun arar, sütun 2 boş: satır 0 → sütun 2, satır 2 → sütun 1. Satır 3: tek sıfırı sütun 2, dolu (satır 0'da); satır 0'ın başka seçeneği sütun 1 (satır 2'de); satır 2'nin başka seçeneği yok. Artan yol yok. *M* = {(0, 2), (1, 0), (2, 1)}, `|M| = 3 < 4`.

#### Adım 4: König örtüsü

- Eşlenmemiş satır: 3. Sıfırıyla sütun 2'ye geç; sütun 2'nin eşi satır 0. Satır 0'ın sıfırları sütun 1 ve 2; sütun 1 yeni, eşi satır 2. Satır 2'nin sıfırları (1, 2) zaten görüldü. *Z*: satırlar {3, 0, 2}, sütunlar {2, 1}.
- *K* = ulaşılmayan satırlar {1} ∪ ulaşılan sütunlar {1, 2}: 3 çizgi (satır 1, sütun 1, sütun 2). |*K*| = 3 = |*M*|: König. 7 sıfırın hepsi örtülü (satır 1 iki sıfırı, sütun 1 ve 2 ötekileri).

#### Adım 5: güncelleme

- Örtüsüz hücreler: satır {0, 2, 3} × sütun {0, 3}: `[2 3; 5 8; 4 1]`. *d* = 1.
- Örtüsüz hücrelerden 1 çıkar; iki kez örtülü hücrelere (satır 1 × sütun 1, 2) 1 ekle; bir kez örtülülere dokunma:

![Formül: A' = \begin{pmatrix} 1 & 0 & 0 & 2\\ 0 & 5 & 6 & 0\\ 4 & 0 & 0 & 7\\ 3 & 1 & 0 & 0 \end{pmatrix}.](gorsel/k5-form-03.png)

Potansiyeller: örtüsüz satırlar *u*₀, *u*₂, *u*₃ 1 artar: *u* = (4, 3, 2, 3); örtülü sütunlar *v*₁, *v*₂ 1 azalır: *v* = (3, −1, −1, 0).

- Dual hedef: Σ *u* = 12, Σ *v* = 1: toplam 13. Artış *d*(*n* − |*K*|) = 1·(4 − 3) = 1; 12 + 1 = 13. Eşitlik doğru.

#### Adım 6: ikinci tur

- Sıfırlar (8 tane): satır 0: 1, 2; satır 1: 0, 3; satır 2: 1, 2; satır 3: 2, 3. Kuhn: satır 0 → 1, satır 1 → 0, satır 2: sütun 1 dolu, satır 0 sütun 2'ye kayar, satır 2 → 1. Satır 3: sütun 2 dolu (satır 0'da); satır 0'ın sütun 1'i satır 2'de, satır 2'nin başka sütunu yok; yol yok; sonra sütun 3 boş: satır 3 → 3. *M* = {(0, 2), (1, 0), (2, 1), (3, 3)}, |*M*| = 4 = *n*. Biter.

#### Adım 7: sonuç ve doğrulama

- Atama [2, 0, 1, 3]: *c*₀₂ + *c*₁₀ + *c*₂₁ + *c*₃₃ = 3 + 6 + 1 + 3 = 13. Alt sınır: Σ *u* + Σ *v* = 13. Eşit: sertifika tamam, 13 en iyidir; açgözlünün 14'ü değildir.
- Tamamlayıcı gevşeklik: *A*′ matrisinde (0, 2), (1, 0), (2, 1), (3, 3) girdileri 0'dır; matrisin en küçüğü 0 (negatif yok): dual uygun.
- İkinci en iyi atama: [1, 0, 2, 3], 3 + 6 + 1 + 3 = 13. *A*′'de (0, 1), (1, 0), (2, 2), (3, 3) da sıfırdır. Eşitlik olduğundan iki en iyi atama vardır; kodun scipy'si bu ikincisini döndürür, algoritmanın kendi sürümü birincisini. İkisi de doğrudur. Bu nedenle testlerde atamayı değil toplam maliyeti karşılaştır.
- LP: kodun 4. bölümü *x*'in 0/1 olduğunu (değer 13), dual LP'nin de 13 verdiğini basar.

![4x4 örnekte ilk sıfır çizgesi, eşleme ve König örtüsü](gorsel/k5-sek-03.png)

*Şekil 3. Elle örneğin ilk turunda sıfır çizgesi (Adım 3, 4). Kalın yeşil çizgiler eşleme *M* = {(0, 2), (1, 0), (2, 1)}; satır 3 eşlenmemiştir. Turuncu düğümler König örtüsü *K*: satır 1, sütun 1, sütun 2. Yedi kenarın her birinin bir ucu turuncudur; eşleme kenarlarının her birinin tam bir ucu turuncudur (König ispatındaki özellik).*

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0018_macar_atama.py`. Çalıştırma (yalnız CPU; GPU kullanılmaz, kilit gerekmez):

```
asama-5\.venv-gpu\Scripts\python.exe -X utf8 asama-5\kod\0018_macar_atama.py > asama-5\kod\cikti\0018_cikti.txt
```

Ortam: Python 3.12, NumPy, SciPy (`linear_sum_assignment`, `linprog`), Matplotlib. Toplam süre yaklaşık 3-4 saniye. Tohum sabit (`default_rng(0)`).

**Parçalar, satır satır.**

- `kaba_kuvvet`: `itertools.permutations` ile *n*! permütasyon, en küçük maliyet ve kaç permütasyonda göründüğü. `acgozlu`: kalan en küçük girdiyi (`argmin`, eşitlikte ilki) seçer, satırı ve sütunu `inf` yapar.
- `maks_eslesme`: sıfır çizgesinde Kuhn artan yolları (özyinelemeli derinlik öncelikli arama); `konig_kapsama`: eşlenmemiş satırlardan sıfır kenarıyla sütuna, eşleme kenarıyla satıra geçen düğümler *Z*; örtü = ulaşılmayan satırlar + ulaşılan sütunlar.
- `macar_klasik`: satır ve sütun indirgeme, sonra döngü: eşleme, örtü, `assert` (çizgi sayısı = eşleme boyutu), *d*, güncelleme. *u*, *v* potansiyellerini de tutar (dual). Sıfır testi toleranslıdır (`TOL = 1e-9`).
- `macar_n3`: en kısa artan yol, potansiyellerle (Bölüm 7). `minv`, `yol`, `kul` dizileri NumPy ile vektörleştirilmiştir; `islem` sütun taraması sayacıdır (süre yerine donanımdan bağımsız ölçü). *n* > *m* ise devriğini alır.
- `kare_dolgu`: sıfır sabitli sahte satırlar. `yasakla`: eşik üstü girdiler *M* olur. `iou`: (*x*₁, *y*₁, *x*₂, *y*₂) kutuları.
- Bölüm 4: `linprog` ile birincil LP (`highs-ds`, simpleks: köşe çözümü verir) ve dual LP; 300 matriste *u*ᵢ + *v*ⱼ ≤ *c*ᵢⱼ ihlali, eşlenen girdilerde |*A*|, |Σ *u* + Σ *v* − maliyet|.
- Bölüm 5-6: 600 rastgele kare matriste (yarısı tam sayı, yarısı gerçel) iki sürümün maliyeti scipy ile karşılaştırılır; *n* ≤ 7'de kaba kuvvetle; dikdörtgen `n < m` için dolgu; *M* ∈ {1; 1,2; 10; 10⁶} taraması.
- Bölüm 7: SORT örneği (4 iz, 3 tespit, 1 − IoU, IOUₘᵢₙ = 0,3, bu değer ders örneği için seçilmiştir; makale değeri bir parametre olarak bırakır); DETR benzeri (6 sorgu × 3 gerçek nesne) maliyet matrisi −*p̂* + 5 ℓ₁ (ağırlık 5 ders örneği için seçilmiştir; GIoU Ders 0019'dadır), satır sırası karıştırılınca toplamın değişmediği.
- Bölüm 8: *n* ∈ {25, 50, 100, 200, 400} için işlem sayısı ve süre; log-log eğim; *c*ᵢⱼ = *i*·*j* matrisi; 2000 rastgele 8×8 matriste açgözlü / en iyi oranı.

**Çıktı** (`asama-5/kod/cikti/0018_cikti.txt`, birebir):

```
=== 1. Kaba kuvvet ===
n =  4: n! = 24
n =  8: n! = 40.320
n = 10: n! = 3.628.800
n = 12: n! = 479.001.600
n = 20: n! = 2.432.902.008.176.640.000
n = 7: kaba kuvvet    0.015 sn, maliyet 83; scipy 0.031 ms, maliyet 83
n = 8: kaba kuvvet    0.127 sn, maliyet 186; scipy 0.020 ms, maliyet 186
n = 9: kaba kuvvet    1.182 sn, maliyet 146; scipy 0.019 ms, maliyet 146

=== 2. Açgözlü eşleme karşı örneği ===
maliyet matrisi:
[[8 3 3 6]
 [6 7 8 3]
 [9 1 1 9]
 [9 3 2 3]]
24 permütasyon; en küçük maliyet 13, bu maliyetli permütasyon sayısı 2
en iyi atama (satır -> sütun): [1, 0, 2, 3] maliyet 13
açgözlü atama (satır -> sütun): [0, 3, 1, 2] maliyet 14
24 permütasyonun maliyetleri (sıralı): [13, 13, 14, 15, 15, 16, 16, 16, 17, 18, 19, 20, 20, 21, 22, 23, 23, 24, 24, 26, 26, 28, 28, 29]

=== 3. Macar algoritması, 4x4 ===
satır indirgeme sonrası (satır en küçükleri: [3, 3, 1, 2] )
[[5 0 0 3]
 [3 4 5 0]
 [8 0 0 8]
 [7 1 0 1]]
sütun indirgeme sonrası (sütun en küçükleri: [3, 0, 0, 0] )
[[2 0 0 3]
 [0 4 5 0]
 [5 0 0 8]
 [4 1 0 1]]
sıfır sayısı 7, en büyük eşleme 3, en az çizgi 3 (satır [1], sütun [1, 2])
güncelleme 1: kapsanmayanların en küçüğü d = 1; dual hedef 13
[[1 0 0 2]
 [0 5 6 0]
 [4 0 0 7]
 [3 1 0 0]]
sıfır sayısı 8, en büyük eşleme 4, en az çizgi 4 (satır [0, 1, 2, 3], sütun [])
son sıfır çizgesinde mükemmel eşleme (satır -> sütun): [2, 0, 1, 3]
maliyet 13 | u = [4, 3, 2, 3] v = [3, -1, -1, 0] | toplam u + v = 13 | güncelleme sayısı 1
indirgenmiş maliyet c_ij - u_i - v_j (son):
[[1 0 0 2]
 [0 5 6 0]
 [4 0 0 7]
 [3 1 0 0]]
en küçüğü 0.0 (>= 0: dual uygun); eşlenen girdilerin toplamı 0

=== 4. Doğrusal programlama biçimi ===
LP en iyi değeri 13.0 | x (0/1 mi?):
[[0. 1. 0. 0.]
 [1. 0. 0. 0.]
 [0. 0. 1. 0.]
 [0. 0. 0. 1.]]
200 rastgele matriste (n=3..8) LP köşe çözümü tam sayılı: 200/200
dual LP en iyi değeri 13.0 (birincil LP: 13.0 )
300 rastgele matriste: en büyük dual ihlali 1.3e-15, eşlenen girdide |c - u - v| en çok 1.3e-15, |sum u + sum v - maliyet| en çok 1.1e-14

=== 5. Rastgele matrislerde karşılaştırma ===
600 rastgele kare matris (n = 2..24, yarısı tam sayı, yarısı gerçel):
  potansiyel sürümü = scipy: 600/600, en büyük fark 5.7e-14
  klasik sürüm      = scipy: 600/600, en büyük fark 5.7e-14
  klasik sürümde matris güncellemesi: ortalama 5.66, en çok 25
  kaba kuvvetle (n = 2..7) aynı maliyet: 200/200

=== 6. Dikdörtgen matris ve yasaklama ===
200 dikdörtgen matriste (n < m) dolgulu klasik ve doğrudan potansiyel sürümü scipy ile aynı: 200/200
6x3 matris (satır > sütun): atanan satır sayısı 3 | maliyet 29.0 | scipy 29.0

yasaklama: 3x3, eşik 0,7 (üstü yasak, özgün maliyet 0,9)
  yasaklamadan (özgün maliyetle) çözüm: tutulan eşleşme [(0, 1)], toplam 1.9
  M =         1: B toplamı       2.1000, tutulan eşleşme [(0, 1)], gerçek maliyet 0.1
  M =       1.2: B toplamı       2.4000, tutulan eşleşme [(0, 0), (1, 1)], gerçek maliyet 1.2
  M =        10: B toplamı      11.2000, tutulan eşleşme [(0, 0), (1, 1)], gerçek maliyet 1.2
  M =     1e+06: B toplamı 1000001.2000, tutulan eşleşme [(0, 0), (1, 1)], gerçek maliyet 1.2
  np.inf ile scipy hatası: cost matrix is infeasible

=== 7. SORT maliyeti ve DETR eşleme maliyeti ===
IoU (4 iz x 3 tespit):
[[0.783 0.    0.   ]
 [0.    0.762 0.   ]
 [0.    0.    0.   ]
 [0.    0.    0.   ]]
atama (iz -> tespit): [(0, 0), (1, 1), (2, 2)]
IoU >= 0.3 olanlar tutulur: [(0, 0), (1, 1)] | toplam maliyet 0.4552
potansiyel sürümü aynı atama: True

DETR örneği: 6 sorgu x 3 gerçek nesne, eşleme maliyeti matrisi (6, 3)
sorgu -> gerçek nesne (scipy): {1: 2, 2: 1, 4: 0} toplam 3.790319
potansiyel sürümü            : {1: 2, 2: 1, 4: 0} toplam 3.790319 (satırlar sorgudur: macar_n3 devriği alır)
sorguların sırası karıştırılınca toplam maliyet aynı: 200/200 (permütasyon değişmezliği)

=== 8. Ölçek ===
n =  25: sütun taraması         1942, süre   0.001 sn, işlem/n^3 = 0.124
n =  50: sütun taraması        13383, süre   0.004 sn, işlem/n^3 = 0.107
n = 100: sütun taraması        63833, süre   0.010 sn, işlem/n^3 = 0.064
n = 200: sütun taraması       366467, süre   0.028 sn, işlem/n^3 = 0.046
n = 400: sütun taraması      2245600, süre   0.100 sn, işlem/n^3 = 0.035
log-log eğim: işlem sayısı 2.51, süre 1.56 (rastgele maliyette; en kötü durum 3)
n =  25: C_ij = i*j için sütun taraması       8125, işlem/n^3 = 0.520
n =  50: C_ij = i*j için sütun taraması      63750, işlem/n^3 = 0.510
n = 100: C_ij = i*j için sütun taraması     505000, işlem/n^3 = 0.505
n = 200: C_ij = i*j için sütun taraması    4020000, işlem/n^3 = 0.502

2000 rastgele 8x8 (U[0,1]) matris: açgözlü en iyi değil 1805/2000; maliyet oranı ortalama 1.328, en büyük 2.473

şekil: 0018_macar_sonuc.png
toplam süre 4 s
```

**Okuma.**

- **Bölüm 1-2.** *n* = 8 → 9: kaba kuvvet 0,127 s → 1,182 s (9,3 kat, 9!/8! = 9'a yakın); scipy yaklaşık 0,02 ms. Elle örnekte en iyi 13 (iki permütasyon), açgözlü 14; elle hesap (Adım 1) birebir aynı.
- **Bölüm 3.** Satır en küçükleri (3, 3, 1, 2), sütun en küçükleri (3, 0, 0, 0), ilk sıfır çizgesi 7 sıfır, eşleme 3, örtü satır 1 ve sütun 1, 2; *d* = 1; dual 13; ikinci turda 8 sıfır, eşleme 4. Elle örnekle (Adım 2-6) birebir aynı. *u* = (4, 3, 2, 3), *v* = (3, −1, −1, 0), Σ *u* + Σ *v* = 13 = maliyet.
- **Bölüm 4.** LP değeri 13, *x* tam sayılı; 200 rastgele matriste simpleks köşesi her zaman 0/1 (Birkhoff–von Neumann). Dual LP 13. Potansiyel sürümünün (*u*, *v*) çıktısı 300 matriste dual uygunluğu, eşlenen girdilerde sıfırı ve Σ *u* + Σ *v* = maliyet eşitliğini 10⁻¹⁴ mertebesinde sağlar: tamamlayıcı gevşeklik ölçülmüştür.
- **Bölüm 5.** İki sürüm 600/600 matriste scipy ile aynı toplam maliyeti verir (en büyük fark 5,7×10⁻¹⁴); kaba kuvvetle 200/200. Klasik sürümde |*K*| = |*M*| iddiası hiç bozulmadı. Güncelleme sayısı ortalama 5,66, en çok 25 (*n* ≤ 24): 2*n*² sınırından çok küçük.
- **Bölüm 6.** Dolgulu klasik sürüm ve doğrudan dikdörtgen sürüm scipy ile 200/200 eşleşir. 6×3 matriste 3 satır atanır. Yasaklama: Yasaklamadan (özgün 0,9 maliyetle) çözüm toplam 1,9 ve tek uygun eşleşme; *M* = 1'de tek eşleşme (0,1), *M* = 1,2'de iki eşleşme (1,2); eşik *M* > 1,1 (Bölüm 9, adım 4). `np.inf` bu matriste uygun tam atama bulunmadığından scipy hatası verir.
- **Bölüm 7.** SORT örneğinde 4 iz 3 tespit: matris 4×3; atama 3 çift verir, üçüncü çiftin IoU'su 0 olduğundan IoU eşiği onu atar; 2 eşleşme kalır, toplam maliyet 0,4552. DETR örneğinde 6 sorgudan 3'ü eşleşir; üç sorgu `\varnothing` alır. Sorgu sırası 200 kez karıştırıldı, toplam hep aynı: permütasyon değişmezliği.
- **Bölüm 8.** *n* 16 kat (25 → 400) artınca sütun taraması 1942 → 2 245 600 (1156 kat): log-log eğim 2,51. Süre eğimi 1,56: küçük *n*'de NumPy çağrı yükü baskındır, bu yüzden süre eğimi işlem sayısı eğiminden küçük çıkar. *c*ᵢⱼ = *i*·*j*'de işlem sayısı ≈ 0,50 *n*³: *n*³ üst sınırı gerçekçidir. Açgözlü 2000 matrisin 1805'inde (%90,3) en iyi değildir; ortalama maliyet oranı 1,328, en kötü 2,473.

![Sol: açgözlü maliyetin en iyi maliyete oranının histogramı. Sağ: sütun taraması sayısı n'ye göre, log-log eksen, n^2 ve n^3 referansları](gorsel/k5-sek-04.png)

*Şekil 4. Sol: 2000 rastgele 8×8 matriste açgözlü maliyetin en iyi maliyete oranı (1'in sağında kalan her şey kayıptır). Sağ: Macar sürümünün işlem sayısı *n*'ye göre (iki eksen logaritmik); noktalı *n*², kesikli *n*³ referansıdır. Rastgele maliyette eğim 2,51'dir; en kötü durum *n*³ çizgisini aşmaz.*

### Sık yapılan hatalar

**Hata 1: Maksimizasyonu minimizasyon gibi çözmek.** Belirti: DETR benzeri bir eşlemede en kötü çiftler seçilir ya da IoU en büyük olması gerekirken en küçük çiftler eşleşir. Neden: Macar algoritması maliyeti en küçükler. Skor ya da IoU gibi büyük iyidir. Düzeltme: maliyeti *c* = 1 − IoU ya da *c* = −skor yap (DETR −*p̂* kullanır); scipy'de `maximize=True` da vardır. Negatif maliyet sorun değildir (Bölüm 5, adım 1: sabit ekleme değişmezliği); yalnız yasaklama önermesi (Bölüm 9) *c* ≥ 0 ister, bu yüzden önce *c* − min *c* ile kaydır.

**Hata 2: Yasaklamak için çok küçük ya da çok büyük M.** Belirti: eşleşen çift sayısı beklenenden az; ya da hiç sonuç yok (hata). Neden: *M* uygun maliyetlerin toplamından küçükse yasaklı çiftler ucuz görünür (kodda *M* = 1,0: tek eşleşme, *M* = 1,2: iki). *M* = ∞ ile uygun tam atama yoksa scipy `cost matrix is infeasible` hatası verir. *M* ∼ 10¹⁵ gerçel sayı duyarlığını bozar. Düzeltme: *M* > *n* *c*ₘₐₓ (Bölüm 9) ve makul büyüklük; sonra *M* içeren eşleşmeleri at.

**Hata 3: Eşiği çözümden önce ya da hiç uygulamamak.** Belirti: izler birbirinden çok uzak tespitlerle eşleşir; kimlik değişimi (ID switch) artar. Neden: Macar algoritması min(*n*, *m*) çift atar; maliyet ne olursa olsun, hiçbir çift "yeter kadar yakın değil" demez. SORT örneğinde iz 2 ile tespit 2'nin IoU'su 0'dır ama atama onları eşler. Düzeltme: ya çözümden sonra IoU `< IOU_(min)` eşleşmeleri at (SORT §3.3) ya da yasakla ve çöz (Bölüm 9). İkisi aynı sonucu vermeyebilir: yasaklamak, uygun çiftleri kaçırmayı önler.

**Hata 4: Her satırda argmin almak.** Belirti: iki tahmin aynı gerçek nesneyi alır; "bire bir" bozulur. Neden: satır başına en küçük sütun seçmek çoktan-bire atamadır (Ders 0015'in çapa kuralı gibi). Bire bir kısıtı yalnız permütasyon seçimiyle sağlanır. Satır sırasına göre açgözlü ("sıradaki satır boş sütunlardan en ucuzunu alır") de en iyi değildir ve satır sırasına bağlıdır: DETR'in permütasyon değişmezliği bozulur. Kodda 2000 matrisin 1805'inde açgözlü en iyi değildir.

**Hata 5: Dikdörtgen matriste yön karıştırmak.** Belirti: eğitimde bazı tahminler hiç kayıp almaz ya da bazı gerçek nesneler atlanır. Neden: *n* tahmin, *m* nesne ve *n* > *m* ise *n* − *m* tahmin eşlenmez ve "nesne yok" olur (DETR §3.1: `\varnothing`). `n < m` ise bazı nesneler eşlenmez: DETR'de bu olmamalıdır (tahmin sayısı nesne sayısının üstündedir). scipy `(satır_ind, sütun_ind)` döndürür, uzunluk min(*n*, *m*). Düzeltme: hangi eksenin tahmin, hangisinin gerçek nesne olduğunu yaz; eşlenmeyenleri `\varnothing` hedefiyle işle.

**Hata 6: Atama aynı olacak sanmak.** Belirti: iki kütüphane (ya da iki sürüm) farklı eşleme verir; birim test patlar. Neden: eşit maliyetli birden çok en iyi atama olabilir (elle örnekte iki tane: [2, 0, 1, 3] ve [1, 0, 2, 3]). Hangisinin döndüğü algoritmaya, satır sırasına ve eşitlik bozma kuralına bağlıdır. Düzeltme: testte toplam maliyeti karşılaştır, atamayı değil. DETR'de eşitlik pratikte az görülür (gerçel maliyet), ama sıfır maliyetli dolgu sütunlarında sık görülür.

**Hata 7: Sıfırı == 0 ile sınamak.** Belirti: klasik sürüm sonsuz döngüye girer ya da yanlış sayıda sıfır sayar. Neden: gerçel sayılarla çıkarma ve toplama sıfırı tam 0 yapmayabilir (10⁻¹⁶). Düzeltme: `abs(A) < tol` (kodda 10⁻⁹); maliyetleri tam sayıya ölçekle; *O*(*n*³) potansiyel sürümü sıfır sınaması yapmaz, bu yüzden gerçel maliyetlerde daha dayanıklıdır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bu dersin 4×4 elle örneğinde satır ve sütun indirgemeden sonra Σᵢ *u*ᵢ + Σⱼ *v*ⱼ kaçtır ve bu sayı ne anlama gelir?

a) 13: en iyi atamanın maliyeti

b) 12: hiçbir atamanın altına inemeyeceği alt sınır

c) 9: yalnız satır en küçüklerinin toplamı, alt sınır değil

d) 14: açgözlü atamanın maliyeti

**Soru 2.** *n* = 10 ve sıfır çizgesinde en büyük eşleme 7 olsun. König örtüsü 7 çizgidir; örtüsüz hücrelerin en küçüğü *d* = 2,5. Güncellemeden sonra dual hedef Σ *u* + Σ *v* ne kadar artar?

a) 2,5

b) 17,5

c) 25

d) 7,5

**Soru 3.** SORT benzeri bir ilişkilendirmede en çok *n* = 5 eşleşme olabilir; uygun çiftlerin maliyeti (1 − IoU, IoU ≥ 0,3) en çok *c*ₘₐₓ = 0,7. Yasaklı girdiler büyük bir *M* ile değiştirilecek. Hangi *M* önermenin (Bölüm 9) yeterli koşulunu sağlar?

a) *M* = 0,7

b) *M* = 3,5

c) *M* = 3,6

d) *M* = ∞ (`np.inf`), her durumda güvenli

**Soru 4.** Macar algoritmasının *O*(*n*³) sürümünü *n* = 200'den *n* = 400'e çıkarıyorsun. En kötü durum sınırına göre işlem kaç kat artar?

a) 8 kat

b) 2 kat

c) 4 kat

d) 16 kat

**Soru 5.** Atama problemi neden bir tam sayılı programlama problemi gibi zor değildir? Doğrusal programlama gevşetmesi (*x*ᵢⱼ ≥ 0) neden zaten tam sayılı bir çözüm verir?

a) Çünkü maliyetler tam sayı olduğunda simpleks yöntemi sonucu yuvarlar

b) Çünkü gevşetilmiş kısıt kümesi boş kümedir

c) Çünkü uygun küme çift stokastik matrislerdir ve uç noktaları permütasyon matrisleridir (Birkhoff–von Neumann); doğrusal amaç bir uç noktada en küçük olur

d) Çünkü Macar algoritması LP'yi yuvarlayarak çözer

### Kendin yap

1. **Elle Macar, 3×3.** `C = [4 3 7; 1 2 2; 4 2 7]`. (a) Satır ve sütun indirgemeyi yap; *u*, *v* ve ilk alt sınırı yaz. (b) Sıfır çizgesinde en büyük eşlemeyi, *K*'yı ve *d*'yi bul; güncelle. (c) Son atamayı, maliyetini ve açgözlü atamanın maliyetini ver. **Cevap:**  (a) Satır en küçükleri *u* = (3, 1, 2). Çıkar: `[1 0 4; 0 1 1; 2 0 5]`. Sütun en küçükleri *v* = (0, 0, 1). Çıkar: `A = [1 0 3; 0 1 0; 2 0 4]`. Alt sınır Σ *u* + Σ *v* = 6 + 1 = 7. (b) Sıfırlar: (0, 1), (1, 0), (1, 2), (2, 1). En büyük eşleme 2: örneğin (0, 1), (1, 0) ya da (1, 0), (2, 1); satır 0 ve 2'nin tek sıfırı sütun 1'dir, ikisi birden eşlenemez. *K*: satır 1 ve sütun 1 (2 çizgi). Örtüsüz hücreler satır {0, 2} × sütun {0, 2}: `[1 3; 2 4]`; *d* = 1. Örtüsüz hücrelerden 1 çıkar, (satır 1, sütun 1)'e 1 ekle: `A' = [0 0 2; 0 2 0; 1 0 3]`. *u* = (4, 1, 3), *v* = (0, −1, 1). Dual hedef 8 + 0 = 8 = 7 + 1·(3 − 2). (c) *A*′'de sıfırlar (0, 0), (0, 1), (1, 0), (1, 2), (2, 1); mükemmel eşleme (0, 0), (1, 2), (2, 1): 4 + 2 + 2 = 8. Alt sınır 8 ile eşit: en iyi 8. Açgözlü: en küçük *c*₁₀ = 1; sonra satır 0, 2 ve sütun 1, 2: girdiler 3, 7, 2, 7; en küçük *c*₂₁ = 2; son *c*₀₂ = 7: toplam 10 > 8. (Kod, bu matrisi [0, 2, 1] ve 8 olarak bulur.)
2. **İzleme: yasaklama.** 3 iz ve 3 tespit; IoU matrisi `[0,62 0,10 0,00; 0,55 0,48 0,05; 0,00 0,20 0,25]`; IOUₘᵢₙ = 0,3. (a) Maliyeti 1 − IoU ile kur; toplam maliyeti en küçük atamayı bul. (b) IOUₘᵢₙ eşiğini uygula; hangi eşleşmeler kalır? (c) *M* için yeterli alt sınırı yaz. **Cevap:**  (a) Altı permütasyonun IoU toplamları: (0, 1, 2): 0,62 + 0,48 + 0,25 = 1,35; (0, 2, 1): 0,62 + 0,05 + 0,20 = 0,87; (1, 0, 2): 0,10 + 0,55 + 0,25 = 0,90; (1, 2, 0): 0,15; (2, 0, 1): 0,75; (2, 1, 0): 0,48. Maliyet = 3− IoU toplamı; en küçüğü 3 − 1,35 = 1,65: atama (0, 0), (1, 1), (2, 2). (b) IoU değerleri 0,62, 0,48, 0,25. `0,25 < 0,3`: üçüncü eşleşme reddedilir. Kalan: iz 0 ↔ tespit 0, iz 1 ↔ tespit 1; toplam maliyet 0,38 + 0,52 = 0,90. Tespit 2 yeni iz adayı, iz 2 kaybolma sayacını artırır. (c) Uygun çiftler (IoU ≥ 0,3): (0, 0) maliyet 0,38; (1, 0) maliyet 0,45; (1, 1) maliyet 0,52. (0, 0) ile (1, 0) aynı sütundadır; yalnız uygun çiftlerle en büyük eşleme `k^(⋆) = 2`: {(0, 0), (1, 1)}. Uygun maliyetler ≤ 0,7 (eşik); `M > k^(⋆) c_(max) = 2·0,7 = 1,4` yeter; pratik koşul *M* > *n* *c*ₘₐₓ = 3·0,7 = 2,1 (ör. *M* = 3). *M* = 3 ile çözüm {(0, 0), (1, 1)} ve yasaklı (2, 2) olur; *M* içeren çift atılınca (b)'deki sonuç çıkar: toplam 0,90.
3. **Kanıt: satıra sabit eklemek.** *C*′ = *C* + *α* *e*ₖ**1**ᵀ (yalnız *k*. satırın her girdisine *α* eklenmiş). (a) En iyi atamanın değişmediğini ispatla. (b) Bu gerçeğin Macar algoritmasındaki ve DETR'in `\varnothing` dolgusundaki rolünü yaz. **Cevap:**  (a) Her permütasyon *σ*, *k*. satırdan tam bir girdi alır: `Σ_i c′_(iσ(i)) = Σ_i c_(iσ(i)) + α`. Her atamanın maliyeti aynı sabit *α* kadar artar; sıralama ve en iyi *σ* değişmez. En iyi değer *α* kadar kayar. Sütun için aynıdır. (b) Satır ve sütun indirgeme tam bunu yapar: *c* → *c* − *u* − *v*, en iyi atama korunur, en iyi değer Σ *u* + Σ *v* kadar kayar (Bölüm 5, adım 1). DETR dolgusunda gerçek nesnelerle `\varnothing` sütunları eklenir ve `\varnothing` maliyeti tahmine bağlı olmayan sabittir; sabit sütunlar her mükemmel eşlemede aynı toplamı ekler, gerçek nesnelerin eşlemesi değişmez (Bölüm 8, adım 2).

**Medium yazısı fikri.** Başlık: "Tespitte bire bir eşleme: Macar algoritması ve neden açgözlü yetmez." Üç şekil: (1) Şekil 1'deki 2×2 karşı örnek; (2) Şekil 3'teki sıfır çizgesi ve König örtüsü; (3) Şekil 4'ün sağ paneli: işlem sayısı ve *n*³.

## Konu 6: DETR: küme tahmini ile tespit

### Önce hatırla

Ön koşul: [Ders 0018](0018-macar-algoritmasi-atama.html) (atama problemi, Macar algoritması, `\varnothing` dolgusu); [Ders 0008](0008-oz-dikkat-ve-vit.html) (öz-dikkat, çapraz dikkat, konum kodlaması); [Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html) (IoU, NMS); [Ders 0015](0015-faster-rcnn-iki-asamali-tespit.html) (çapalar, ℓ₁'li kutu kaybı). Cevaplamadan önce *Cevap*'ı açma.

**Soru 1.** Soru 1 ([Ders 0018](0018-macar-algoritmasi-atama.html)): *N* sorgu ve `M < N` gerçek nesne için maliyet matrisi *N*×*M*'dir. Atamayı kare bir problem yapmak için ne eklenir? Eklenen sütunların maliyeti neden eşlemeyi değiştirmez?

**Soru 2.** Soru 2 ([Ders 0008](0008-oz-dikkat-ve-vit.html)): Çapraz dikkatte sorgu, anahtar ve değer hangi diziden gelir? `N_q` sorgu ve *N*ₖ anahtar için dikkat matrisi hangi boyuttadır ve maliyeti ne olur?

**Soru 3.** Soru 3 ([Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html) ve [0015](0015-faster-rcnn-iki-asamali-tespit.html)): Çapa tabanlı bir tespitçide aynı nesne için neden birçok kutu çıkar ve NMS bunu nasıl çözer? Bu çözümün iki zayıflığı nedir?

### Neden gerekli

Ders 0014-0017'deki tespitçilerde bir nesne için birçok aday vardır: çapalar, bölge önerileri, ızgara hücreleri. Aday sayısını bire indirmek için elle tasarlanmış üç parça gerekir: çapa kümesi (ölçek, oran, adım), gerçek kutuyu çapaya atayan kural (IoU eşikleri) ve NMS. Her parça bir hiperparametredir ve görüntü kümesine göre ayarlanır.

DETR (Carion ve ark., 2020) üçünü kaldırır. Model sabit sayıda (*N* = 100) tahmin üretir. Eğitimde tahminler gerçek nesnelere bire bir eşlenir; eşleşmeyenin hedefi "nesne yok" olur. Bire bir kısıt çift kutuyu *kayıpla* cezalandırır: aynı nesneyi iki tahmin sararsa biri `\varnothing` hedefini alır. Çıkarımda NMS gerekmez. Bu dersin sorusu: tespiti bir **küme tahmini** olarak kurmak neden çalışır, kaybı nasıl yazılır ve nerede takılır?

- **Sadelik.** Çapa, eşik ve NMS yok. Kutu doğrudan normalize `(c_x, c_y, w, h)` olarak tahmin edilir. Aynı mimari panoptik bölütlemeye genelleşir (makale özeti).
- **Bedel.** Aynı COCO doğruluğuna (42,0 AP, ResNet-50) DETR 500 epoch ve yaklaşık 2000 GPU saati ister; güçlendirilmiş Faster R-CNN-FPN 109 epoch ve 380 saat (Deformable DETR, Tablo 1). Küçük nesnede DETR geridedir: `AP_S` 20,5 ve 26,6.
- **Bu dersten sonrası.** Ders 0020 bu bedeli düşüren hat boyunca gider: RT-DETR, D-FINE, RF-DETR. Hepsi bu dersin eşleme ve kayıp çerçevesini kullanır. Önce çerçeveyi sağlam kur.

### Sezgi

**Tespit = sınıf etiketi ve kutu çiftlerinden oluşan bir küme.** Küme sırasızdır. Tahminin kaçıncı çıkış olduğu bir anlam taşımaz; bu yüzden kayıp çıkış sırasına değişmez olmalıdır. Şekil 1'de yol: CNN öznitelik haritası, kodlayıcı, 100 nesne sorgusu, çözücü, 100 çift (sınıf, kutu). Her sorgu bir "yuva"dır: "bu görüntüde bir nesne var mı, neredeyse nerede?"

![DETR mimarisi: görüntü, CNN, kodlayıcı, çözücü ve 100 tahmin](gorsel/k6-sek-01.png)

*Şekil 1. DETR akışı (makale Şekil 2, §3.2). Çözücü her katmanda 100 sorguyu aynı anda işler; son çıktı ortak bir FFN ile sınıf ve kutuya dönüşür. Kayıp, çıkış kümesini gerçek nesne kümesiyle Macar algoritmasıyla eşleyerek kurulur.*

**Eşleme neden gerekir?** Çıkış 100 yuvadır; hangi yuvanın hangi nesneye bakacağını kimse söylemez. Çapalarda kural sabittir ("en çok örtüşen çapa"). DETR'de kural, kaybı en küçük yapan bire bir atamadır: yuva-nesne maliyet matrisini kur, Macar algoritmasını çalıştır (Ders 0018), eşleşen çiftlerde sınıf ve kutu kaybını hesapla, eşleşmeyenleri `\varnothing`'e it. Şekil 2 bu yapıyı 4 sorgu ve 2 nesne için gösterir.

![4 sorgu, 2 nesne ve iki boş hedef arasında bire bir eşleme](gorsel/k6-sek-02.png)

*Şekil 2. Bire bir eşleme (örnek, elle hesapta ve kodda aynı). q0↔g0 ve q2↔g1 eşleşir. q1, g0'a çok yakın bir kutu önerdiği halde eşleşmez; hedefi `\varnothing` olur ve model bu çift tahmini bastırmayı öğrenir. Bu, NMS'in eğitim zamanına taşınmış hâlidir.*

**Çift tahmin neden bastırılır?** q1 de nesneyi bulmuş olabilir. Ama g0 yalnız bir sorguya eşlenir; q1 hedefi `\varnothing` olunca `−log p̂_1(\varnothing)` büyür ve model "g0'ı q0 aldıysa ben boş kalmalıyım" diye öğrenir. Bunu yapabilmek için sorguların birbirini görmesi gerekir: çözücünün öz-dikkati (sorgular arası) bu iş içindir. Makale bunu doğrular: ilk çözücü katmanın çıktısında NMS doğruluğu artırır, ikinci ve sonraki katmanlarda yarar azalır; son katmanda NMS gerçek tespiti siler (§4, ablasyonlar, "Number of decoder layers"). Bu dersin kodu aynı olguyu kendi ölçümünle çıkarır.

**Deforme dikkat sezgisi.** Kodlayıcı öz-dikkati her konumu her konuma bağlar: *HW*×*HW* çift. Yüksek çözünürlük (küçük nesne için) bunu karesel büyütür. Deforme dikkat her sorgu için yalnız *K* = 4 nokta örnekler; noktaların yeri sorgudan öğrenilir (Şekil 3).

![Tam dikkat tüm konumlara, deforme dikkat yalnız dört örnekleme noktasına bakar](gorsel/k6-sek-03.png)

*Şekil 3. Tam dikkat (sol) tüm konumlara bakar; deforme dikkat (sağ) referans noktanın çevresinde öğrenilmiş ofsetlerle yalnız *K* noktayı örnekler (Deformable DETR, Şekil 2). Noktalar kesirli konumdadır; değerler bilineer enterpolasyonla alınır.*

### Matematik: adım adım

**Gösterim.** *N* = 100 sorgu sayısı; *K* sınıf sayısı, `\varnothing` bir (*K* + 1). sınıf. Bir görüntüde *M* ≤ *N* gerçek nesne vardır: *y*ⱼ = (*c*ⱼ, *b*ⱼ), *c*ⱼ ∈ {1, …, *K*}, `b_j = (c_x, c_y, w, h) ∈ [0, 1]^4` (merkez ve boyut, görüntü boyutuna bölünmüş). Tahmin *i* için model *p̂*ᵢ ∈ Δᴷ (*K* + 1 sınıf üzerinde softmax) ve *b̂*ᵢ ∈ [0, 1]⁴ verir. Kaynak: DETR (2005.12872) §3.1, denklem (1) ve (2); Deformable DETR (2010.04159) §3 ve §4.1.

#### 1. Küme tahmini ve bire bir eşleme

![Türetme kartı: 1. Küme tahmini ve bire bir eşleme](gorsel/k6-tur-01.png)

*Türetme kartı: Küme tahmini ve bire bir eşleme (adımlar numaralı).*

#### 2. Kutu kaybı: ℓ₁ ve GIoU

![Türetme kartı: 2. Kutu kaybı: ℓ₁ ve GIoU](gorsel/k6-tur-02.png)

*Türetme kartı: Kutu kaybı: ℓ₁ ve GIoU (adımlar numaralı).*

#### 3. Macar kaybı

![Türetme kartı: 3. Macar kaybı](gorsel/k6-tur-03.png)

*Türetme kartı: Macar kaybı (adımlar numaralı).*

#### 4. Mimari ve boyutlar

![Türetme kartı: 4. Mimari ve boyutlar](gorsel/k6-tur-04.png)

*Türetme kartı: Mimari ve boyutlar (adımlar numaralı).*

#### 5. Yavaş yakınsama ve küçük nesne zayıflığı

![Türetme kartı: 5. Yavaş yakınsama ve küçük nesne zayıflığı](gorsel/k6-tur-05.png)

*Türetme kartı: Yavaş yakınsama ve küçük nesne zayıflığı (adımlar numaralı).*

#### 6. Deforme dikkat (Deformable DETR)

![Türetme kartı: 6. Deforme dikkat (Deformable DETR)](gorsel/k6-tur-06.png)

*Türetme kartı: Deforme dikkat (Deformable DETR) (adımlar numaralı).*

#### 7. Gürültülü sorgular ve atama biçimleri (DN-DETR, DINO)

![Türetme kartı: 7. Gürültülü sorgular ve atama biçimleri (DN-DETR, DINO)](gorsel/k6-tur-07.png)

*Türetme kartı: Gürültülü sorgular ve atama biçimleri (DN-DETR, DINO) (adımlar numaralı).*

### Elle örnek

Dört sorgu, üç sınıf (A, B, C) ve `\varnothing`; iki gerçek nesne. Kodun 3. bölümü bu sayıları aynen basar.

![Tablo](gorsel/k6-tab-01.png)

Gerçek nesneler: *g*₀ = (A; 0,31; 0,41; 0,22; 0,30), *g*₁ = (B; 0,68; 0,60; 0,30; 0,40). Ağırlıklar `λ_(sınıf) = 1`, `λ_(ℓ_1) = 5`, *λ*ᵢₒᵤ = 2.

#### Adım 1: konum kodlaması (küçük ızgara)

- *H* = 2, *W* = 3, *d* = 8 (eksen başına 4 kanal): `T^(2⌊i/2⌋/4)` = (1, 1, 100, 100).
- Satır 0, sütun 0: *ỹ* = 2*π*·1/2 = *π*; *x̃* = 2*π*·1/3 = 2,0944. Kanallar: sin *π* = 0, cos *π* = −1, sin(*π*/100) = 0,0314, cos(*π*/100) = 0,9995; sonra sin 2,0944 = 0,866, cos 2,0944 = −0,5, sin(0,0209) = 0,0209, cos(0,0209) = 0,9998. Kod: `[0,0; -1,0; 0,0314; 0,9995; 0,866; -0,5; 0,0209; 0,9998]`.
- Satır 1, sütun 2: *ỹ* = *x̃* = 2*π* (ızgaranın son konumu hep 2*π*): sin 2*π* = 0, cos 2*π* = 1, sin(2*π*/100) = 0,0628, cos(2*π*/100) = 0,998; iki eksen aynı değerleri alır.

#### Adım 2: GIoU

- *b* = (0,5; 0,5; 0,4; 0,4) ve *b̂* = (0,6; 0,6; 0,4; 0,4). *xyxy*: (0,3; 0,3; 0,7; 0,7) ve (0,4; 0,4; 0,8; 0,8). Alanlar 0,16 ve 0,16. Kesişim [0,4; 0,7]² = 0,3×0,3 = 0,09. Birleşim 0,16 + 0,16 − 0,09 = 0,23. IoU = 0,09/0,23 = 0,3913.
- Kapsayan kutu *C* = [0,3; 0,8]², alan 0,25. Ceza terimi (0,25 − 0,23)/0,25 = 0,08. GIoU = 0,3913 − 0,08 = 0,3113; `L_(iou) = 0,6887`; ℓ₁ = 0,1 + 0,1 + 0 + 0 = 0,2.
- Ayrık kutular (boyut 0,2; merkezler 0,5 ve 0,5 + *d*): *d* = 0,5: *C* genişliği 0,7, yüksekliği 0,2; alan 0,14; birleşim 0,08; GIoU = 0 − 0,06/0,14 = −0,4286. *d* = 0,7: −0,5556; *d* = 1,0: −0,6667. IoU hepsinde 0'dır; GIoU uzaklıkla azalır, yani gradyan taşır.

#### Adım 3: eşleme maliyeti, bir girdi elle

- Çift (q0, *g*₀): −*p̂*₀(*A*) = −0,7. ℓ₁ = 0,01 + 0,01 + 0,02 + 0 = 0,04.
- GIoU: tahmin *xyxy* (0,20; 0,25; 0,40; 0,55), alan 0,06; gerçek (0,20; 0,26; 0,42; 0,56), alan 0,066. Kesişim 0,20×0,29 = 0,058. Birleşim 0,068. IoU = 0,8529. Kapsayan (0,20; 0,25; 0,42; 0,56), alan 0,22×0,31 = 0,0682; ceza (0,0682 − 0,068)/0,0682 = 0,0029; GIoU = 0,8500.
- Maliyet: 1·(−0,7) + 5·0,04 + 2·(−0,85) = −0,7 + 0,2 − 1,7 = −2,2. Kod: *C*₀₀ = −2,2.
- Tam matris (kod, 4 × 2): `C = [−2,2 4,761; −1,4667 3,8993; 4,6902 −2,45; 3,3878 2,4374]`. q1 de *g*₀'a çok yakındır (−1,4667).

#### Adım 4: Macar eşlemesi

- Satır bazlı `argmin` q0 ve q1'i aynı *g*₀'a yollar: bire bir bozulur (Ders 0018, hata 4).
- 12 olası (*g*₀'ın sorgusu, *g*₁'in sorgusu) çifti. En küçükleri: (q0, q2): −2,2 − 2,45 = −4,65; (q1, q2): −1,4667 − 2,45 = −3,9167; (q0, q3): 0,2374; (q3, q2): 0,9378. En iyi *σ̂*: *g*₀ ← q0, *g*₁ ← q2; toplam −4,65. Ders 0018 `macar_n3` ve `scipy` aynı atamayı ve aynı toplamı verir. q1 ve q3 eşleşmez: hedefleri `\varnothing`.
- `\varnothing` sütunlarını sabit 0 ya da 7 ile doldurmak ve `L_(iou) = 1 − GIoU` kullanmak (her girdiye +2) eşlemeyi değiştirmez (kod: üçü de `True`).

#### Adım 5: Macar kaybı

- Hedefler: q0 → A, q2 → B, q1 `→ \varnothing`, q3 `→ \varnothing`.
- Sınıf terimi: −ln 0,7 = 0,3567 (q0), −ln 0,8 = 0,2231 (q2); `\varnothing` terimleri: 0,1·(−ln 0,25) = 0,1386 (q1), 0,1·(−ln 0,7) = 0,0357 (q3). Toplam 0,3567 + 0,2231 + 0,1386 + 0,0357 = 0,7541.
- Kutu terimleri: ℓ₁ toplamı 0,04 + 0,02 = 0,06; Σ(1 − GIoU) = 0,15 + 0,125 = 0,275.
- Toplam (nesne sayısı *M* = 2'ye bölünmüş): (0,7541 + 5·0,06 + 2·0,275)/2 = 1,6041/2 = 0,8020.
- Normalleştirme farkı: PyTorch ağırlıklı ortalama 0,7541/2,2 = 0,3428 (hedeflerin ağırlıkları toplamı 1 + 1 + 0,1 + 0,1 = 2,2); makalenin *M*'ye bölmesi 0,3771. Aynı örnekte sınıf kaybı bu iki yolla yaklaşık %10 farklı.
- Permütasyon değişmezliği: sorgu sırası 200 kez karıştırıldı; toplam kayıpta en büyük sapma 0.

`\varnothing` ağırlığının etkisi: *N* = 100, 7 nesne, `\varnothing` tahminlerinde −log 0,7 olsun. Ağırlık 1'de `\varnothing` terimlerinin kayıptaki payı %93,0; 0,1'de %57,1. 0,1 ile bile `\varnothing` payı yarıdan büyüktür; ağırlık sorunu çözmez, yalnız hafifletir.

### Kod: sıfırdan ve önceden eğitilmiş DETR ile doğrulama

Dosya: `asama-5/kod/0019_detr_kume_tahmini.py`. Eşleme için Ders 0018'in `macar_n3` işlevini içe aktarır (0018 betiği modül düzeyinde kod çalıştırdığı için yalnız işlev tanımı `ast` ile alınır). GPU kullandığından kilitli çalıştırıcıyla koşulur:

```
asama-5\.venv-gpu\Scripts\python.exe -X utf8 araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe asama-5\kod\0019_detr_kume_tahmini.py > asama-5\kod\cikti\0019_cikti.txt
```

Ortam: Python 3.12, PyTorch 2.15 (cu132), torchvision, Transformers 5.x (`facebook/detr-resnet-50`), NumPy, SciPy, Matplotlib. Veri: `asama-5/veri/coco`, COCO val2017'nin ilk 100 görüntüsü (kimliğe göre sıralı, en az bir kalabalık olmayan nesnesi olanlar). Tohum sabittir. Toplam süre yaklaşık 26 saniye (model indirmesi hariç). Modelin eğitim kümesi COCO train'dir; val görüntüleri görülmemiştir.

**Parçalar, satır satır.**

- `sinus_konum`: 2B sinüs kodlaması NumPy ile sıfırdan; *y* ve *x* 2*π*'ye normalize edilir, çift kanal sin, tek kanal cos, önce *y* sonra *x* kanalları. HF `DetrSinePositionEmbedding` ile 3 boyutta, gerçek görüntünün öznitelik haritasında da karşılaştırılır.
- `giou_cift`: IoU, kapsayan kutu ve GIoU sıfırdan, çift çift (*N*×*M*). torchvision `generalized_box_iou` ile 1000 × 1000 çiftte karşılaştırılır.
- `maliyet_matrisi`: 1·(−*p̂*) + 5 ℓ₁ + 2 (−GIoU). `macar_kaybi`: eşleme (Ders 0018 `macar_n3`), hedef sınıf vektörü (eşlenmeyen `\varnothing`), `\varnothing` ağırlığı 0,1 ile sınıf kaybı toplamı, ℓ₁ ve 1 − GIoU toplamı; sonuç nesne sayısına bölünmüş ve ağırlıksız toplamlar birlikte döner.
- Bölüm 3: elle örnek, 12 çiftin kaba kuvvetle sıralanması, `\varnothing` dolgusunun değişmezliği (0 ve 7), 1 − GIoU ile aynı eşleme, iki normalleştirme, 200 permütasyon, `\varnothing` ağırlığı payı.
- Bölüm 4: HF DETR yüklenir. Çözücü katman çıktıları `register_forward_hook` ile alınır, ortak layer-norm ve başlıklardan geçirilir (Hata 5: HF'nin `auxiliary_loss=True` yolu çıkarım akışını değiştirir; ilk görüntüde fark ölçülür). Her katman için: güven eşiği 0,7 üstü tahmin sayısı, sınıf bazlı NMS (IoU 0,7) silmesi, Macar kaybı, ardışık katmanlarda aynı eşleme oranı. HF'nin kayıp işlevi aynı katman çıktılarıyla çağrılıp benimkiyle karşılaştırılır. Son katmanda: sorgu başına kutu merkezleri, bire-bir ve bire-çok (nesne başına en ucuz 3 sorgu) pozitif sayımı.
- Bölüm 5: bilineer örnekleme sıfırdan ve `grid_sample` ile; çok başlı, çok ölçekli deforme dikkat (denklem (3)) döngüyle ve `grid_sample` ile; token ve dikkat matrisi sayıları.
- Bölüm 6: gerçek kutulara gürültü ekleyip IoU dağılımını ölçer (3 gürültü ölçeği).

**Çekirdek kod.** 2B sinüs konum kodlaması:

```
def sinus_konum(H, W, nf, temperature=10000.0, scale=2 * math.pi, eps=1e-6):
    """Çıktı (2*nf, H, W): önce y kanalları, sonra x kanalları (DETR §A.4, normalize=True)."""
    y = np.arange(1, H + 1, dtype=np.float64)[:, None] * np.ones((1, W))
    x = np.ones((H, 1)) * np.arange(1, W + 1, dtype=np.float64)[None, :]
    y = y / (H + eps) * scale
    x = x / (W + eps) * scale
    i = np.arange(nf)
    dim_t = temperature ** (2 * (i // 2) / nf)

    def kodla(e):
        a = e[:, :, None] / dim_t
        out = np.empty_like(a)
        out[:, :, 0::2] = np.sin(a[:, :, 0::2])
        out[:, :, 1::2] = np.cos(a[:, :, 1::2])
        return out

    pos = np.concatenate([kodla(y), kodla(x)], axis=2)
    return pos.transpose(2, 0, 1)
```

GIoU sıfırdan:

```
def giou_cift(a, b):
    """a (N,4), b (M,4) xyxy -> (iou, giou) (N,M). Sıfırdan."""
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    kes = wh[..., 0] * wh[..., 1]
    birlesim = aa[:, None] + ab[None, :] - kes
    iou = kes / birlesim
    lt2 = torch.min(a[:, None, :2], b[None, :, :2])
    rb2 = torch.max(a[:, None, 2:], b[None, :, 2:])
    wh2 = (rb2 - lt2).clamp(min=0)
    kapsa = wh2[..., 0] * wh2[..., 1]
    return iou, iou - (kapsa - birlesim) / kapsa
```

Eşleme maliyeti ve Macar kaybı:

```
def maliyet_matrisi(olasilik, kutu, gt_sinif, gt_kutu):
    """olasilik (N, K+1), kutu (N,4) cxcywh; gt_sinif (M,), gt_kutu (M,4). Dönüş (N, M) ve bileşenleri."""
    c_sinif = -olasilik[:, gt_sinif]
    c_l1 = torch.cdist(kutu, gt_kutu, p=1)
    _, g = giou_cift(cxcywh_xyxy(kutu), cxcywh_xyxy(gt_kutu))
    c_giou = -g
    return L_SINIF * c_sinif + L_L1 * c_l1 + L_GIOU * c_giou, c_sinif, c_l1, c_giou


def macar_kaybi(logit, kutu, gt_sinif, gt_kutu, es=None):
    """logit (N, K+1) son sütun = ∅; kutu (N,4). DETR (2): ayrıntılı sözlük döndürür (nesne sayısına bölünmüş)."""
    N, K1 = logit.shape
    M = len(gt_sinif)
    olas = logit.softmax(-1)
    C, _, _, _ = maliyet_matrisi(olas, kutu, gt_sinif, gt_kutu)
    if es is None:
        es = eslestir(C.double().cpu().numpy())
    hedef = torch.full((N,), K1 - 1, dtype=torch.long, device=logit.device)
    eslenen_q = [q for q in range(N) if es[q] >= 0]
    eslenen_g = [int(es[q]) for q in eslenen_q]
    hedef[eslenen_q] = gt_sinif[eslenen_g]
    w = torch.ones(N, dtype=logit.dtype, device=logit.device)
    w[hedef == K1 - 1] = EOS
    nll = F.cross_entropy(logit, hedef, reduction="none")
    ce_toplam = (w * nll).sum()
    l1 = (kutu[eslenen_q] - gt_kutu[eslenen_g]).abs().sum()
    _, gg = giou_cift(cxcywh_xyxy(kutu[eslenen_q]), cxcywh_xyxy(gt_kutu[eslenen_g]))
    giou_k = (1 - torch.diagonal(gg)).sum()
    return {"es": es, "ce_toplam": ce_toplam, "w_toplam": w.sum(), "l1": l1, "giou": giou_k, "M": M,
            "ce": ce_toplam / M, "l1_n": l1 / M, "giou_n": giou_k / M,
            "toplam": (L_SINIF * ce_toplam + L_L1 * l1 + L_GIOU * giou_k) / M}
```

Çözücü katman çıktılarını kancayla alıp ortak layer-norm ve başlıklardan geçirmek:

```
ara = []
for ly in model.model.decoder.layers:
    ly.register_forward_hook(lambda mod, inp, out: ara.append(out[0] if isinstance(out, tuple) else out))
        katman = []
        for h_ in ara:
            hn = model.model.decoder.layernorm(h_)
            katman.append((model.class_labels_classifier(hn)[0], model.bbox_predictor(hn).sigmoid()[0]))
```

Bilineer örnekleme (deforme dikkatin çekirdeği):

```
def bilineer(x, px, py):
    """x (H, W); (px = sütun, py = satır) tamsayı indeksi piksel merkezidir. Sınır dışı 0."""
    H, W = x.shape
    x0, y0 = math.floor(px), math.floor(py)
    v = 0.0
    for yy in (y0, y0 + 1):
        for xx in (x0, x0 + 1):
            if 0 <= xx < W and 0 <= yy < H:
                v += max(0, 1 - abs(px - xx)) * max(0, 1 - abs(py - yy)) * x[yy, xx]
    return v
```

**Çıktı** (`asama-5/kod/cikti/0019_cikti.txt`, birebir; 1. ve 2. bölüm):

```
=== 1. 2B sinüs konum kodlaması ===
küçük örnek: H=2, W=3, d=8 (her eksen için 4 kanal)
dim_t = 10000^(2*(i//2)/4) = [1.0, 1.0, 100.0, 100.0]
konum (satır 0, sütun 0) 8 kanal: [0.0, -1.0, 0.0314, 0.9995, 0.866, -0.5, 0.0209, 0.9998]
konum (satır 1, sütun 2) 8 kanal: [-0.0, 1.0, 0.0628, 0.998, -0.0, 1.0, 0.0628, 0.998]
HF DetrSinePositionEmbedding ile en büyük mutlak fark (3 boyut, d=256): 1.11e-16
d=256, 25x34 ızgara, merkez konumla kosinüs benzerliği: kendisi 1.000, 1 sütun yan 0.999, 5 sütun yan 0.987, köşe (0,0) 0.810

=== 2. GIoU ===
örnek A: b = (0,5; 0,5; 0,4; 0,4), b^ = (0,6; 0,6; 0,4; 0,4)
  xyxy: [0.3, 0.3, 0.7, 0.7] [0.4, 0.4, 0.8, 0.8]
  kesişim 0,09; birleşim 0,23; IoU = 0.3913; sarmalayan kutu alanı 0,25; GIoU = 0.3113
  L1 = 0.2000; L_iou = 1 - GIoU = 0.6887
  ayrık kutular, merkez uzaklığı 0.5: IoU = 0.0000, GIoU = -0.4286
  ayrık kutular, merkez uzaklığı 0.7: IoU = 0.0000, GIoU = -0.5556
  ayrık kutular, merkez uzaklığı 1.0: IoU = 0.0000, GIoU = -0.6667
torchvision generalized_box_iou ile en büyük fark (1000x1000 çift): 0.00e+00
```

3. bölüm (elle örnek, eşleme, kayıp):

```
=== 3. Eşleme maliyeti ve Macar kaybı (elle örnek) ===
olasılık (N=4 sorgu; sütunlar A, B, C, ∅):
 [[0.7  0.1  0.1  0.1 ]
 [0.6  0.1  0.05 0.25]
 [0.05 0.8  0.05 0.1 ]
 [0.1  0.1  0.1  0.7 ]]
gerçek nesneler: g0 = (sınıf A, kutu 0,31 0,41 0,22 0,30), g1 = (sınıf B, kutu 0,68 0,60 0,30 0,40)
-p(c_j) (4x2):
 [[-0.7  -0.1 ]
 [-0.6  -0.1 ]
 [-0.05 -0.8 ]
 [-0.1  -0.1 ]]
L1 (4x2):
 [[0.04 0.78]
 [0.1  0.64]
 [0.76 0.02]
 [0.76 0.58]]
-GIoU (4x2):
 [[-0.85    0.4805]
 [-0.6834  0.3997]
 [ 0.4701 -0.875 ]
 [-0.1561 -0.1813]]
C = 1*(-p) + 5*L1 + 2*(-GIoU):
 [[-2.2     4.761 ]
 [-1.4667  3.8993]
 [ 4.6902 -2.45  ]
 [ 3.3878  2.4374]]
Macar (macar_n3) sorgu -> nesne: {0: 0, 2: 1} toplam maliyet -4.65
scipy aynı toplam: -4.65 | eşleme {0: 0, 2: 1}
12 olası (g0 -> sorgu, g1 -> sorgu) çifti, en küçük 4: [(-4.65, 0, 2), (-3.9167, 1, 2), (0.2374, 0, 3), (0.9378, 3, 2)]
∅ sütunları sabit 0.0: gerçek nesne eşlemesi aynı: True
∅ sütunları sabit 7.0: gerçek nesne eşlemesi aynı: True
L_iou = 1 - GIoU kullanımı (her girdiye +2): aynı eşleme: True
Macar kaybı (2), paydası nesne sayısı M = 2:
  ce toplamı (∅ ağırlığı 0,1) = 0.7541; Σ ağırlık = 2.2
  L1 toplamı = 0.0600; (1 - GIoU) toplamı = 0.2750
  L_ce/M = 0.3771; L_L1/M = 0.0300; L_iou/M = 0.1375
  toplam = (1*ce + 5*L1 + 2*Liou)/M = 0.8020
  PyTorch cross_entropy(weight=..., reduction='mean') = 0.3428 (= ce toplamı / Σ ağırlık = 0.3428); M'ye bölünen 0.3771
sorgu sırası 200 kez karıştırıldı: toplam kayıpta en büyük sapma 0.00e+00

∅ ağırlığı gerekçesi (N = 100 sorgu, 7 nesne, ∅ terimi tahmin başına -log 0,7):
  ∅ ağırlığı 1.0: ∅ toplamı 33.17; nesne toplamı 2.50; ∅ payı 93.0 %
  ∅ ağırlığı 0.1: ∅ toplamı 3.32; nesne toplamı 2.50; ∅ payı 57.1 %
```

4. bölüm (önceden eğitilmiş DETR, 100 görüntü):

```
=== 4. Önceden eğitilmiş DETR (facebook/detr-resnet-50) ===
parametre sayısı 41.5 M; sorgu sayısı 100; d_model 256; kodlayıcı 6, çözücü 6 katman; baş 8; sınıf sayısı 91
HF maliyet ağırlıkları: sınıf 1, kutu(L1) 5, giou 2; ∅ katsayısı 0.1
görüntü sayısı: 100 (COCO val2017, ilk 100 görüntü, kimliğe göre sıralı)
ilk görüntü: giriş 800x1202, C5 öznitelik haritası 2048 kanal x 25x38 = 950 belirteç
  bu boyutta benim konum kodlamam ile HF farkı (float32): 8.14e-07
HF config.auxiliary_loss=True ile ilk görüntüde son çıktı farkı: logit 11.860, kutu 0.192 (False ile karşılaştırma)
kanca ile alınan 6. katman çıktısı ile modelin son çıktısı arasında en büyük fark: 0.00e+00

HF kaybı ile benim kaybım (100 görüntü, en büyük mutlak fark):
  L1 (son katman, nesne sayısına bölünmüş): 1.24e-08
  GIoU (son katman): 1.14e-06
  sınıf kaybı, Σ ağırlığa bölünen (ağırlıklı ortalama): 2.44e-07; M'ye bölünen: 1.06e+01
  6 katmanın toplam ağırlıklı kaybı (1, 5, 2; ce ağırlıklı ortalama): 6.12e-06

Katman katman (görüntü başına ortalama; güven eşiği 0.7, NMS IoU 0.7, sınıf bazlı):
katman | güvenli tahmin | NMS'nin sildiği | NMS silen görüntü | ∅ olmayan sorgu | Macar kaybı (toplam) | ce | L1 | GIoU kaybı
  1    |     10.96      |      2.35     |        67        |      16.82      |       2.155       | 1.468 | 0.045 | 0.231
  2    |      9.18      |      0.78     |        37        |      13.55      |       1.905       | 1.245 | 0.045 | 0.217
  3    |      9.21      |      0.30     |        23        |      12.48      |       1.914       | 1.273 | 0.044 | 0.211
  4    |      9.18      |      0.24     |        20        |      12.31      |       1.898       | 1.279 | 0.042 | 0.206
  5    |      9.05      |      0.15     |        11        |      12.31      |       1.866       | 1.257 | 0.041 | 0.201
  6    |      9.01      |      0.14     |        10        |      12.23      |       1.910       | 1.305 | 0.041 | 0.200
görüntü başına ortalama gerçek nesne sayısı: 7.09

Ardışık katmanlar arasında aynı gerçek nesnenin aynı sorguya eşlenme oranı:
  katman 1 -> 2:  78.4 %
  katman 2 -> 3:  89.3 %
  katman 3 -> 4:  92.5 %
  katman 4 -> 5:  94.9 %
  katman 5 -> 6:  97.5 %

Bire-bir (Macar) ve bire-çok (nesne başına en ucuz 3 sorgu) sayımı, son katman, 100 görüntü:
  gerçek nesne 709; bire-bir pozitif 709; bire-çok pozitif 2127; birden çok nesne tarafından seçilen sorgu 218
Macar eşlemesi (macar_n3, 100 sorgu x M nesne, 6 katman x 100 görüntü): ortalama 4.20 ms

Son katmanda güvenli (> 0.7) tahmin veren sorgu sayısı: 100 / 100; toplam güvenli tahmin 901
  sorgu  71:  64 tahmin, ortalama merkez (0.50; 0.53), merkez std (0.06; 0.11), ortalama kutu alanı 0.356
  sorgu  98:  26 tahmin, ortalama merkez (0.73; 0.60), merkez std (0.05; 0.12), ortalama kutu alanı 0.164
  sorgu  67:  24 tahmin, ortalama merkez (0.13; 0.63), merkez std (0.05; 0.13), ortalama kutu alanı 0.092
  sorgu  92:  23 tahmin, ortalama merkez (0.62; 0.71), merkez std (0.08; 0.10), ortalama kutu alanı 0.116
  sorgu  61:  22 tahmin, ortalama merkez (0.28; 0.61), merkez std (0.06; 0.11), ortalama kutu alanı 0.241

Örnek görüntü (COCO kimliği 139), gerçek nesne sınıfları: ['potted plant', 'tv', 'tv', 'chair', 'chair', 'chair', 'chair', 'person', 'person', 'microwave', 'refrigerator', 'book', 'book', 'clock', 'vase', 'vase', 'chair', 'vase', 'vase', 'dining table']
en yüksek skorlu 8 sorgu (sorgu no, sınıf, skor, p(∅), kutu cx cy w h):
  q 98  person         0.999  p(∅)=0.001  (0.693 0.537 0.069 0.329)
  q 95  chair          0.997  p(∅)=0.002  (0.609 0.628 0.085 0.224)
  q 43  chair          0.997  p(∅)=0.003  (0.506 0.629 0.093 0.238)
  q 67  tv             0.997  p(∅)=0.002  (0.124 0.503 0.233 0.221)
  q 71  dining table   0.991  p(∅)=0.009  (0.577 0.624 0.191 0.228)
  q 60  potted plant   0.990  p(∅)=0.009  (0.387 0.456 0.063 0.090)
  q 10  chair          0.986  p(∅)=0.013  (0.667 0.615 0.049 0.198)
  q 91  refrigerator   0.986  p(∅)=0.013  (0.743 0.541 0.098 0.286)
  p(∅) > 0,5 olan sorgu: 72 / 100; skor > 0.7 olan: 23
```

5. ve 6. bölüm (deforme dikkat, gürültülü sorgular):

```
=== 5. Deforme dikkat ===
özellik haritası x (4x4, tek kanal):
 [[ 0.  1.  2.  3.]
 [ 4.  5.  6.  7.]
 [ 8.  9. 10. 11.]
 [12. 13. 14. 15.]]
p_q = (x=1,0; y=1,0); K = 2 nokta: Δp_1 = (0,5; 0), Δp_2 = (0; 1,5); logit = (ln 3, 0) -> A = [0.75, 0.25]
örnekler x(p_q + Δp_k) = [5.5, 11.0]; çıktı Σ A_k x(.) = 6.8750
grid_sample (align_corners=True) örnekleri: [5.5, 11.0] | çıktı 6.875
bilineer örnekleme: sıfırdan ile grid_sample en büyük fark (500 rastgele nokta, sınır dışı dahil): 8.88e-16
MSDeformAttn (M=8, L=3, K=4, C=32): döngülü sıfırdan ile grid_sample sürümü, en büyük fark 2.22e-16

Karmaşıklık (800x1216 giriş; katsayı C = 256, tek sorgu başına işlem sayısı bu boyuttadır):
adım | H x W   | belirteç HW | kodlayıcı öz-dikkat HW^2 | deforme (HW*M*K, M=8, K=4)
  32 |  25x38   |       950 |                902.500 |       30.400
  16 |  50x76   |      3800 |             14.440.000 |      121.600
   8 | 100x152  |     15200 |            231.040.000 |      486.400
DC5 (adım 32 -> 16): belirteç 4.0x, dikkat matrisi 16.0x (makale: 16x)
DETR-DC5 / DETR-R50 FLOPs oranı (makale Tablo 1): 187/86 = 2.17
başlangıçta dikkat ağırlığı ≈ 1/N_k: N_k = 950 için 0.00105; deforme dikkatte K = 4 için 0.25

=== 6. Gürültülü sorgular (denoising) ===
gürültü ölçeği λ = 0.2: 709 gerçek kutu; gürültülü kutunun IoU'su ortalama 0.772, ortanca 0.765, IoU < 0,5 olan oran 0.0 %
gürültü ölçeği λ = 0.4: 709 gerçek kutu; gürültülü kutunun IoU'su ortalama 0.600, ortanca 0.596, IoU < 0,5 olan oran 10.6 %
gürültü ölçeği λ = 0.8: 709 gerçek kutu; gürültülü kutunun IoU'su ortalama 0.354, ortanca 0.351, IoU < 0,5 olan oran 86.3 %
gürültülü sorgu i, gerçek nesne i'den türetilir: hedef atama bilinir (özdeşlik); Macar eşlemesi gerekmez.

Toplam süre: 25.6 sn
```

![Sol: son katmanda beş sorgunun güvenli kutu merkezleri. Orta: çözücü katmanı başına NMS'in sildiği kutu sayısı. Sağ: katman başına Macar kaybı](gorsel/k6-sek-04.png)

**Okuma.**

- **Sıfırdan parçalar doğru.** Konum kodlaması HF ile 10⁻¹⁶ (float64) ve gerçek görüntü boyutunda 8×10⁻⁷ (float32) farklı. GIoU torchvision ile 1000 × 1000 çiftte fark 0. Bilineer örnekleme ve MSDeformAttn `grid_sample` ile 10⁻¹⁵ ve 10⁻¹⁶ içinde eşleşir.
- **Kayıp HF ile aynı.** 100 görüntüde son katman için ℓ₁ farkı 1,2×10⁻⁸, GIoU farkı 1,1×10⁻⁶, sınıf kaybı (ağırlıklı ortalama biçimiyle) 2,4×10⁻⁷; 6 katmanın ağırlıklı toplamı 6×10⁻⁶. Makalenin *M*'ye bölünen sınıf kaybı HF'den en çok 10,6 farklı çıkar: normalleştirme farkı gerçektir (Hata 4).
- **HF tuzağı ölçüldü.** `auxiliary_loss=True` ile aynı görüntüde son çıktının logit'i en çok 11,86, kutu 0,192 değişir. Kanca yolunda 6. katman çıktısı modelin son çıktısıyla birebir aynıdır (fark 0).
- **NMS katman katman gereksizleşir.** Görüntü başına NMS'in sildiği kutu: katman 1'de 2,35, katman 2'de 0,78, katman 6'da 0,14. NMS'in en az bir kutu sildiği görüntü sayısı 67, 37, 23, 20, 11, 10 (100 içinde). Makalenin gözlemiyle uyumlu: ilk katman çiftleri bastıramaz, sonraki katmanlar öz-dikkatle bastırır. Son katmanda bile 10 görüntüde bir silme olur: bunların hepsi çift tespit değildir; yakın komşu gerçek nesne de olabilir (bu derste ayrıştırılmadı).
- **Kayıp katmanla neredeyse sabit, GIoU kaybı düzenli azalır.** Toplam Macar kaybı 2,155 (katman 1), sonra 1,866 ile 1,914 arasında; GIoU kaybı 0,231'den 0,200'e. 1. katmandan sonra kayıp düzgün düşmez: sınıf kaybı 1,245 ile 1,305 arasında dalgalanır. Bu 100 görüntüde ölçüldü; yalnız yön için okunur.
- **Eşleme kararlılaşır.** Aynı gerçek nesnenin ardışık katmanlarda aynı sorguya eşlenme oranı %78,4 (1 → 2), %89,3, %92,5, %94,9, %97,5 (5 → 6). Erken katmanlarda eşleme yer değiştirir. Bu epoch değil katman bazında bir ölçüdür; DN-DETR'in epoch'lar arası kararsızlık iddiasını doğrulamaz, yalnız aynı türden bir olguyu gösterir.
- **Sorgular uzmanlaşır.** Sorgu 71, 100 görüntünün 64'ünde güvenli tahmin verir; ortalama merkezi (0,50; 0,53), ortalama kutu alanı 0,356 (büyük, ortadaki nesneler). Sorgu 67 solda (0,13; 0,63), sorgu 98 sağda (0,73; 0,60). Makale Şekil 7 ile aynı davranış (her yuva belirli bölge ve boyutlara uzmanlaşır).
- **Bire-bir ve bire-çok.** 709 gerçek nesneye bire bir eşleme 709 pozitif verir. Nesne başına en ucuz 3 sorgu ise 2127 pozitif; 218 sorgu birden çok nesne için seçilmiştir. Bire-çok seçim çakışır; bire bir eşleme çakışmayı Macar algoritmasıyla çözer.
- **Eşleme ucuz.** 100×*M* matriste Ders 0018 `macar_n3` ortalama 4,2 ms (CPU, *M* ortalama 7,1).
- **Deforme dikkat.** Elle örnek 0,75·5,5 + 0,25·11 = 6,875. Kodlayıcı öz-dikkati *HW*×*HW* girdidir: adım 32'de 902 500; adım 16'da 14 440 000 (16 kat); adım 8'de 231 040 000. Deforme sürümde *HW*·*M*·*K*: 30 400, 121 600, 486 400. Oran *HW*/32: 29,7; 118,8; 475. Makale (§4, teknik ayrıntılar) aynı artışın kodlayıcı öz-dikkatinde 16 kat, toplam hesapta yaklaşık 2 kat maliyet getirdiğini yazar; Tablo 1: 187/86 = 2,17 kat FLOPs.
- **Gürültülü sorgular.** *λ* = 0,4 ile gürültülü kutunun gerçek kutuyla ortalama IoU'su 0,600; %10,6'sı 0,5'in altındadır. *λ* = 0,8 ile 0,354 ve %86,3. Gürültü ölçeği, "yeterince yakın ama özdeş değil" aralığını belirler.

### Sık yapılan hatalar

**Hata 1: Çıkarımda skoru 1 - \hat p(\varnothing) almak.** Belirti: sınıfı belirsiz, ama `\varnothing` olmayan sorgular yüksek skorla çıkar; AP düşer ya da sıralama bozulur. Neden: `1 − p̂(\varnothing) = Σ_(c ≠ \varnothing) p̂(c)` sınıflar arasına yayılmış belirsizliği toplar; tek bir sınıfa güveni ölçmez. Düzeltme: skor `s_i = max_(c ≠ \varnothing) p̂_i(c)`, sınıf `argmax_(c ≠ \varnothing)` (makale §4: en yüksek `\varnothing` olmayan sınıf). Kodda 8 sorgunun skoru ve `p̂(\varnothing)` değeri yan yana basılır.

**Hata 2: Eşleme maliyetinde log-olasılık, kayıpta olasılık kullanmak.** Belirti: eşleme sınıf terimine ezilir ya da kutu terimi etkisiz kalır; eğitim kararsız. Neden: eşleme maliyetinde −*p̂* [−1, 0] aralığındadır, 5ℓ₁ ve 2 (−GIoU) ile aynı ölçektedir; −log *p̂* sınırsızdır ve düşük olasılıkta kutu terimini siler (makale §3.1). Kayıp ise log-olabilirliktir (denklem (2)). Düzeltme: maliyette −*p̂*, kayıpta −log *p̂*. İkisini karıştıran gerçeklemeler, eşlemeyi doğru ama kaybı yanlış (ya da tersi) yapar.

**Hata 3: Kutu biçimini karıştırmak.** Belirti: ℓ₁ ve GIoU anlamsız değerler verir; GIoU 1'i aşar ya da negatif alan çıkar. Neden: DETR kutuyu normalize `(c_x, c_y, w, h)` olarak tahmin eder; ℓ₁ bu biçimde hesaplanır; GIoU ise köşe biçimini (*x*₁, *y*₁, *x*₂, *y*₂) ister. Piksel ve normalize koordinatı karıştırmak da aynı sonucu verir. Düzeltme: ℓ₁ *cxcywh* normalize, GIoU *xyxy* (aynı normalize uzayda) ve dönüşümü tek bir işlevde yap; kodda `cxcywh_xyxy` ve torchvision karşılaştırması bunun testidir.

**Hata 4: Sınıf kaybının paydasını sormamak.** Belirti: aynı kayıp iki kütüphanede farklı çıkar; `\varnothing` ağırlığını ayarlamak beklenmedik etki yapar. Neden: makale toplamı nesne sayısına böler (dağıtık eğitimde toplam nesne sayısına). PyTorch `cross_entropy(weight=..., reduction="mean")` paydada ağırlıklar toplamını kullanır; yukarıdaki örnekte 0,3428 ile 0,3771. Düzeltme: `reduction="sum"` al, nesne sayısına kendin böl; tek GPU'da yerel, çok GPU'da toplu sayıyı kullan. Kodda HF kaybıyla karşılaştırma bunu ölçer: ağırlıklı ortalama sürümü HF ile eşleşir.

**Hata 5: Yardımcı kayıplı sürümü çıkarımda açık bırakmak (HF).** Belirti: aynı ağırlıkla çıkarımda `config.auxiliary_loss=True` ile sonuçlar değişir. Neden: HF çözücüsünde ara katman çıktısına layer-norm uygulanıp akışa geri yazılır; sonraki katman başka girdi görür. Kodda aynı görüntüde bayrak açıkken son çıktı değişir (çıktıda sayı). Düzeltme: çıkarımda bayrağı kapalı tut; ara katman tahminleri için katman çıktılarını kancayla al, ortak layer-norm ve başlıklardan geçir.

**Hata 6: Son katman çıktısına NMS eklemek.** Belirti: AP biraz düşer; kalabalık sahnede gerçek nesneler silinir. Neden: son katmanda çift tahmin zaten bastırılmıştır; NMS'in sildikleri makaleye göre gerçek pozitiflerdir (son katmanlarda NMS AP'yi düşürür); ölçümümüz silinenleri çift ve komşu nesne diye ayırmaz. İlk katman çıktısında ise NMS yarar. Düzeltme: DETR ailesinde NMS koyma; ilk katmanı olduğu gibi kullanıyorsan (erken çıkış) NMS'i ekle. Kod, 100 görüntüde katman başına NMS'in sildiği kutu sayısını verir.

**Hata 7: Küçük veride DETR'i sıfırdan eğitmek.** Belirti: kayıp düşer ama AP sıfıra yakın; sorgular ortada büyük kutulara çöker. Neden: dikkat başta ≈ 1/*N*ₖ dağınıktır; Macar eşlemesi eğitimin başında kararsızdır; makale 500 epoch ve 118 bin görüntü kullanır. Düzeltme: önceden eğitilmiş ağırlıkla ince ayar yap; hızlı yakınsayan varyant (Deforme DETR, DN-DETR/DINO, RT-DETR; Ders 0020) seç.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *N* = 100 sorgu, 7 gerçek nesne; `\varnothing` hedefli 93 sorgunun her birinde log-olasılık terimi −log 0,7, nesnelerde de −log 0,7 olsun. `\varnothing` ağırlığı 1 ve 0,1 iken `\varnothing` terimlerinin sınıf kaybındaki payı kaçtır ve bu neyi gösterir?

a) %7 ve %0,7: `\varnothing` ağırlığı gereksizdir

b) %93,0 ve %9,3: 0,1 ile `\varnothing` payı ihmal edilebilir olur

c) %93,0 ve %57,1: 0,1 ile bile `\varnothing` payı yarıdan fazladır; ağırlık dengesizliği yalnız hafifletir

d) %57,1 ve %93,0: ağırlığı küçültmek payı artırır

**Soru 2.** Eşleme maliyetinde aşağıdaki değişikliklerden hangisi Macar eşlemesini (gerçel maliyette) kesin olarak değiştirmez?

a) −GIoU yerine 1 − GIoU kullanmak

b) −*p̂* yerine −log *p̂* kullanmak

c) `λ_(ℓ_1)` değerini 5'ten 1'e indirmek

d) Eşlenmeyen sorgulara tahmine bağlı bir `\varnothing` maliyeti vermek

**Soru 3.** Önceden eğitilmiş DETR'de 100 görüntüde NMS'in (IoU 0,7) sildiği kutu sayısı görüntü başına çözücü katman 1'de 2,35, katman 6'da 0,14 çıktı. Bu ölçüm hangi sonucu destekler?

a) NMS DETR için hep gereklidir; ölçüm hatalıdır

b) Son katman daha az nesne bulur; bu yüzden NMS silecek kutu bulamaz

c) Erken katmanlar daha iyi tespit eder, son katman bozulur

d) Çift tahmin ilk katmanda çoktur, sonraki katmanlarda sorgular arası öz-dikkatle bastırılır; son katmanda NMS büyük ölçüde gereksizdir

**Soru 4.** Girdi çözünürlüğünü her eksende 2 katına çıkarıyorsun (öznitelik belirteci *HW* 4 kat). Kodlayıcı öz-dikkat matrisi *HW*×*HW* ve deforme dikkatin sorgu başına *K* noktayla toplam örnekleme sayısı *HW*·*M*·*K* kaç kat artar?

a) 4 kat ve 4 kat

b) 16 kat ve 4 kat

c) 16 kat ve 16 kat

d) 4 kat ve 16 kat

**Soru 5.** İki ayrık kutu için IoU = 0'dır. Kutular birbirinden uzaklaştıkça GIoU nasıl davranır ve bu neden önemlidir?

a) GIoU de 0 olur; kayıp kutuyu hareket ettirmez

b) GIoU artar, çünkü kapsayan kutu büyür

c) GIoU azalır (−1'e yaklaşır); ayrık kutularda da gradyan taşır ve kutuyu hedefe çeker

d) GIoU sabit −1 olur; gradyan yoktur

### Kendin yap

1. **Elle GIoU.** *A* = (0, 0, 2, 2) ve *B* = (1, 1, 4, 3) (*xyxy*). (a) IoU'yu ve GIoU'yu hesapla. (b) *B*'yi *B*′ = (3, 0, 5, 2) ile değiştir; IoU ve GIoU ne olur? (c) Hangisi kutuyu hedefe çeker? **Cevap:**  (a) |*A*| = 4, |*B*| = 3·2 = 6. Kesişim [1, 2]×[1, 2] = 1. Birleşim 4 + 6 − 1 = 9. IoU = 1/9 = 0,1111. Kapsayan [0, 4]×[0, 3], alan 12. Ceza (12 − 9)/12 = 0,25. GIoU = 0,1111 − 0,25 = −0,1389. (b) *B*′ = [3, 5]×[0, 2], alan 4; kesişim 0; birleşim 8. IoU = 0. Kapsayan [0, 5]×[0, 2], alan 10. GIoU = 0 − (10 − 8)/10 = −0,2. (c) IoU (b)'de 0'dır, *B*′ hareket ettirilse de (ayrık kaldığı sürece) değişmez: gradyan 0. GIoU kapsayan kutunun alanına bağlıdır; *B*′ *A*'ya yaklaşınca |*C*| küçülür ve GIoU artar. GIoU kutuyu hedefe çeker.
2. **Elle eşleme.** 3 sorgu, 2 gerçek nesne; maliyet matrisi (satır sorgu, sütun nesne) `C = [1,0 2,0; 1,2 5,0; 3,0 3,1]`. (a) Her sütunda en küçük girdiyi seçmenin (nesne başına `argmin`) sonucu nedir; neden geçersizdir? (b) En az maliyetli injektif eşlemeyi bul. (c) Hangi sorgu `\varnothing` alır? **Cevap:**  (a) Nesne 0 için en küçük girdi 1,0 (sorgu 0), nesne 1 için 2,0 (sorgu 0): aynı sorgu iki nesneye atanır; bire bir bozulur. (b) Altı injektif eşleme (nesne 0'ın sorgusu, nesne 1'in sorgusu): (0, 1) = 1,0 + 5,0 = 6,0; (0, 2) = 1,0 + 3,1 = 4,1; (1, 0) = 1,2 + 2,0 = 3,2; (1, 2) = 1,2 + 3,1 = 4,3; (2, 0) = 3,0 + 2,0 = 5,0; (2, 1) = 3,0 + 5,0 = 8,0. En küçük 3,2: nesne 0 ← sorgu 1, nesne 1 ← sorgu 0. Satır bazlı açgözlü (en küçük girdi 1,0 ile sorgu 0 → nesne 0, sonra nesne 1 için 3,1) 4,1 verirdi. (c) Sorgu 2 eşleşmez; hedefi `\varnothing` olur ve yalnız `0,1·(−log p̂_2(\varnothing))` kaybı alır.
3. **Deforme dikkatin maliyeti.** 800 × 800 giriş, adım 32 ve adım 16 öznitelik haritaları; *M* = 8, *K* = 4. (a) Her adım için *HW* ve *HW*×*HW* kodlayıcı öz-dikkat girdisi sayısını yaz. (b) Deforme dikkatte *HW*·*M*·*K* sayısını ve iki sayının oranını bul. (c) Oran neden *HW*/(*MK*)'ye eşittir? **Cevap:**  (a) Adım 32: 25×25 = 625 belirteç; 625² = 390 625. Adım 16: 50×50 = 2500; 2500² = 6 250 000 (16 kat). (b) Deforme: 625·32 = 20 000 ve 2500·32 = 80 000 (4 kat). Oranlar 390 625/20 000 = 19,53 ve 6 250 000/80 000 = 78,13. (c) Tam dikkat *HW* anahtarın hepsine bakar: (*HW*)². Deforme dikkat her sorgu için *MK* noktaya bakar: *HW*·*MK*. Oran *HW*/(*MK*) olur. *MK* = 32 sabittir, *HW* çözünürlükle büyür; bu yüzden yüksek çözünürlükte kazanç artar (kodda 475 kat, adım 8).

**Medium yazısı fikri.** Başlık: "DETR'de NMS neden yok: Macar eşlemesi, `\varnothing` ve çift tahminin bastırılması." Üç şekil: (1) Şekil 2'deki eşleme; (2) katman başına NMS'in sildiği kutu grafiği (kod çıktısındaki orta panel); (3) Şekil 3'teki deforme dikkat örnekleme noktaları.

## Konu 7: Gerçek zamanlı DETR'ler: RT-DETR'den RF-DETR'e

### Önce hatırla

Ön koşul: [Ders 0019](0019-detr-uctan-uca-tespit.html) (küme tahmini, Macar kaybı, deforme dikkat, yardımcı kayıplar); [Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html) (NMS, AP); [Ders 0016](0016-tek-asamali-yolo.html) (YOLO ve ızgara adayları). Cevaplamadan önce *Cevap*'ı açma.

**Soru 1.** Soru 1 ([Ders 0019](0019-detr-uctan-uca-tespit.html)): Deforme DETR'de kodlayıcının tam öz-dikkati yüksek çözünürlükte neden pahalıdır ve deforme dikkat bunu nasıl çözer? Adım 32'den adım 16'ya geçince iki maliyet kaç kat artar?

**Soru 2.** Soru 2 ([Ders 0019](0019-detr-uctan-uca-tespit.html)): Ders 0019'da çözücünün her katmanına neden kayıp bağlanır ve bunun çıkarımda NMS ile ilişkisi neydi?

**Soru 3.** Soru 3 ([Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html) ve [0016](0016-tek-asamali-yolo.html)): YOLO'da NMS neden son işleme adımıdır ve gecikme ölçülürken neden dahil edilmelidir? NMS süresi neye bağlıdır?

### Neden gerekli

DETR NMS'siz ve çapasız bir tespitçidir (Ders 0019) ama iki bedeli vardır: yavaş yakınsama ve yüksek çıkarım maliyeti. Çok ölçekli öznitelikleri tam dikkatle işleyen kodlayıcı, gerçek zamanlı kullanımı engeller. RT-DETR makalesi (§4.2, Lin ve ark.'ndan aktarım) Deforme DETR'de kodlayıcının GFLOPs'un %49'unu yediğini, AP'ye yalnız %11 katkı verdiğini yazar. Sonuç: bir DETR, kutu başına NMS yükünü kaldırsa da toplam gecikmede YOLO'nun gerisinde kalır.

Bu ders dört düzeltmeyi, her birinin kanıtıyla işler:

- **Maliyet: RT-DETR.** Dikkati yalnız en üst düzey öznitelikte (AIFI), ölçekler arası birleştirmeyi evrişimle (CCFF) yap. Eğitimsiz hız ayarı: çözücü katmanı at.
- **Doğruluk: D-FINE.** Kutu koordinatını tek sayı yerine kenar başına bir dağılım olarak tahmin et, katman katman düzelt; derin katmanın bilgisini sığ katmanlara damıt.
- **Yakınsama: DEIM ve DEIMv2.** Bire-bir eşlemenin seyrek pozitifini yoğunlaştır (DEIM); iyi bir ön eğitimli omurga ekle (DEIMv2'de DINOv3).
- **Dağıtım: RF-DETR.** Tek bir eğitimle binlerce alt ağı eğit; hedef veri için doğruluk-gecikme eğrisini yeniden eğitmeden çıkar.

Aşağıdaki soru dersin ekseni: *bir gerçek zamanlı tespitçinin hangi kısmı hangi maliyeti öder ve bu maliyet, ayarlanabilir bir düğme olarak çıkarımda nasıl kullanılır?*

### Sezgi

**RT-DETR.** 640 girdide omurga üç öznitelik haritası verir: *S*₃ (adım 8, 80×80 = 6400 belirteç), *S*₄ (40×40 = 1600) ve *S*₅ (20×20 = 400). Hepsini birleştirince 8400 belirteç eder, tam dikkat matrisi 8400² = 70,56 milyon girdidir. Şekil 1'de düzeltme: dikkati yalnız 400 belirteçli *S*₅'e uygula (400² = 160 000, 441 kat küçük); *S*₃ ve *S*₄'ü evrişimli bloklarla (CCFF) birleştir. Gerekçe makaleden: üst düzey öznitelik anlamsal kavramları taşır, alt düzeyde ölçek içi dikkat gereksiz ve üst düzeydekini kopyalar (§4.2).

![RT-DETR melez kodlayıcısı: S3, S4 ve S5 öznitelikleri; AIFI yalnız S5 üzerinde; CCFF ölçekleri birleştirir; sorgu seçimi 300 sorgu verir; çözücü](gorsel/k7-sek-01.png)

*Şekil 1. RT-DETR akışı (makale Şekil 4, §4.1-4.3). Dikkat yalnız *S*₅'te; *S*₃, *S*₄ evrişimle birleştirilir. Kodlayıcı çıktısından üst 300 öznitelik çözücünün ilk sorgusu olur.*

**D-FINE.** Klasik kutu başlığı bir sayı tahmin eder: "sol kenar 3,2 piksel içeride". Bu, sayının kesin olduğunu varsayar (Dirac dağılımı) ve belirsizliği gizler. D-FINE her kenar için 33 aday kayma üzerinde bir olasılık dağılımı tahmin eder; kenar konumu bu dağılımın ağırlıklı ortalamasıdır. Her çözücü katmanı, önceki katmanın *logit*'ine bir kalıntı ekler, softmax ile dağılımı yeniden kurar. Böylece kutu katman katman, küçük adımlarla düzelir ve dağılımın genişliği belirsizlik olarak okunur. Şekil 2'de akış.

![D-FINE: ilk kutu, her katmanda kalıntı logit, softmax, ağırlıklı toplam ve kenar düzeltmesi](gorsel/k7-sek-02.png)

*Şekil 2. D-FINE'da kutunun katman katman kenar dağılımıyla düzeltilmesi (makale Şekil 2, §4.1-4.2). Ağırlık işlevi *W*(*n*) sabittir (*a* = 1/2, *c* = 1/4); öğrenilen şey dağılımın logit'idir.*

**RF-DETR.** Bir model ailesi için her boyda ayrı eğitim yapmak yerine her eğitim adımında rastgele bir yapılandırma örneklenir (çözünürlük, yama boyu, çözücü katman sayısı, sorgu sayısı, pencere sayısı) ve yalnız o alt ağa gradyan güncellemesi yapılır. Sonra eğitimsiz ızgara aramasıyla tüm yapılandırmaların doğruluk ve gecikmesi ölçülür; Pareto cephesindeki noktalar modelin "boyları" olur. Dropout'a benzer: her adım farklı bir alt ağ. Bu dersin kodu aynı fikrin küçük bir kopyasını RT-DETR üzerinde yapar (yalnız çıkarım düğmeleri).

### Matematik: adım adım

**Gösterim.** *S*ᵢ: omurganın adım 2ⁱ çıktısı. *N*: D-FINE'da dağılımın aralık sayısı (*N* + 1 aday, *n* = 0, …, *N*; *N* = 32); sorgu sayısı için *Q*. *W*(*n*): aday *n*'nin kenar kayması (kutu boyutu biriminde). Kutu *b*₀ = (*x*, *y*, *W*, *H*) merkez ve boyut. Kenar sırası (*l*, *t*, *r*, *b*) (sol, üst, sağ, alt). Ders 0019'daki `\varnothing`, eşleme ve GIoU gösterimi aynen geçerlidir.

#### 1. Maliyet analizi: neden melez kodlayıcı

![Türetme kartı: 1. Maliyet analizi: neden melez kodlayıcı](gorsel/k7-tur-01.png)

*Türetme kartı: Maliyet analizi: neden melez kodlayıcı (adımlar numaralı).*

#### 2. Melez kodlayıcı: denklem (1)

![Türetme kartı: 2. Melez kodlayıcı: denklem (1)](gorsel/k7-tur-02.png)

*Türetme kartı: Melez kodlayıcı: denklem (1) (adımlar numaralı).*

#### 3. IoU farkında (belirsizliği en aza indiren) sorgu seçimi: denklem (2) ve (3)

![Türetme kartı: 3. IoU farkında (belirsizliği en aza indiren) sorgu seçimi: denklem (2) ve (3)](gorsel/k7-tur-03.png)

*Türetme kartı: IoU farkında (belirsizliği en aza indiren) sorgu seçimi: denklem (2) ve (3) (adımlar numaralı).*

#### 4. Eğitimsiz hız ayarı: çözücü katman sayısı

![Türetme kartı: 4. Eğitimsiz hız ayarı: çözücü katman sayısı](gorsel/k7-tur-04.png)

*Türetme kartı: Eğitimsiz hız ayarı: çözücü katman sayısı (adımlar numaralı).*

#### 5. D-FINE: kutu kenarının dağılım olarak düzeltilmesi (FDR)

![Türetme kartı: 5. D-FINE: kutu kenarının dağılım olarak düzeltilmesi (FDR)](gorsel/k7-tur-05.png)

*Türetme kartı: D-FINE: kutu kenarının dağılım olarak düzeltilmesi (FDR) (adımlar numaralı).*

#### 6. GO-LSD: küresel en iyi yerelleştirme öz-damıtması

![Türetme kartı: 6. GO-LSD: küresel en iyi yerelleştirme öz-damıtması](gorsel/k7-tur-06.png)

*Türetme kartı: GO-LSD: küresel en iyi yerelleştirme öz-damıtması (adımlar numaralı).*

#### 7. DEIM ve DEIMv2 (adla anılır, ayrıntı doğrulanmadı)

Bu iki çalışma bu ders için indirilmedi ve kaynak notunda yoktur; formülleri verilmez, yalnız fikirleri anılır. **DEIM**: bire-bir eşlemede nesne başına tek pozitif seyrek denetim verir; DEIM aynı hedefi birden çok sorguya vererek pozitifi yoğunlaştırır (yoğun bire-bir eşleme) ve eşleşebilirlik farkında kayıp (MAL) ile düşük kaliteli eşleşmelere ağırlık verir; hedef daha hızlı yakınsama. **DEIMv2**: ön eğitimli DINOv3 öznitelikleri (DINOv3: arXiv 2508.10104) ve çok ölçekli öznitelik üretmek için uzamsal ayar bağdaştırıcısı (STA). Bu iki fikrin RF-DETR ile ortak noktası: ön eğitimli büyük omurga, yakınsamayı ve genellemeyi iyileştirir (Ders 0013).

#### 8. RF-DETR: ağırlık paylaşımlı mimari arama ve Pareto cephesi

![Türetme kartı: 8. RF-DETR: ağırlık paylaşımlı mimari arama ve Pareto cephesi](gorsel/k7-tur-07.png)

*Türetme kartı: RF-DETR: ağırlık paylaşımlı mimari arama ve Pareto cephesi (adımlar numaralı).*

#### 9. YOLO ve DETR ailesini karşılaştırma ölçütleri

![Türetme kartı: 9. YOLO ve DETR ailesini karşılaştırma ölçütleri](gorsel/k7-tur-08.png)

*Türetme kartı: YOLO ve DETR ailesini karşılaştırma ölçütleri (adımlar numaralı).*

#### 10. Kendi verinde seçim kontrol listesi

![Türetme kartı: 10. Kendi verinde seçim kontrol listesi](gorsel/k7-tur-09.png)

*Türetme kartı: Kendi verinde seçim kontrol listesi (adımlar numaralı).*

### Elle örnek

İki parça: (A) 640 girdide belirteç ve dikkat sayıları; (B) D-FINE'ın bir kutusunu *N* = 8 aralıklı küçük bir dağılımla katman katman düzeltmek. Kodun 1. bölümü B'nin her sayısını aynen basar.

#### A. Belirteç ve dikkat sayısı

- *S*₃: 640/8 = 80, 80² = 6400. *S*₄: 640/16 = 40, 1600. *S*₅: 640/32 = 20, 400. Toplam 8400.
- Tam öz-dikkat girdisi 8400² = 70 560 000. AIFI: 400² = 160 000. Oran 70 560 000/160 000 = 441.
- *d* = 256 ile *QK*ᵀ: 160 000·256 = 40 960 000 çarpma-toplama (AIFI); 70 560 000·256 = 18 063 360 000 (tam).

#### B. FDR: bir kutuyu iki katmanda düzeltmek

Ayarlar: *N* = 8 (9 aday, *n* = 0, …, 8), *a* = 1/2, *c* = 1/4, *a*/*c* + 1 = 3. İlk kutu: (*x*, *y*, *W*, *H*) = (100; 80; 40; 60) piksel. Beklenen ilk kutu: *x*₁ = 100 − 20 = 80, *y*₁ = 80 − 30 = 50, *x*₂ = 120, *y*₂ = 110.

#### Adım 1: ağırlık işlevi *W*(*n*)

- Üs paydası *N* − 2 = 6. *n* = 1: `c − c·3^((8−2)/6) = 0,25 − 0,25·3 = −0,5` (= −*a*).
- *n* = 2: `0,25 − 0,25·3^(4/6) = 0,25 − 0,25·2,0801 = −0,2700`.
- *n* = 3: `0,25 − 0,25·3^(2/6) = 0,25 − 0,25·1,4422 = −0,1106`.
- *n* = 4 = *N*/2: −*c* + *c*·3⁰ = 0. *n* = 5, 6, 7: simetri, +0,1106, +0,2700, +0,5. *n* = 0: −2*a* = −1; *n* = 8: +1.

![Tablo](gorsel/k7-tab-01.png)

#### Adım 2: katman 1, sol kenar

- Logit (0, 0, 0, 1, 2, 3, 2, 1, 0). *e*ˡᵒᵍⁱᵗ: 1, 1, 1, 2,7183, 7,3891, 20,0855, 7,3891, 2,7183, 1; toplam 44,3000.
- Pr: 0,0226; 0,0226; 0,0226; 0,0614; 0,1668; 0,4534; 0,1668; 0,0614; 0,0226.
- *W*(*n*)Pr(*n*): −0,0226; −0,0113; −0,0061; −0,0068; 0; +0,0501; +0,0450; +0,0307; +0,0226. Toplam = 0,1017.
- Sol kenar: *x*ₗ = *x* − (*W*/2 + *W*·0,1017) = 100 − (20 + 40·0,1017) = 75,932. (Kodun 75,933 değeri yuvarlamadan gelir.)
- Üst kenar (logit (0, 0, 0, 0, 1, 2, 3, 1, 0)): kayma 0,1772; *y*ₜ = 80 − (30 + 60·0,1772) = 39,37. Sağ kenar (logit (0, 0, 0, 0, 3, 2, 1, 0, 0)): kayma 0,0323; *x*ᵣ = 100 + 20 + 40·0,0323 = 121,29. Alt kenar düz dağılım (hepsi 1/9 = 0,1111): simetrik *W* ile kayma 0; `y_b = 80 + 30 = 110`.
- Katman 1 kutusu: (75,93; 39,37; 121,29; 110) (ilk kutu (80; 50; 120; 110)). Alt kenar belirsiz (düz) olduğu için yerinde kalır.

#### Adım 3: katman 2, kalıntı logit (3)

- Sol kenar Δlogit: *n* = 4: +1,0, *n* = 5: +1,5, *n* = 6: 0. Yeni logit (0, 0, 0, 1, 3, 4,5, 2, 1, 0).
- Yeni Pr: 0,0079; 0,0079; 0,0079; 0,0214; 0,1582; 0,7092; 0,0582; 0,0214; 0,0079. En büyük olasılık 0,4534 → 0,7092: dağılım keskinleşti.
- Kayma 0,0964; *x*ₗ = 100 − (20 + 40·0,0964) = 76,144. Üst ve sağ kenar için kayma 0,2240 ve 0,0416: kutu (76,14; 36,56; 121,66; 110).

#### Adım 4: FGL ağırlıkları (5)

- Gerçek sol kenar öyle ki bağıl kayma *ϕ* = 0,17. *W*(5) = 0,1106 ≤ 0,17 ≤ *W*(6) = 0,2700: `n_(←) = 5`, `n_(→) = 6`. |*W*(5) − *W*(6)| = 0,1594.
- `ω_(←) = |0,17 − 0,2700|/0,1594 = 0,6273`; `ω_(→) = |0,17 − 0,1106|/0,1594 = 0,3727`. Toplam 1. Doğrulama: 0,6273·0,1106 + 0,3727·0,2700 = 0,0694 + 0,1006 = 0,1700.
- Katman 1: CE = 0,6273 (−ln 0,4534) + 0,3727 (−ln 0,1668) = 0,6273·0,7914 + 0,3727·1,7912 = 1,1637. IoU = 0,8 ile 0,9310.
- Katman 2 (elle seçilen Δ ile): *P*₅ = 0,7092, *P*₆ = 0,0582: 0,6273·0,3435 + 0,3727·2,8440 = 1,2755; kayıp *arttı*, çünkü Δ yalnız *n* = 5'i güçlendirdi, *n* = 6'yı zayıflattı. Eğitimde Δ bu kaybı küçültecek biçimde öğrenilir. En küçük değer: *P*₅ = 0,6273, *P*₆ = 0,3727 için *H*(*ω*) = 0,6273·0,4664 + 0,3727·0,9871 = 0,6604.

#### Adım 5: DDF ağırlıkları (6)

- *K*ₘ = 3, *K*ᵤ = 5: √3 = 1,7321, √5 = 2,2361, toplam 3,9681.
- Eşleşen, IoU = 0,8: *α* = 0,8·1,7321/3,9681 = 0,3492. Eşleşmeyen, Conf = 0,2: *β* = 0,2·2,2361/3,9681 = 0,1127.
- KL (öğretmen `\parallel` öğrenci, *T* = 5, sol kenar logit'leri, katman 2 → katman 1): 0,0077; *T*² ile 0,1925.

### Kod: FDR sıfırdan, RT-DETR ve D-FINE çıkarımı, NMS dahil ve hariç gecikme

Dosya: `asama-5/kod/0020_gercek_zamanli_detr.py`. Ders 0014'ün `pycoco` işlevini (pycocotools sarmalayıcısı) `importlib` ile içe aktarır; AP sayıları o değerlendiriciden gelir. Ders 0019'daki kutu ve eşleme işlevlerine bu derste gerek kalmadı: RT-DETR ve D-FINE'ın eğitilmiş ağırlıkları kullanılır, kayıp eğitilmez.

```
asama-5\.venv-gpu\Scripts\python.exe -X utf8 araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe asama-5\kod\0020_gercek_zamanli_detr.py > asama-5\kod\cikti\0020_cikti.txt
```

Ortam: Python 3.12, PyTorch 2.15 (cu132), Transformers 5.24 (`PekingU/rtdetr_r18vd`, `ustc-community/dfine-nano-coco`), Ultralytics 8.4 (YOLO11n, YOLO26n), NumPy, Matplotlib, pycocotools. Veri: `asama-5/veri/coco`, COCO val2017'nin kimliğe göre ilk 500 görüntüsü (ızgara aramasında ilk 200); iki model COCO train2017 ile eğitilmiştir, doğrulama görüntüleri eğitimde yoktur. Donanım: RTX 5070 Ti, batch 1, 640×640, her ölçümde `torch.cuda.synchronize`. Bu makinede GPU başka işlerle paylaşılır; bu yüzden gecikme ölçümü yapılandırmaları 15 tur boyunca dönüşümlü ölçer (tur başına 8 ölçüm; ızgarada 12 tur × 4 ölçüm) ve en küçük, ortanca ve p90 değerlerini yazar. En küçük değer çekişmesiz duruma en yakın tahmindir; mutlak değerler yine de yalnız göreli okunur.

**Parçalar, satır satır.**

- `W_makale`: D-FINE denklem (4)'ü olduğu gibi yazar (*a*, *c*, *N* parametreli, üç aralık). HF'nin `weighting_function` çıktısı `reg_scale = 4` ile ölçeklendiği için 4 ile bölünerek karşılaştırılır.
- `kenar_kod_coz`: denklem (2). Dağılım *P* (kenar başına *N* + 1 olasılık) ile *W*'nin iç çarpımı kaymayı verir; kenar = merkez ∓(yarı boyut + boyut·kayma). Kenar sırası (*l*, *t*, *r*, *b*); HF kodunun `distance2bbox` ile aynı.
- Bölüm 1: elle örnek (*N* = 8): *W*(*n*), iki katmanda dağılım ve kutu, FGL ağırlıkları *ω* ve CE, DDF ağırlıkları *α*, *β*, KL ve *T*².
- `tahmin_katmanlar`: model çıktısının her çözücü katmanını verir. RT-DETR'de `intermediate_logits` ve `intermediate_reference_points` zaten tüm katmanları taşır. D-FINE eval kipinde yalnız son katmanı saklar; çözücü modülünün `training` bayrağı geçici açılır (dropout ve ağırlıklar değişmez; kod bayrağı yalnız bu saklama için okur). Doğrulama: aynı 25 görüntüde normal çıkarım ile sıralı skor farkı ve AP.
- `coco_tespit`, `ap_hesapla`: 300 sorgu × 80 sınıf sigmoid skorlarından en yüksek 300 (sorgu, sınıf) çifti; isteğe bağlı sınıf bazlı NMS (IoU 0,7); sınıf indeksi sıralı COCO kimliğine eşlenir.
- Bölüm 2: kenar kod çözmeyi sıfırdan yeniden kur ve HF kutusuyla karşılaştır; skoru 0,5'i aşan son tahminlerde kenar dağılımlarının entropisi ve en büyük olasılığı; ilk kutu, katman 1 ve katman 2 kutusunun son kutuyla IoU'su; katman başına AP; NMS'in etkisi.
- Bölüm 3: kodlayıcı çıktısının biçimi (kanca ile), belirteç sayıları, dikkat girdisi, tek dönüştürücü katmanının GPU süresi (400 ve 8400 belirteç), kodlayıcı üst-300 öznitelikte skor ve IoU ölçümü, RT-DETR katman başına AP ve NMS.
- Bölüm 4: gecikme. Ağ, ağ + üst-300 seçimi, ağ + NMS; FP32 ve FP16. YOLO11n için NMS süresi ayrı ayrı güven eşiği 0,001 ve 0,25 ile 30 gerçek görüntüde ölçülür. YOLO26n'in uç başlığı (`end2end = True`) üst-300 çıktısını ağın içinde üretir; NMS yoktur. GPU başka süreçler tarafından kullanılıyorsa ölçüm öncesi %15 altına inmesi beklenir (çıktıda yazılı).
- Bölüm 5: çözünürlük (384, 512, 640) × sorgu (100, 200, 300) × çözücü katmanı (1, 2, 3) ızgarası; sorgu sayısı `config.num_queries` ile (kodlayıcı üst-*K* seçimi), çözücü katmanı `decoder.layers` dilimleyerek, çözünürlük girdi boyutuyla ayarlanır. Pareto cephesi sıfırdan yazılmış sıralamayla çıkar. RF-DETR'in 6468 yapılandırması ve belirteç aritmetiği.

Çıktı (`asama-5/kod/cikti/0020_cikti.txt`, birebir):

```

=== 1. FDR: ağırlık işlevi W(n) ve elle örnek ===
W(n), N=32, a=0.5, c=0.25: sıfırdan ve HF weighting_function/reg_scale en büyük fark = 2.38e-07
W(0), W(1), W(8), W(15), W(16), W(17), W(24), W(31), W(32) = -1.0000, -0.5000, -0.1992, -0.0190, 0.0000, 0.0190, 0.1992, 0.5000, 1.0000
komşu aday aralığı: merkez (n=15->16) 0.0190, kenar (n=1->2) 0.0530, n=0->1 0.5000; W(1)..W(N-1) aralığı (±a) düzgün bölünseydi 2a/(N-2) = 0.0333
kenar/merkez aralık oranı: 2.8; merkez adımı düzgün adımdan 1.75 kat ince

elle örnek N=8: n =       0       1       2       3       4       5       6       7       8
               W(n) = -1.0000 -0.5000 -0.2700 -0.1106  0.0000  0.1106  0.2700  0.5000  1.0000
  W(2) = c - c*(a/c+1)^((N-2n)/(N-2)) = 0.25 - 0.25*3^(4/6) = -0.2700
  W(3) = c - c*(a/c+1)^((N-2n)/(N-2)) = 0.25 - 0.25*3^(2/6) = -0.1106

katman 1 dağılımları P(n) (sol, üst, sağ, alt):
  sol: 0.0226 0.0226 0.0226 0.0614 0.1668 0.4534 0.1668 0.0614 0.0226
  üst: 0.0264 0.0264 0.0264 0.0264 0.0717 0.1949 0.5298 0.0717 0.0264
  sağ: 0.0276 0.0276 0.0276 0.0276 0.5550 0.2042 0.0751 0.0276 0.0276
  alt: 0.1111 0.1111 0.1111 0.1111 0.1111 0.1111 0.1111 0.1111 0.1111
kayma sum_n W(n)P(n) = 0.1017, 0.1772, 0.0323, 0.0000
başlangıç kutusu xyxy = [80.0, 50.0, 120.0, 110.0]
katman 1 kutu xyxy    = [75.933, 39.366, 121.293, 110.0]
katman 2: logit_2 = logit_1 + dlogit (denklem (3))
  sol: P2 = 0.0079 0.0079 0.0079 0.0214 0.1582 0.7092 0.0582 0.0214 0.0079   kayma 0.0964   en büyük olasılık 0.4534 -> 0.7092
  üst: P2 = 0.0083 0.0083 0.0083 0.0083 0.0226 0.1666 0.7468 0.0226 0.0083   kayma 0.2240   en büyük olasılık 0.5298 -> 0.7468
  sağ: P2 = 0.0104 0.0104 0.0104 0.0104 0.5662 0.3434 0.0282 0.0104 0.0104   kayma 0.0416   en büyük olasılık 0.5550 -> 0.5662
  alt: P2 = 0.1111 0.1111 0.1111 0.1111 0.1111 0.1111 0.1111 0.1111 0.1111   kayma 0.0000   en büyük olasılık 0.1111 -> 0.1111
katman 2 kutu xyxy    = [76.144, 36.558, 121.665, 110.0]

FGL: hedef kayma phi = 0.17; komşu adaylar n<-=5 (W=0.1106), n->=6 (W=0.2700)
  w_sol = |phi - W(n->)| / |W(n<-) - W(n->)| = 0.6273, w_sag = 0.3727; toplam 1.0000
  w_sol*W(n<-) + w_sag*W(n->) = 0.1700 (phi'ye eşit olmalı)
  sol kenar, katman 1: CE terimi = 1.1637; IoU ağırlıklı = 0.9310
  sol kenar, katman 2: CE terimi = 1.2755; IoU ağırlıklı = 1.0204

DDF (6): Km=3, Ku=5: eşleşen için alfa = IoU*sqrt(Km)/(sqrt(Km)+sqrt(Ku)) = 0.8*1.7321/3.9681 = 0.3492
  eşleşmeyen için beta = Conf*sqrt(Ku)/(sqrt(Km)+sqrt(Ku)) = 0.2*2.2361/3.9681 = 0.1127
  KL(öğretmen || öğrenci), T=5, sol kenar: 0.00770; T^2 ile çarpılmış 0.19245

=== Veri ve modeller ===
COCO val2017 ilk 500 görüntü (kimliğe göre sıralı); değerlendirme: pycocotools (Ders 0014 pycoco)
RT-DETR-R18: 20.17 M parametre, 3 çözücü katman, 300 sorgu
D-FINE-nano: 3.77 M parametre, 3 çözücü katman, 300 sorgu
sınıf eşlemesi: HF sınıf i -> sıralı COCO kimliği i; iki modelin adları aynı: 80/80; COCO adıyla birebir aynı: 74/80 (fark: darknet adları, ör. motorbike)
RT-DETR anchor_image_size = None
işlemci: boyut SizeDict(height=640, width=640, longest_edge=None, shortest_edge=None, max_height=None, max_width=None, min_pixels=None, max_pixels=None), normalleştirme False
kendi ön işlemimiz ile HF işlemcisi: en büyük fark 0.0039, ortalama 0.00000

=== 2. D-FINE-nano: FDR katman katman ===
çıkarım 13.6 sn; çıktı biçimi: logit (500, 3, 300, 80), kutu (500, 3, 300, 4)
hile (çözücü bayrağı) ile son katman = normal çıkarım? aynı 25 görüntüde ilk 300 sıralı skor farkı 0.00e+00; elementwise logit farkı 0.00e+00 (sorgu sırası yakın skorlarda değişebilir)
aynı 25 görüntüde AP: normal çıkarım 56.390, hile 56.390
  katman 1: kendi kenar kod çözmemiz ile HF kutusu en büyük fark 9.93e-08
  katman 2: kendi kenar kod çözmemiz ile HF kutusu en büyük fark 1.18e-07
  katman 3: kendi kenar kod çözmemiz ile HF kutusu en büyük fark 1.21e-07
kalıntı logit (3): katman 2 logit'i = HF'nin katman 2 çıktısı; kenar kod çözme farkı 1.2e-07 (float64 kod çözme, float32 ağ çıktısı)
100 görüntüde son katmanda skoru > 0.5 olan 625 tahmin:
  katman 1: kenar dağılımının entropisi ortalama 2.141 nat (düzgün dağılım: ln 33 = 3.497), en büyük olasılık ortalama 0.271
  katman 2: kenar dağılımının entropisi ortalama 2.036 nat (düzgün dağılım: ln 33 = 3.497), en büyük olasılık ortalama 0.300
  katman 3: kenar dağılımının entropisi ortalama 2.027 nat (düzgün dağılım: ln 33 = 3.497), en büyük olasılık ortalama 0.303
  ilk kutu kutusu ile son kutunun IoU'su: ortalama 0.9508, %5 alt dilim 0.8767
  katman 1 kutusu ile son kutunun IoU'su: ortalama 0.9518, %5 alt dilim 0.8850
  katman 2 kutusu ile son kutunun IoU'su: ortalama 0.9838, %5 alt dilim 0.9564
D-FINE-nano, çözücü katman 1/3 çıktısı (500 görüntü): AP 43.51, AP50 60.33, AP_küçük 24.07
D-FINE-nano, çözücü katman 2/3 çıktısı (500 görüntü): AP 45.33, AP50 62.09, AP_küçük 25.62
D-FINE-nano, çözücü katman 3/3 çıktısı (500 görüntü): AP 45.77, AP50 62.79, AP_küçük 25.81
D-FINE-nano son katman + NMS (IoU 0.7, sınıf bazlı): AP 45.83 (NMS'siz 45.77; fark +0.06)

=== 3. RT-DETR-R18: hibrit kodlayıcı, sorgu seçimi, katman başına AP ===
kodlayıcı çıktısı (S3, S4, S5): [(2, 256, 80, 80), (2, 256, 40, 40), (2, 256, 20, 20)]
belirteç sayıları: S3 6400, S4 1600, S5 400; toplam 8400
dikkat matrisi girdisi: çok ölçekli öz-dikkat 8400^2 = 70.560.000; AIFI (yalnız S5) 400^2 = 160.000; oran 441
yalnız S4 (ölçek içi) 1600^2 = 2.560.000; S3 6400^2 = 40.960.000
AIFI yalnız S5'te: belirteç oranı S5/toplam = 0.0476
tek dönüştürücü kodlayıcı katmanı (d=256, 8 baş, FFN 1024, GPU, FP32, batch 1): AIFI 400 belirteç 0.38 ms; üç ölçek birlikte 8400 belirteç 11.15 ms; oran 29.4
kodlayıcı üst-300 (seçilen sorgular): 30000 sorgu; skor>0.5 oranı 1.44%; skor>0.5 ve IoU>0.5 oranı 1.16%; skor>0.5 içinde IoU>0.5 payı 80.3%; Spearman(skor, IoU) = 0.186
çözücü son katman: 30000 sorgu; skor>0.5 oranı 1.73%; skor>0.5 ve IoU>0.5 oranı 1.37%; skor>0.5 içinde IoU>0.5 payı 79.0%; Spearman(skor, IoU) = 0.102
RT-DETR-R18, çözücü katman 1/3 çıktısı (500 görüntü): AP 46.00, AP50 62.59, AP_küçük 30.78
RT-DETR-R18, çözücü katman 2/3 çıktısı (500 görüntü): AP 48.74, AP50 65.58, AP_küçük 32.08
RT-DETR-R18, çözücü katman 3/3 çıktısı (500 görüntü): AP 49.75, AP50 66.38, AP_küçük 32.60
RT-DETR-R18 son katman + NMS (IoU 0.7, sınıf bazlı): AP 49.74 (NMS'siz 49.75; fark -0.02)

=== 4. Gecikme: NMS dahil ve hariç (batch 1, 640x640, RTX 5070 Ti) ===
GPU kullanımı (ölçüm öncesi, nvidia-smi): %16; 31 sn beklendi
WARNING Ultralytics settings updated to the latest schema. Existing values were preserved where possible. 
View Ultralytics Settings with 'yolo settings' or at 'C:\Users\MSI\AppData\Roaming\Ultralytics\settings.json'
Update Settings with 'yolo settings key=value', i.e. 'yolo settings runs_dir=path/to/dir'. For help see https://docs.ultralytics.com/usage/settings
parametre (M): YOLO11n 2.62, YOLO26n 2.57
YOLO11n NMS (IoU 0.7), güven eşiği 0.001: ortanca aday sayısı 385/8400, NMS süresi en küçük 0.63, ortanca 0.94 ms (p90 1.61)
YOLO11n NMS (IoU 0.7), güven eşiği 0.25: ortanca aday sayısı 35/8400, NMS süresi en küçük 0.62, ortanca 1.07 ms (p90 1.51)

model | duyarlılık | aşama | en küçük ms | ortanca ms | p90 ms   (GPU paylaşımlı: en küçük değer çekişmesiz duruma en yakın tahmindir)
YOLO11n | FP32 | model | 7.48 | 12.29 | 16.59
YOLO26n (NMS'siz uç) | FP32 | model | 11.23 | 16.90 | 23.12
RT-DETR-R18 | FP32 | model | 14.86 | 21.50 | 26.49
RT-DETR-R18 | FP32 | model+topk | 16.02 | 22.31 | 28.50
RT-DETR-R18 | FP32 | model+topk+NMS | 15.49 | 23.95 | 28.41
D-FINE-nano | FP32 | model | 21.69 | 31.13 | 38.46
D-FINE-nano | FP32 | model+topk | 20.69 | 33.65 | 39.94
D-FINE-nano | FP32 | model+topk+NMS | 22.92 | 33.54 | 42.62
YOLO11n | FP16 | model | 9.92 | 15.15 | 20.66
YOLO26n (NMS'siz uç) | FP16 | model | 15.48 | 22.00 | 31.04
RT-DETR-R18 | FP16 | model | 16.76 | 23.51 | 28.64
RT-DETR-R18 | FP16 | model+topk | 17.87 | 23.09 | 27.62
RT-DETR-R18 | FP16 | model+topk+NMS | 18.76 | 25.28 | 30.84
D-FINE-nano | FP16 | model | 23.85 | 33.08 | 39.52
D-FINE-nano | FP16 | model+topk | 22.41 | 32.80 | 39.91
D-FINE-nano | FP16 | model+topk+NMS | 25.14 | 34.30 | 41.13
YOLO11n | FP32 | NMS conf=0.001 | 0.63 | 0.94 | 1.61
YOLO11n | FP32 | NMS conf=0.25 | 0.62 | 1.07 | 1.51
FP32 (en küçük ms): YOLO11n model + NMS(conf 0.001) = 8.11 ms (yalnız model 7.48); RT-DETR-R18 model+topk = 16.02 ms; D-FINE-nano model+topk = 20.69 ms
FP16 (en küçük ms): YOLO11n model + NMS(conf 0.001) = 10.56 ms (yalnız model 9.92); RT-DETR-R18 model+topk = 17.87 ms; D-FINE-nano model+topk = 22.41 ms

=== 5. Eğitimsiz düğmeler: çözünürlük x sorgu x çözücü katmanı (RT-DETR-R18 üzerinde), Pareto cephesi ===
GPU kullanımı (ölçüm öncesi, nvidia-smi): %71; 20 sn beklendi
RF-DETR (makale Ek A): 11 çözünürlük x 7 yama boyu x 7 çözücü katmanı x 3 pencere x 4 sorgu = 6468 yapılandırma; bizim ızgara 3 x 3 x 3 = 27 (yalnız çıkarım düğmeleri; yama ve pencere RT-DETR'de yok)
200 görüntü, AP ve gecikme (FP32, batch 1); 27 yapılandırmadan Pareto cephesi 6 nokta:
  çözünürlük 512, sorgu 200, katman 1: AP 45.92, gecikme(en küçük) 10.91 ms
  çözünürlük 512, sorgu 200, katman 2: AP 48.47, gecikme(en küçük) 11.54 ms
  çözünürlük 512, sorgu 300, katman 2: AP 48.59, gecikme(en küçük) 13.86 ms
  çözünürlük 512, sorgu 100, katman 3: AP 48.73, gecikme(en küçük) 14.12 ms
  çözünürlük 512, sorgu 200, katman 3: AP 48.94, gecikme(en küçük) 14.44 ms
  çözünürlük 640, sorgu 300, katman 3: AP 50.13, gecikme(en küçük) 15.18 ms
tam yapılandırma (640, 300, 3): AP 50.13, 15.18 ms
gecikmeyi %20 azaltan en iyi nokta: (512, 200, 2): AP 48.47 (-1.66), 11.54 ms
cepheye girmeyen (baskın) nokta sayısı: 21 / 27
yalnız çözünürlük düğmesi: 384: AP 39.93, 14.75 ms; 512: AP 48.92, 16.74 ms; 640: AP 50.13, 15.18 ms
yalnız sorgu düğmesi: 100: AP 49.17, 15.47 ms; 200: AP 49.70, 16.48 ms; 300: AP 50.13, 15.18 ms
yalnız katman düğmesi: 1: AP 46.12, 12.71 ms; 2: AP 48.79, 14.72 ms; 3: AP 50.13, 15.18 ms

ViT belirteç sayısı T = (r/p)^2; tam dikkat T^2; w pencereli dikkat T^2/w (T, w'ye bölünür):
  r=384, p=16, w=1: T=576, dikkat girdisi T^2/w = 331.776
  r=384, p=16, w=4: T=576, dikkat girdisi T^2/w = 82.944
  r=640, p=16, w=1: T=1600, dikkat girdisi T^2/w = 2.560.000
  r=640, p=16, w=4: T=1600, dikkat girdisi T^2/w = 640.000
  r=640, p=8, w=4: T=6400, dikkat girdisi T^2/w = 10.240.000
  r=960, p=16, w=4: T=3600, dikkat girdisi T^2/w = 3.240.000

şekil: C:\iyex\githup\ml-yol-haritasi\asama-5\kod\cikti\0020_fdr_pareto.png
Toplam süre: 441.2 sn
```

![Sol: D-FINE ağırlık işlevi W(n) ve düzgün aralık. Orta: NMS dahil ve hariç gecikme. Sağ: RT-DETR-R18 için 27 yapılandırmanın gecikme ve AP düzlemi ile Pareto cephesi](gorsel/k7-sek-03.png)

**Okuma.**

- **Sıfırdan parçalar doğru.** *W*(*n*) HF'nin `weighting_function`/4 çıktısıyla 2,4×10⁻⁷ içinde aynı. Kenar kod çözme (denklem (2), (3), (4) birlikte) 500 görüntünün 3 katmanında HF kutusundan en çok 1,2×10⁻⁷ farklı. Katman başına çıktı için kullanılan çözücü bayrağı çıkarımı bozmaz: aynı 25 görüntüde sıralı skor farkı 0, AP 56,390 ve 56,390.
- **Dağılım katman katman keskinleşir.** Son katmanda skoru > 0,5 olan 625 tahminde kenar dağılımının entropisi 2,141 → 2,036 → 2,027 nat (düzgün dağılım ln 33 = 3,497); en büyük olasılık 0,271 → 0,300 → 0,303. Keskinleşme küçük: ortalama dağılım hâlâ geniştir. Bu, ağın kenar konumunda belirsizlik taşıdığını ve FDR'nin bu belirsizliği ifade edebildiğini gösterir; tek sayı tahmin eden bir başlık bunu gizlerdi.
- **Kutu asıl 2. ve 3. katmanda düzelir.** Son kutuyla IoU: ilk kutu 0,9508, katman 1 kutusu 0,9518, katman 2 kutusu 0,9838 (ortalama); %5 alt dilim 0,8767 → 0,8850 → 0,9564. Katman 1 neredeyse ilk kutudur; nedenini ölçmedik. Katman başına AP: 43,51; 45,33; 45,77; `AP_S`: 24,07; 25,62; 25,81. Beklenen azalan getiri.
- **RT-DETR-R18 katmanları.** AP 46,00; 48,74; 49,75; `AP_S` 30,78; 32,08; 32,60. Ara katman çıktıları kullanılabilir tespitçi: eğitimsiz hız ayarı mümkün. Makale Tablo 5'in biçimiyle aynı (R50, 6 katman); sayılar farklıdır (R18, 3 katman).
- **NMS kazandırmaz.** Son katman çıktısına NMS: RT-DETR-R18 49,75 → 49,74, D-FINE-nano 45,77 → 45,83. Fark ±0,06 içinde ve ters yönlü.
- **Hibrit kodlayıcı.** Belirteç sayıları 6400, 1600, 400 (toplam 8400, kodda kanca ile ölçüldü); dikkat matrisi girdisi 70 560 000 ve 160 000, oran 441. Tek bir dönüştürücü kodlayıcı katmanının GPU süresi: 400 belirteç 0,38 ms, 8400 belirteç 11,15 ms, oran 29,4. Süre oranı matris oranından (441) küçüktür: küçük girdide süreyi çekirdek başlatma ve belirteç başına (doğrusal) FFN işi belirler; nedeni ayrıca ölçmedik. Yine de AIFI, çok ölçekli dikkatin yaklaşık 1/29'u kadar sürer.
- **Sorgu seçimi ölçümü (sınırlı).** 100 görüntüde kodlayıcının seçtiği 30 000 sorgudan (görüntü başına 300) %1,44'ünün skoru > 0,5; %1,16'sı hem skor > 0,5 hem IoU > 0,5 (aynı sınıfın en iyi gerçek kutusuyla). Skoru > 0,5 olanların %80,3'ünün IoU'su > 0,5. Skor ile IoU arasındaki Spearman 0,186 (çözücü son katmanda 0,102). Bu ölçüm yalnız eğitilmiş modelde yapıldı: makalenin sıradan seçimle (Tablo 4: %0,30 → %0,67) karşılaştırmasını yeniden üretmez. Spearman'ın düşük çıkması, 300 sorgunun çoğunun düşük skorlu arka plan sorgusu olmasındandır; metrik kaba.
- **Gecikme (dikkat: GPU paylaşımlı).** Ölçüm öncesi `nvidia-smi` kullanımı Bölüm 4'te %16, Bölüm 5'te %71. En küçük değerlerle FP32, ağ: YOLO11n 7,48 ms; YOLO26n (uçtan uca, NMS yok) 11,23; RT-DETR-R18 14,86; D-FINE-nano 21,69. YOLO11n'e NMS (güven eşiği 0,001) en küçük 0,63 ms ekler: toplam 8,11 ms, NMS ağın %8'i. Aday sayısı 385 ve 35 iken en küçük NMS süresi 0,63 ve 0,62 ms: bu aralıkta ayırt edilmedi; kalabalık sahnede (binlerce aday) ölçülmedi. DETR'lerde ağ + üst-300 seçimi: RT-DETR-R18 16,02, D-FINE-nano 20,69 ms. Parametre sayısı gecikmeyi belirlemez: D-FINE-nano 3,77 M parametreyle 20,2 M parametreli RT-DETR-R18'den yavaş çıktı (deforme dikkat ve çözücü işi, küçük girdide çekirdek sayısı; nedeni ölçmedik). FP16 bu küçük modellerde batch 1'de FP32'den hızlı çıkmadı (YOLO11n 7,48 → 9,92; RT-DETR-R18 14,86 → 16,76 ms).
- **Eğitimsiz düğmeler (27 yapılandırma).** AP düğmelere göre (diğerleri tam): çözünürlük 384 / 512 / 640 için 39,93 / 48,92 / 50,13; sorgu 100 / 200 / 300 için 49,17 / 49,70 / 50,13; katman 1 / 2 / 3 için 46,12 / 48,79 / 50,13. Sorgu düğmesi en ucuz kayıp verir (300 → 100: −0,96 AP; RF-DETR makalesinin gözlemiyle uyumlu). Pareto cephesi 6 noktadır, 21 nokta baskın. Gecikme ekseni bu çalıştırmada güvenilir değil: "yalnız çözünürlük" satırında 640 (15,18 ms), 512'den (16,74) ve 384'ten (14,75) hızlı çıktı, fizikle çelişir. Bu yüzden cephedeki gecikme değerleri kaba okunur; AP ekseni ve yöntem geçerlidir. Çekişmesiz GPU'da yeniden ölçüm Ders 0021'de yapılır.
- **RF-DETR aritmetiği.** 11·7·7·3·4 = 6468 yapılandırma (makalenin Ek A çıkarım listesi 8 yama boyu içerir, 14 dâhil; metindeki 6468 toplamı 7 yama boyuyla tutar). *r* = 640, *p* = 16: *T* = 1600, tam dikkat 2,56 milyon; 4 pencereyle 0,64 milyon. *p* = 8 ile *T* = 6400: 4 pencereyle 10,24 milyon (yama boyunu yarıya indirmek maliyeti 16 katına çıkarır).

### Sık yapılan hatalar

**Hata 1: YOLO gecikmesini NMS'siz, DETR gecikmesini tam ölçmek.** Belirti: "DETR YOLO'dan yavaş" ya da tersi sonucu ölçüm düzenine göre değişir. Neden: NMS ağdan ayrı bir adımdır ve aday sayısı ile örtüşmeye bağlı olarak artar. Kodda YOLO11n için NMS en küçük 0,63 ms (güven eşiği 0,001, ortanca 385 aday) ve 0,62 ms (eşik 0,25, ortanca 35 aday) ölçüldü: bu aralıkta ayırt edilmedi ve ağın (7,48 ms) %8'i kadar. Kalabalık sahnede binlerce aday için ölçülmedi. RF-DETR makalesi (§4) YOLO gecikmelerinin sık sık NMS'siz verildiğini yazar. Düzeltme: gecikme = ön işlem + ağ + son işlem (NMS dahil), AP ölçümünün eşiğiyle (0,001) ve dağıtım eşiğiyle ayrı ayrı; DETR'de üst-*K* seçimi dahil.

**Hata 2: Doğruluğu FP32, gecikmeyi FP16 ile raporlamak.** Belirti: hızlı ama bozuk model. Neden: RF-DETR makalesi (Tablo 1) D-FINE'ın naif FP16 dönüşümünün AP'yi 0,5'e düşürdüğünü, ONNX opset 17 ile dışa aktarmanın düzelttiğini bildirir; YOLOv8 ve YOLOv11'de de FP16'da AP düşer. Düzeltme: aynı model dosyasıyla hem AP hem gecikme ölç.

**Hata 3: DETR çıktısına NMS eklemek.** Belirti: NMS'siz tasarımdan beklenen kazanç yok; gecikme artar. Neden: bire-bir eşleme çift kutuyu eğitimde cezalandırır. Kodda 500 görüntüde AP: RT-DETR-R18 NMS'siz 49,75, NMS ile 49,74; D-FINE-nano 45,77 ve 45,83. Fark ±0,06 içinde, yani gürültü düzeyinde; NMS bir şey kazandırmaz, süre ekler. Düzeltme: DETR ailesinde yalnız skor ve üst-*K*; NMS'i çıkar.

**Hata 4: Eğitimde görülmemiş düğmeyi çıkarımda çevirmek.** Belirti: AP beklenmedik çöker. Neden: RT-DETR-R18 640 piksel için eğitildi; çıkarımda 384'e inince AP 50,13'ten 39,93'e düştü (200 görüntü, aynı model). RT-DETR'in makalesi yalnız çözücü katman sayısının eğitimsiz ayarlanabildiğini söyler. RF-DETR'de çözünürlük, yama boyu ve diğer düğmeler eğitimde örneklendiği için çıkarımda serbesttir. Düzeltme: düğmenin eğitim aralığında olduğundan emin ol; değilse AP'yi ölç.

**Hata 5: W(n) ölçeğini ve kenar yönünü karıştırmak.** Belirti: kutu kaymış ya da dörde katlanmış. Neden: HF `weighting_function` değerleri `reg_scale = 4` ile çarpılmış verir ve `distance2bbox` içinde bölünür; makaledeki *W*(*n*) ±*a* aralığındadır. Kodda *W*ₘₐₖₐₗₑ ile HF/4 arasındaki fark 2,4×10⁻⁷; bölmeden karşılaştırınca 4 kat. Kayma da kutu boyutuyla çarpılır (*W* yatay, *H* dikey). Düzeltme: ölçeği tek yerde sabitle, kenar sırasını (*l*, *t*, *r*, *b*) yaz.

**Hata 6: Paylaşılan GPU'da gecikmeyi tek çalıştırmayla ölçmek.** Belirti: Pareto cephesi fizikle çelişir. Neden: başka süreçler GPU'yu kullanırken ölçüm şişer. Kodun çıktısında ölçüm öncesi GPU kullanımı Bölüm 5'te %71'di ve "yalnız çözünürlük" satırında 640 (15,18 ms), 512'den (16,74) ve 384'ten (14,75) hızlı çıktı; bu mümkün değildir. Düzeltme: `nvidia-smi` ile boşluğu bekle; yapılandırmaları dönüşümlü ve çok turda ölç; en küçük ve ortanca değeri birlikte yaz; RF-DETR makalesinin yaptığı gibi ileri geçişler arasına bekleme koy (Tablo 1).

**Hata 7: Pareto cephesini tek veri kümesinde çıkarıp başka veriye taşımak.** Belirti: COCO'da en iyi görünen yapılandırma kendi verinde kötüdür. Neden: RF-DETR makalesi (Giriş) güncel uzmanların COCO'ya aşırı uyduğunu, yeni veri dağılımında genellemenin zayıfladığını yazar; sorgu sayısının Pareto-en iyi değeri veri kümesindeki ortalama nesne sayısına bağlıdır (Bölüm 3). Düzeltme: cepheyi hedef doğrulama kümesinde çıkar (Ders 0021).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** D-FINE'ın ağırlık işlevi *W*(*n*) (*N* = 32, *a* = 1/2, *c* = 1/4) merkezde komşu adaylar arasında 0,0190, kenara yakın *n* = 1 → 2 arasında 0,0530 aralık bırakır. Bu tasarımın gerekçesi nedir?

a) Uçlardaki kutular daha çok bulunduğu için uç adaylar daha sık örneklenir

b) İlk kutu çoğunlukla doğruya yakındır: küçük düzeltmeler ince, nadir büyük düzeltmeler iri adımlarla temsil edilir; böylece aynı aday sayısıyla hem hassasiyet hem erişim sağlanır

c) Eşit aralıklı ağırlık kutu kenarlarını temsil edemez

d) Dağılımın softmax'ının sayısal olarak kararlı olması için merkez ağırlıkları küçük tutulur

**Soru 2.** RT-DETR'de AIFI yalnız *S*₅'e (400 belirteç) uygulanır; tam çok ölçekli öz-dikkat *S*₃ + *S*₄ + *S*₅ = 8400 belirteçtir. Girdi 960×960'a çıkarılırsa tam dikkat ile AIFI'nin dikkat matrisi girdi sayıları oranı ne olur ve AIFI'yi *S*₄ ve *S*₅ üzerinde ortak çalıştırmak AIFI'ye göre kaç kat pahalıdır?

a) Oran 441'den büyük olur (çözünürlükle artar); *S*₄ + *S*₅ ortak: 4 kat

b) Oran 21; *S*₄ + *S*₅ ortak: 5 kat

c) Oran 441; *S*₄ + *S*₅ ortak: 5 kat

d) Oran 441; *S*₄ + *S*₅ ortak: 25 kat

**Soru 3.** Kodda 500 görüntüde RT-DETR-R18'in çözücü katman 1, 2, 3 çıktılarının AP'si 46,00; 48,74; 49,75; D-FINE-nano'nunki 43,51; 45,33; 45,77 çıktı. Bu ölçüm RT-DETR makalesinin "eğitimsiz hız ayarı" iddiasıyla nasıl ilişkilidir?

a) Ara katman çıktıları kullanılabilir tespitçidir (yardımcı kayıp sayesinde), AP en çok ilk katmandan ikinciye artar; son katman en az kazandırır; katman seçimi gecikme bütçesine göre yapılır

b) Ara katmanlar kullanılamaz, çünkü AP son katmana kıyasla yarıya düşer

c) Her katman aynı AP'yi verir, bu yüzden son katmanları hep atmalısın

d) Ölçüm yalnız D-FINE için geçerlidir; RT-DETR'de çözücü katman atmak AP'yi sıfırlar

**Soru 4.** Kodda 500 görüntüde son çözücü katman çıktısına sınıf bazlı NMS (IoU 0,7) eklenince AP: RT-DETR-R18 49,75 → 49,74; D-FINE-nano 45,77 → 45,83. Doğru yorum hangisidir?

a) NMS D-FINE'ı iyileştirir; bu yüzden DETR'e her zaman NMS koymalı

b) NMS RT-DETR'i bozar, bu yüzden DETR'lerde NMS tehlikelidir

c) Fark ±0,06 AP içinde, yani gürültü düzeyinde: bire-bir eşleme çift kutuyu zaten bastırmış; NMS kazandırmaz, yalnız süre ekler

d) Ölçüm yanlıştır: DETR çıktısı yüzlerce çift kutu içerir ve NMS en az %5 AP kazandırmalıdır

**Soru 5.** RF-DETR makalesi tek eğitimle 6468 yapılandırmayı değerlendirir. Kodda RT-DETR-R18 (yalnız çözünürlük/sorgu/katman) 27 yapılandırmadan 6 noktalık cephe çıkardı; 21 nokta baskındı. Hangi ifade doğrudur?

a) Baskın nokta hem yavaş hem yanlıştır; cephe tüm noktalar eşit gecikmedeyken en doğru olanı seçer

b) Baskın nokta, başka bir noktadan hem daha yavaş (ya da eşit) hem daha az doğru (ya da eşit) olandır; cepheyi sıralamayla çıkarırız: gecikmeye göre sırala, AP'si o ana dek en yüksek olanı aşanları tut

c) Ağırlık paylaşımlı eğitim olmadan da her çözünürlük için AP korunur; bu yüzden RF-DETR'e gerek yoktur

d) Cephe her zaman en az 20 noktadan oluşur

### Kendin yap

1. **Elle FDR.** Kutu (*x*, *y*, *W*, *H*) = (50; 40; 20; 30), *N* = 8, *a* = 1/2, *c* = 1/4. Sağ kenarın dağılımı Pr(*n*) = (0, 0, 0, 0, 0,2, 0,3, 0,4, 0,1, 0), *n* = 0, …, 8. (a) Sağ kenarın kaymasını ve konumunu bul. (b) Gerçek sağ kenar *x* = 63; *ϕ*, `ω_(←)`, `ω_(→)` ve FGL'nin CE terimini bul (IoU = 0,9 ile ağırlıkla). (c) Bu *ϕ* için CE'nin teorik en küçük değeri nedir? **Cevap:**  (a) *W*(4, …, 7) = 0; 0,1106; 0,2700; 0,5000. Kayma = 0,3·0,1106 + 0,4·0,2700 + 0,1·0,5 = 0,0332 + 0,1080 + 0,0500 = 0,1912. Sağ kenar *x*ᵣ = 50 + 10 + 20·0,1912 = 63,82. (b) *d*₀ = *W*/2 = 10 (sağ kenar *x* = 60); gerçek uzaklık 63 − 50 = 13; *ϕ* = (13 − 10)/20 = 0,15. Komşular *W*(5) = 0,1106, *W*(6) = 0,2700 (fark 0,1595). `ω_(←) = |0,15 − 0,2700|/0,1595 = 0,7527`, `ω_(→) = |0,15 − 0,1106|/0,1595 = 0,2473`. Kontrol: 0,7527·0,1106 + 0,2473·0,2700 = 0,1500. Pr(5) = 0,3, Pr(6) = 0,4: CE = 0,7527·1,2040 + 0,2473·0,9163 = 0,9063 + 0,2266 = 1,1328. IoU ile 0,9·1,1328 = 1,0195. (c) En küçük değer *H*(*ω*) = −0,7527 ln 0,7527 − 0,2473 ln 0,2473 = 0,2144 + 0,3450 = 0,5594 (Gibbs; Pr(5) = 0,7527, Pr(6) = 0,2473 iken). Şimdiki dağılım Pr(5) + Pr(6) = 0,7 ile kütlenin 0,3'ünü başka adaylara dağıtıyor; bu yüzden kayıp en küçüğün iki katı.
2. **Melez kodlayıcının maliyeti.** Girdi 960×960. (a) *S*₃, *S*₄, *S*₅ belirteç sayıları ve tam dikkat girdisi. (b) Yalnız AIFI girdisi ve oran. (c) AIFI'yi *S*₄ ve *S*₅ üzerinde ortak (*S*₄ ve *S*₅ birleştirilmiş tek dizi) çalıştırsan oran ne olur? **Cevap:**  (a) 960/8 = 120: 14 400; 60² = 3600; 30² = 900. Toplam 18 900; tam dikkat 18 900² = 357 210 000. (b) AIFI: 900² = 810 000. Oran 357 210 000/810 000 = 441 (girdiden bağımsız: 21²). (c) *S*₄ + *S*₅: 3600 + 900 = 4500 belirteç; 4500² = 20 250 000. AIFI'ye göre 20 250 000/810 000 = 25 kat pahalı ((5)²); tam dikkate göre 357 210 000/20 250 000 = 17,6 kat ucuz.
3. **Hız ayarı ve Pareto cephesi.** RT-DETR makalesi Tablo 5 (6 katmanlı eğitim): katman 1-6 için AP 49,1; 51,3; 52,4; 52,7; 53,0; 53,1, gecikme 7,0; 7,5; 7,9; 8,3; 8,8; 9,3 ms. (a) 8,5 ms bütçesinde hangi katmanı seçersin? (b) 5 → 6 geçişinin marjinal AP/ms'si nedir? (c) Tablo 3'teki değişkenler (gecikme ms, AP): A (7,2; 43,0), B (11,1; 44,9), C (13,3; 45,6), D (12,2; 46,4), D\_*S*5 (7,9; 46,8), E (9,3; 47,9). Pareto cephesini bul. **Cevap:**  (a) Bütçeye sığan en derin katman 4 (8,3 ms; AP 52,7). Katman 5 8,8 ms ile bütçeyi aşar. (b) (53,1 − 53,0)/(9,3 − 8,8) = 0,1/0,5 = 0,2 AP/ms; 1 → 2 geçişinde 4,4 AP/ms. Son katman 22 kat daha az kazandırır. (c) Gecikmeye göre sırala: A (7,2; 43,0) ilk nokta, cepheye girer. D\_*S*5 (7,9; 46,8) AP'si 43,0'ı aşar, girer. E (9,3; 47,9) 46,8'i aşar, girer. B (11,1; 44,9) 47,9'dan küçük, baskın; D (12,2; 46,4) ve C (13,3; 45,6) de baskın (E hem hızlı hem daha doğru). Cephe `{A, D_S5, E}`. Yani çok ölçekli kodlayıcıyı (B, C) ve ölçek içi her yerde dikkati (D) sürdürmek, E'ye göre hem yavaş hem daha az doğrudur.

**Medium yazısı fikri.** Başlık: "Gerçek zamanlı DETR'ler NMS'i nasıl yendi: AIFI, FDR ve eğitimsiz düğmeler." Üç şekil: (1) Şekil 1'deki melez kodlayıcı ve 441 katlık dikkat farkı; (2) kod çıktısındaki *W*(*n*) grafiği (sol panel); (3) 27 yapılandırmanın Pareto cephesi (sağ panel).

## Konu 8: Proje: YOLO26, RT-DETR ve D-FINE karşılaştırması

### Önce hatırla

Ön koşul: Ders 0014-0020. Bu derste yeni bir model yok; yeni olan ölçüm disiplinidir. Üç soru:

**Soru 1.** Soru 1 ([Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html)): COCO AP kaç IoU eşiği ve kaç geri çağırma noktası kullanır; `pycocotools` ile kendi değerlendiricin aynı sayıyı vermeli mi?

**Soru 2.** Soru 2 ([Ders 0020](0020-gercek-zamanli-detr.html)): DETR çıktısına NMS eklemek neden AP'yi anlamlı değiştirmedi ve YOLO26n'in uç başlığı bununla nasıl ilişkili?

**Soru 3.** Soru 3 ([Aşama 3, Ders 0030](../../asama-3/lessons/0030-deney-takibi-yeniden-uretilebilirlik.html)): Tek tohumla alınmış bir doğruluk farkı neden kanıt sayılmaz?

### Neden gerekli

"YOLO mu, DETR mi?" sorusunun cevabı makale tablosunda değil, *senin verinde ve senin donanımında* aranır. Makale tabloları farklı eğitim reçetesi, farklı veri artırma, farklı gecikme ölçümü kullanır (Ders 0020, Hata 2). Bu yüzden karşılaştırma hattının kendisi bir mühendislik ürünüdür ve her halkasında sessiz bir hata yatar:

- **Veri bölme.** Aynı videonun komşu kareleri neredeyse aynıdır. Kareleri rastgele bölersen doğrulama kümesi eğitim kümesinin kopyası olur ve AP şişer.
- **Eşit bütçe.** Çözünürlük, epoch, yığın, artırma ve değerlendirici ortak olmalı; farklı olan her şey ayrıca belirtilmeli.
- **Belirsizlik.** Küçük doğrulama kümesinde ve az tohumla iki modelin farkı çoğu zaman gürültü içindedir; bunu sayıyla göstermen gerekir.
- **Gecikme.** GPU eşzamansızdır; ölçüm senkronsuz yapılırsa yanlış aşamaya yazılır. NMS gibi son işleme, ağ süresinin dışında kalırsa YOLO haksız yere hızlı görünür.

Dersin ekseni: *bir model farkını raporlamadan önce o farkın hangi kaynağa (model, tohum, doğrulama kümesi, ölçüm düzeni, sızıntı) ait olduğunu nasıl ayıracağız?*

### Sezgi

**Video, kare ve sızıntı.** Bir klip, 24 karelik bir akıştan her 3. karenin alınmasıyla en çok 8 kare verir; komşu kareler arasında kamera biraz kayar, ölçek biraz değişir, nesneler aynı kalır. Bu derste klipler COCO val2017 görüntülerinden sentetik üretilir: her görüntüden yavaşça yakınlaşan ve kayan bir pencere kırpılır. Gerçek video değildir; ama "komşu kareler birbirinin kopyası" özelliğini ve kutu etiketlerinin kesin bilinmesini sağlar. Şekil 1'de iki bölme düzeni var: kare düzeyinde bölmede her klibin kareleri iki tarafa dağılır; klip düzeyinde bölmede bir klibin bütün kareleri aynı tarafta kalır.

![Kare düzeyinde sızıntılı bölme ile klip düzeyinde temiz bölme: dört klip, her biri dört kare; doğrulama kareleri kalın çerçeveli](gorsel/k8-sek-01.png)

*Şekil 1. İki bölme düzeni. Kare düzeyinde bölmede doğrulamadaki her kare için aynı klipten yakın kopyalar eğitimde bulunur; klip düzeyinde bölmede hiçbiri yoktur (Bölüm 1 çıktısı: ortak klip 56'ya karşı 0).*

**Adil karşılaştırma bir bütçe sorusudur.** Üç model aynı 305 eğitim karesini, aynı 640 girdiyi, aynı yığın boyunu (8), aynı epoch sayısını (20) ve aynı artırmayı (yalnız yatay çevirme) görür. Üç ayrı yaklaşım seçilir: YOLO26n (Ultralytics, ağ içinde bire-bir uç başlık), RT-DETR-R18 (Hugging Face), D-FINE-nano (Hugging Face). Hepsi COCO ön eğitimli ağırlıktan başlar; sınıf başlıkları 5 sınıfa (person, bicycle, car, bus, truck) yeniden kurulur.

**Belirsizlik iki ayrı kaynaktan gelir.** (1) *Eğitim rastgeleliği*: tohum 0, 1, 2 ile üç ayrı eğitim; ortalama ve standart sapma. (2) *Doğrulama kümesi örneklemesi*: 18 klibin yerine koyarak yeniden çekilmesi (bootstrap); yüzdelik aralık. İkisi birbirinin yerine geçmez; Şekil 2 ikisini birlikte gösterir.

![Üç modelin AP değeri: tohum noktaları, tohum ortalaması ve klip düzeyinde bootstrap yüzde 95 aralığı; aralıklar büyük ölçüde çakışır](gorsel/k8-sek-02.png)

*Şekil 2. AP, tohum noktaları ve bootstrap aralığı (Bölüm 3-4 çıktısı). RT-DETR-R18 ve D-FINE-nano aralıkları neredeyse tamamen çakışır; YOLO26n'in aralığı ikisinin altında ama RT-DETR ile D-FINE'ın alt uçlarına değer.*

### Matematik: adım adım

**Gösterim.** *K*: klip sayısı; *m*: klip başına kare. *p*: bir karenin eğitimde olma olasılığı. APₜ: IoU eşiği *t* için AP; *r*: geri çağırma; *p*ₐᵣₐ(*r*): ara değerli kesinlik. *x*₁, …, *x*ₙ: *n* tohumun AP'leri; *x̄* ortalama; *s* örnek standart sapması. *t*ᵢ: gecikme ölçümü. Ders 0014'ün IoU ve AP tanımları, Ders 0020'nin üst-*K* ve NMS'siz çıktı biçimi aynen kullanılır.

#### 1. Sızıntı olasılığı ve sızıntı ölçüsü

![Türetme kartı: 1. Sızıntı olasılığı ve sızıntı ölçüsü](gorsel/k8-tur-01.png)

*Türetme kartı: Sızıntı olasılığı ve sızıntı ölçüsü (adımlar numaralı).*

#### 2. Etiket dönüşümü: kutuyu kırpmaya taşıma ve COCO biçimi

![Türetme kartı: 2. Etiket dönüşümü: kutuyu kırpmaya taşıma ve COCO biçimi](gorsel/k8-tur-02.png)

*Türetme kartı: Etiket dönüşümü: kutuyu kırpmaya taşıma ve COCO biçimi (adımlar numaralı).*

#### 3. AP'nin tanımı (Ders 0014) ve bu projedeki seçimler

![Türetme kartı: 3. AP'nin tanımı (Ders 0014) ve bu projedeki seçimler](gorsel/k8-tur-03.png)

*Türetme kartı: AP'nin tanımı (Ders 0014) ve bu projedeki seçimler (adımlar numaralı).*

#### 4. Üç modelin çıktısını ortak biçime getirmek

![Türetme kartı: 4. Üç modelin çıktısını ortak biçime getirmek](gorsel/k8-tur-04.png)

*Türetme kartı: Üç modelin çıktısını ortak biçime getirmek (adımlar numaralı).*

#### 5. Tohum belirsizliği: ortalama, *s*, standart hata, *t* aralığı

![Türetme kartı: 5. Tohum belirsizliği: ortalama, s, standart hata, t aralığı](gorsel/k8-tur-05.png)

*Türetme kartı: Tohum belirsizliği: ortalama, s, standart hata, t aralığı (adımlar numaralı).*

#### 6. Doğrulama kümesi belirsizliği: klip düzeyinde bootstrap

![Türetme kartı: 6. Doğrulama kümesi belirsizliği: klip düzeyinde bootstrap](gorsel/k8-tur-06.png)

*Türetme kartı: Doğrulama kümesi belirsizliği: klip düzeyinde bootstrap (adımlar numaralı).*

#### 7. Gecikme: eşzamansız GPU ve uçtan uca süre

![Türetme kartı: 7. Gecikme: eşzamansız GPU ve uçtan uca süre](gorsel/k8-tur-07.png)

*Türetme kartı: Gecikme: eşzamansız GPU ve uçtan uca süre (adımlar numaralı).*

#### 8. Bellek

![Türetme kartı: 8. Bellek](gorsel/k8-tur-08.png)

*Türetme kartı: Bellek (adımlar numaralı).*

#### 9. Hata dökümü: sabit eşikte kesinlik ve anma

![Türetme kartı: 9. Hata dökümü: sabit eşikte kesinlik ve anma](gorsel/k8-tur-09.png)

*Türetme kartı: Hata dökümü: sabit eşikte kesinlik ve anma (adımlar numaralı).*

### Elle örnek

Her ara sayı kodla doğrulanmıştır (Bölüm 8 çıktısı: `--asama elle`).

**A. Bir kutuyu kırpmaya taşı.** Özgün görüntü 640×480; COCO kutusu (*x*, *y*, *w*, *h*) = (100, 50, 200, 100), yani *x*₂ = 300, *y*₂ = 150. Kırpma `(x_0, y_0, c_w, c_h) = (20, 10, 576, 432)` (*s* = 0,9). Kutu pencere içinde kalır, kesilme yok. Ölçekler: 640/576 = 1,1111, 640/432 = 1,4815.

![Tablo](gorsel/k8-tab-01.png)

Alan 32 921,8 ≥ 9216: kutu *büyük* dilimine girer.

**B. Sızıntı olasılığı.** 305/449 = 0,6793; 1 − 0,6793 = 0,3207; ln 0,3207 = −1,1372; ×7 = −7,960; `e^(−7,960) = 0,00035`. Çıktıdaki ölçülen değer: kare düzeyinde bölmede en yakın eğitim karesinin aynı klipten olduğu doğrulama oranı 1,00; klip düzeyinde 0,00.

**C. Tohum ortalaması ve *s* (RT-DETR-R18, FP32).** AP: 45,68; 52,94; 46,74.

![Türetme kartı: ](gorsel/k8-tur-10.png)

*Türetme kartı:  (adımlar numaralı).*

Aynı hesap D-FINE-nano için (AP 45,18; 41,10; 41,08): ortalama 42,4512; *s* = 2,3625; SE = 1,3640; yarı genişlik 5,869; aralık [36,58; 48,32]. Ortalama farkı 48,4534 − 42,4512 = 6,0022 AP; iki aralık çakışır (38,71-48,32). YOLO26n için: ortalama 27,3138, *s* = 1,6581, aralık [23,19; 31,43]: ayrık, yani YOLO26n bu reçetede iki DETR'in altındadır (reçete yan etkisi için Hata 4).

**D. Hata dökümünden kesinlik ve anma.** RT-DETR-R18: TP = 491, FP = 313, FN = 178. TP + FN = 669 `\checkmark`. Kesinlik 491/804 = 0,6107; anma 491/669 = 0,7339; *F*₁ = 982/(982 + 313 + 178) = 982/1473 = 0,6667. D-FINE-nano: TP 527, FP 491, FN 142: kesinlik 527/1018 = 0,5177, anma 527/669 = 0,7877, *F*₁ = 0,6248. YOLO26n: TP 229, FP 62, FN 440: kesinlik 229/291 = 0,7869, anma 229/669 = 0,3423, *F*₁ = 0,4771.

Kaçan oranları (kaçan / toplam): orta kutuda YOLO26n 254/380 = 0,668, RT-DETR 107/380 = 0,282, D-FINE 104/380 = 0,274; büyük kutuda 167/270 = 0,619, 57/270 = 0,211, 29/270 = 0,107.

**E. FPS ve bellek.** Ortancalar: YOLO26n NMS'siz 16,74 ms → 1000/16,74 = 59,74 FPS; RT-DETR-R18 20,32 ms → 49,21 FPS; D-FINE-nano 31,17 ms → 32,08 FPS. NMS'in ek süresi: 2,21 − 1,05 = 1,16 ms. RT-DETR-R18 ağırlığı: 20,08×10⁶·4 = 80,32×10⁶ bayt = 76,6 MB; FP16'da yarısı 38,3 MB (oran 2,00).

### Kod: veri hattı, üç modelin ince ayarı, ölçüm

Dosya: `asama-5/kod/0021_tespit_karsilastirma.py`. Ders 0014'ün `pycoco` ve `coco_degerlendir` işlevleri `importlib` ile içe aktarılır (yeniden yazılmaz). Aşamalar: `hazirla` (veri), `egit` (`--model yolo26|rtdetr|dfine|yolo26_sizinti`), `olc` (değerlendirme, gecikme, bellek, şekiller), `elle` (elle örnek doğrulaması). Komut:

```
asama-5\.venv-gpu\Scripts\python.exe -X utf8 araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe asama-5\kod\0021_tespit_karsilastirma.py --asama hepsi
```

Ortam: Python 3.12, PyTorch 2.15 (cu132), Transformers 5.24 (`PekingU/rtdetr_r18vd`, `ustc-community/dfine-nano-coco`), Ultralytics 8.4.223 (`yolo26n.pt`), NumPy, Matplotlib, pycocotools; GPU RTX 5070 Ti. Veri: COCO val2017'nin yerel 500 görüntülük alt kümesi (`asama-5/veri/coco`). `--asama hepsi` tek komuttur ama eğitimi yeniden yapar (toplam yaklaşık 25 dakika); bu derste aşamalar ayrı ayrı çalıştırıldı (`hazirla`, üç `egit` çağrısı, `olc`, `elle`) ve çıktılar `kod/cikti/0021_cikti.txt` dosyasında birleştirildi. Tek çalıştırma süreleri: her eğitim 126-222 sn, `olc` 513 sn.

**Parçalar, satır satır.**

- `hazirla`: 58 klip (üst sınır 60; 500 görüntüden ≥ 2 kutulu ve ≥ 1 person-dışı sınıflı olanlar 58 çıktı; biri, 52 numaralı, hiç kutulu kare vermedi: kare üreten klip 57), klip başına 24 karelik yörüngenin her 3. karesi. Kutular kırpmaya taşınır (Bölüm 2). İki bölme: klip düzeyinde (temiz) ve kare düzeyinde (sızıntılı, aynı doğrulama boyu). Aşağıdaki blok bölmeyi kurar.
- `egit_hf` (RT-DETR, D-FINE): AdamW, lr = 2×10⁻⁴ (omurgada 10× küçük), ısınma 30 adım ve kosinüs; yatay çevirme (kutu *c*ₓ → 1 − *c*ₓ); gradyan norm kırpma 0,1. 20 epoch × 39 adım = 780 adım.
- `egit_yolo`: Ultralytics `train`; AdamW (lr₀ = 10⁻³, kosinüs); mozaik, mixup, HSV, ölçek, kaydırma kapalı; yalnız yatay çevirme; 20 epoch, yığın 8, `amp=False`. Reçete HF yolundan *aynı değildir* (Hata 4).
- `Yolo26.sonisle` / `Detr.sonisle`: üç modelin çıktısını (kutu, skor, sınıf) biçimine getirir (Bölüm 4).
- `hata_analizi`: Bölüm 9'daki sınıflama kuralı.
- `gecikme`: dönüşümlü ölçüm, aşama başına senkron.
- `olc` Bölüm 4: klip düzeyinde bootstrap (aşağıdaki blok).

Bölmeyi kuran satırlar:

```
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(kaynak)).tolist()
    egit_klip = set(perm[:N_EGIT_KLIP])
    temiz = {"egit": [f["id"] for f in kareler if f["clip"] in egit_klip],
             "val": [f["id"] for f in kareler if f["clip"] not in egit_klip]}
    n_val = len(temiz["val"])
    idx = rng.permutation(len(kareler)).tolist()                    # sızıntılı: kare düzeyinde rastgele, aynı val boyu
```

Hata sınıflaması ve kaçan kutu sayımı:

```
        eslesen = np.zeros(len(G), bool)
        iou = box_iou(torch.tensor(b), G).numpy() if len(b) else np.zeros((0, len(G)))
        for j in np.argsort(-s):
            ayni = np.where((gc == c[j]) & ~eslesen & (iou[j] >= 0.5))[0]
            if len(ayni):
                g = ayni[iou[j][ayni].argmax()]; eslesen[g] = True; tp += 1
            elif len(G) and ((gc == c[j]) & (iou[j] >= 0.5)).any():
                fp_yin += 1
            elif len(G) and ((gc != c[j]) & (iou[j] >= 0.5)).any():
                fp_sinif += 1
            elif len(G) and ((gc == c[j]) & (iou[j] >= 0.1)).any():
                fp_konum += 1
            else:
                fp_arka += 1
        for g in range(len(G)):
            a = (G[g, 2] - G[g, 0]).item() * (G[g, 3] - G[g, 1]).item()
            boy = "small" if a < 32 ** 2 else ("medium" if a < 96 ** 2 else "large")
            gtn[boy] += 1
            if not eslesen[g]:
```

Gecikme: her aşamanın başında ve sonunda senkron:

```
    def bir(model, dt, a):
        sync(); t0 = time.perf_counter()
        x = torch.from_numpy(a).to(cihaz).permute(2, 0, 1)[None].to(dt) / 255
        sync(); t1 = time.perf_counter()
        o = model.ileri(x)
        sync(); t2 = time.perf_counter()
        r = model.sonisle(o)
        _ = [t.cpu() for t in r[0]]
        sync(); t3 = time.perf_counter()
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t3 - t0) * 1e3
```

DETR ailesi için üst-300 çıkarımı:

```
        lg = o.logits.float(); bx = o.pred_boxes.float()
        C = lg.shape[-1]
        s, idx = lg.sigmoid().flatten(1).topk(300, dim=1)
        q, c = idx // C, idx % C
        sonuc = []
        for j in range(lg.shape[0]):
            b = bx[j][q[j]]
            xy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], -1) * BOY
```

Klip düzeyinde bootstrap:

```
        cek = rng.choice(klipler, len(klipler), replace=True)
        yeni, eski = [], {}
        for r, c in enumerate(cek):
            for i in kare_klip[c]:
                nid = r * 100000 + i; yeni.append(nid); eski.setdefault(i, []).append(nid)
        g = {"images": [dict(gt_im[i], id=n) for i in eski for n in eski[i]], "categories": gt_val["categories"],
             "annotations": [dict(a, image_id=n, id=len(gt_val["annotations"]) + n * 10 + k) for i in eski for n in eski[i] for k, a in enumerate(gt_an.get(i, []))]}
        for ad in ADS:
            d = [dict(x, image_id=n) for x in dets[ad] if x["image_id"] in eski for n in eski[x["image_id"]]]
            bs_ap[ad].append(d14.pycoco(g, d).stats[0] * 100)
```

Çıktı (`asama-5/kod/cikti/0021_cikti.txt`, birebir). Bölüm 1: veri.

```

val2017 yerel alt küme 500 görüntü; >=2 kutulu ve >=1 'person dışı' sınıflı: aday sayısı kullanıldı 58
klip 58, kare 449 (klip başına <= 8); kutu 2136
bölme temiz (klip düzeyinde): eğitim 305 kare / 39 klip, doğrulama 144 kare / 18 klip; ortak klip 0
bölme sızıntılı (kare düzeyinde): eğitim 305 kare / 57 klip, doğrulama 144 kare / 56 klip; ortak klip 56
  sınıf person: 933 kutu
  sınıf bicycle: 232 kutu
  sınıf car: 591 kutu
  sınıf bus: 223 kutu
  sınıf truck: 157 kutu
en yakın eğitim karesine uzaklık (32x32 gri, 0..2): temiz bölme ortanca 0.998, sızıntılı bölme ortanca 0.329; en yakın eğitim karesi aynı klipten olan doğrulama oranı: temiz 0.00, sızıntılı 1.00
elle beklenti: bir doğrulama karesinin 7 kardeşinden hiçbiri eğitimde olmama olasılığı = (1 - 305/449)^7 = 0.00035
```

Eğitim süreleri ve son epoch kaybı (RT-DETR ve D-FINE kayıpları farklı kayıp terimlerinden oluşur; birbirleriyle kıyaslanmaz). YOLO26n'in süresi Ultralytics `results.csv`'den okunur:

```

eğitim süreleri (sn), son epoch eğitim kaybı:
  YOLO26n tohum 0: süre 135 sn, epoch 20, kutu kaybı 0.419
  YOLO26n tohum 1: süre 136 sn, epoch 20, kutu kaybı 0.421
  YOLO26n tohum 2: süre 136 sn, epoch 20, kutu kaybı 0.426
  RT-DETR-R18 tohum 0: süre 210 sn, kayıp ilk/son epoch 41.758 / 2.523
  RT-DETR-R18 tohum 1: süre 216 sn, kayıp ilk/son epoch 26.469 / 2.475
  RT-DETR-R18 tohum 2: süre 218 sn, kayıp ilk/son epoch 37.829 / 2.501
  D-FINE-nano tohum 0: süre 213 sn, kayıp ilk/son epoch 32.763 / 13.037
  D-FINE-nano tohum 1: süre 222 sn, kayıp ilk/son epoch 32.089 / 12.803
  D-FINE-nano tohum 2: süre 220 sn, kayıp ilk/son epoch 37.069 / 12.887
```

Bölüm 3: doğruluk (FP32 ve FP16), tohum ortalaması ± *s*, AP50, AP75, boyut dilimleri ve ölçüt çapraz kontrolü.

```

model | duyarlılık | AP ort ± std (tohum 0,1,2) | AP50 | AP75 | APs | APm | APl | tohum başına AP
YOLO26n | FP32 | 27.31 ± 1.66 | 40.34 ± 2.77 | 27.42 ± 1.53 | 19.40 | 29.27 | 29.80 | 27.93, 25.44, 28.58
YOLO26n | FP16 | 27.33 ± 1.63 | 40.34 ± 2.75 | 27.42 ± 1.50 | 19.29 | 29.37 | 29.83 | 27.99, 25.47, 28.53
RT-DETR-R18 | FP32 | 48.45 ± 3.92 | 69.43 ± 4.99 | 51.94 ± 3.70 | 6.34 | 42.06 | 55.63 | 45.68, 52.94, 46.74
RT-DETR-R18 | FP16 | 48.47 ± 3.88 | 69.39 ± 5.02 | 51.95 ± 3.67 | 6.29 | 42.12 | 55.63 | 45.66, 52.90, 46.86
D-FINE-nano | FP32 | 42.45 ± 2.36 | 63.87 ± 3.30 | 44.48 ± 3.20 | 4.89 | 30.85 | 51.06 | 45.18, 41.10, 41.08
D-FINE-nano | FP16 | 42.41 ± 2.47 | 63.82 ± 3.42 | 44.49 ± 3.32 | 4.80 | 30.53 | 51.20 | 45.26, 41.06, 40.90
FP16 - FP32 AP farkı (tohum ortalaması): YOLO26n +0.01; RT-DETR-R18 +0.02; D-FINE-nano -0.04
Çapraz kontrol: Ders 0014 coco_degerlendir ile pycocotools (tohum 0, FP32), 12 istatistiğin en büyük mutlak farkı
  YOLO26n: AP kendi 27.9255, pycocotools 27.9255; en büyük fark 0.00e+00
  RT-DETR-R18: AP kendi 45.6766, pycocotools 45.6766; en büyük fark 0.00e+00
  D-FINE-nano: AP kendi 45.1791, pycocotools 45.1791; en büyük fark 0.00e+00
```

Bölüm 4: klip düzeyinde bootstrap.

```

  YOLO26n: AP ortalaması 27.30, std 9.24, %95 aralık [12.17; 40.96]
  RT-DETR-R18: AP ortalaması 45.56, std 5.01, %95 aralık [35.88; 53.71]
  D-FINE-nano: AP ortalaması 45.25, std 6.44, %95 aralık [31.30; 54.24]
  fark D-FINE-nano - RT-DETR-R18: ortalama -0.31, %95 aralık [-10.68; +8.02], farkın pozitif olduğu örnekleme oranı 0.55
  fark YOLO26n - RT-DETR-R18: ortalama -18.26, %95 aralık [-35.11; -4.79], farkın pozitif olduğu örnekleme oranı 0.00
  fark YOLO26n - D-FINE-nano: ortalama -17.95, %95 aralık [-30.47; -7.54], farkın pozitif olduğu örnekleme oranı 0.00
```

Bölüm 5: hata dökümü.

```

model | TP | FP toplam (sınıf karışıklığı / konumlama / yinelenen / arka plan) | FN (küçük / orta / büyük) | duyarlılık | anma
YOLO26n | 229 | 62 (9 / 14 / 9 / 30) | 440 (19 / 254 / 167) | 0.787 | 0.342
RT-DETR-R18 | 491 | 313 (43 / 39 / 9 / 222) | 178 (14 / 107 / 57) | 0.611 | 0.734
D-FINE-nano | 527 | 491 (92 / 76 / 28 / 295) | 142 (9 / 104 / 29) | 0.518 | 0.788
GT kutu sayısı: küçük 19, orta 380, büyük 270
üç modelin de kaçırdığı kare sayısı (en az bir kaçan kutu): 69
```

Bölüm 6: gecikme (batch 1, 640, FP32 ve FP16; ön, ağ, son işleme ayrı).

```

GPU kullanımı (ölçüm öncesi, nvidia-smi): %47; 61 sn beklendi
varyant | ön ms | ağ ms | son ms | toplam ortanca | p90 | p99 | en küçük | FPS (1000/ortanca) | FPS (1000/en küçük)
YOLO26n (NMS'siz) | 0.44 | 15.24 | 1.05 | 16.74 | 25.75 | 33.45 | 8.10 | 59.7 | 123.5
YOLO26n + NMS (güven 0,001) | 0.42 | 14.63 | 2.21 | 17.74 | 26.30 | 38.97 | 8.35 | 56.4 | 119.8
YOLO26n + NMS (güven 0,25) | 0.41 | 15.26 | 1.52 | 17.46 | 24.95 | 31.76 | 8.38 | 57.3 | 119.4
RT-DETR-R18 | 0.43 | 17.99 | 1.58 | 20.32 | 29.17 | 38.38 | 11.10 | 49.2 | 90.1
D-FINE-nano | 0.44 | 29.12 | 1.34 | 31.17 | 45.80 | 55.63 | 15.79 | 32.1 | 63.3
YOLO26n (NMS'siz) FP16 | 0.39 | 19.28 | 1.02 | 20.96 | 31.78 | 40.47 | 10.39 | 47.7 | 96.2
YOLO26n + NMS (güven 0,001) FP16 | 0.39 | 19.80 | 2.19 | 22.38 | 33.08 | 42.77 | 10.71 | 44.7 | 93.3
YOLO26n + NMS (güven 0,25) FP16 | 0.39 | 19.71 | 1.42 | 22.08 | 31.84 | 41.09 | 9.78 | 45.3 | 102.2
RT-DETR-R18 FP16 | 0.40 | 19.74 | 1.40 | 21.51 | 32.55 | 40.72 | 12.57 | 46.5 | 79.6
D-FINE-nano FP16 | 0.40 | 29.06 | 1.23 | 30.88 | 45.38 | 57.28 | 16.15 | 32.4 | 61.9
YOLO26n'in son işleme süresi (ortanca ms): NMS'siz 1.05; NMS güven 0,001: 2.21; NMS güven 0,25: 1.52
YOLO26n bir-çok dalı + NMS (güven 0,001, IoU 0,7) AP (tohum 0): 28.87; NMS'siz uçtan uca yol: 27.93
```

Bellek:

```

model | duyarlılık | ağırlık MB | etkinleştirme tepe MB (torch.cuda.max_memory_allocated farkı) | parametre M
YOLO26n | FP32 | 9.7 | 47.6 | 2.54
YOLO26n | FP16 | 4.8 | 40.3 | 2.54
RT-DETR-R18 | FP32 | 76.6 | 97.5 | 20.08
RT-DETR-R18 | FP16 | 38.3 | 49.3 | 20.08
D-FINE-nano | FP32 | 14.2 | 51.8 | 3.72
D-FINE-nano | FP16 | 7.1 | 43.0 | 3.72
```

Bölüm 7: sızıntı deneyi.

```

sızıntılı bölme: eğitim 305, doğrulama 144 kare, AP 82.93, AP50 97.31
temiz bölme    : eğitim 305, doğrulama 144 kare, AP 27.93, AP50 41.64
şişme (sızıntılı - temiz): AP +55.01, AP50 +55.67  (tek tohum; doğrulama kümeleri farklı: tam eşdeğer karşılaştırma değil)
```

Bölüm 8: elle örneğin doğrulaması.

```

(a) kutu xyxy [88.889, 59.259, 311.111, 207.407], w 222.222, h 148.148, alan 32921.8; küçük<1024, orta<9216
(b) 305/449 = 0.6793; 1 - 305/449 = 0.3207; ln = -1.1372; x7 = -7.960; exp = 0.00035
(c) YOLO26n: AP 27.93, 25.44, 28.58; toplam 81.94; ortalama 27.3138; sapmalar 0.6117, -1.8770, 1.2653; kareler toplamı 5.4984; /(n-1) 2.7492; kök 1.6581
(c) RT-DETR-R18: AP 45.68, 52.94, 46.74; toplam 145.36; ortalama 48.4534; sapmalar -2.7768, 4.4889, -1.7121; kareler toplamı 30.7922; /(n-1) 15.3961; kök 3.9238
(c) D-FINE-nano: AP 45.18, 41.10, 41.08; toplam 127.35; ortalama 42.4512; sapmalar 2.7279, -1.3530, -1.3749; kareler toplamı 11.1626; /(n-1) 5.5813; kök 2.3625
(d) YOLO26n: TP+FN = 669; kesinlik 229/291 = 0.7869; anma 229/669 = 0.3423; F1 = 0.4771
(d) RT-DETR-R18: TP+FN = 669; kesinlik 491/804 = 0.6107; anma 491/669 = 0.7339; F1 = 0.6667
(d) D-FINE-nano: TP+FN = 669; kesinlik 527/1018 = 0.5177; anma 527/669 = 0.7877; F1 = 0.6248
(e) YOLO26n NMS'siz: 1000/16.74 = 59.74 FPS
(e) RT-DETR-R18: 1000/20.32 = 49.21 FPS
(e) D-FINE-nano: 1000/31.17 = 32.08 FPS
(g) YOLO26n: s 1.6581; s/kök3 0.9573; t(0,975; 2) 4.303; yarı genişlik 4.119; aralık [23.19; 31.43]
(g) RT-DETR-R18: s 3.9238; s/kök3 2.2654; t(0,975; 2) 4.303; yarı genişlik 9.747; aralık [38.71; 58.20]
(g) D-FINE-nano: s 2.3625; s/kök3 1.3640; t(0,975; 2) 4.303; yarı genişlik 5.869; aralık [36.58; 48.32]
(h) YOLO26n: kaçan oranı küçük 1.000, orta 0.668, büyük 0.619
(h) RT-DETR-R18: kaçan oranı küçük 0.737, orta 0.282, büyük 0.211
(h) D-FINE-nano: kaçan oranı küçük 0.474, orta 0.274, büyük 0.107
(f) son işleme: 2,21 - 1,05 = 1.16 ms; ağırlık FP32/FP16 RT-DETR-R18 = 2.00; parametre başına bayt = 4.00
```

Şekiller: `kod/cikti/0021_karsilastirma.png` (sızıntı histogramı, tohum çubukları, doğruluk-gecikme düzlemi), `0021_gecikme_dagilimi.png` (kutu grafiği), `0021_hata_ornekleri.png` (üç modelin en çok kaçırdığı kareler).

![Sızıntı histogramı, üç modelin tohum başına AP'si ve doğruluk-gecikme düzlemi](gorsel/k8-sek-03.png)

*Şekil 3. Sol: en yakın eğitim karesine uzaklık; kare düzeyinde bölmede (turuncu) yoğunluk 0,2-0,4 civarında, klip düzeyinde (mavi) 0,7'nin üstünde. Orta: tohum başına AP ve ±*s*. Sağ: ortanca gecikmeye karşı AP; YOLO26n varyantlarının etiketleri üst üste biner (aynı AP).*

![Beş varyantın uçtan uca gecikme dağılımı kutu grafiği](gorsel/k8-sek-04.png)

*Şekil 4. Uçtan uca gecikme dağılımı (FP32, batch 1, 300 tur). Kuyruk (p90, p99) ortancanın yaklaşık 1,5 ve 2 katıdır; paylaşımlı GPU çekişmesi kutuyu sağa uzatır.*

![Üç modelin en çok kaçırdığı üç karede gerçek ve tahmin kutuları](gorsel/k8-sek-05.png)

*Şekil 5. Üç modelin toplamda en çok kutu kaçırdığı üç kare (aynı kliptendir). Yeşil kesik çizgi: gerçek kutu; kırmızı: güven ≥ 0,3 tespit. Soldan sağa: YOLO26n, RT-DETR-R18, D-FINE-nano.*

![Uçtan uca gecikme aşamaları: ön işleme, ağ ve son işleme ortanca süreleri dört varyant için; D-FINE-nano ağı en uzun](gorsel/k8-sek-06.png)

*Şekil 6. Aşama ortancaları (FP32, batch 1; Bölüm 6 çıktısı). YOLO26n'in NMS'li yolunda ağ süresi aynıdır, son işleme 1,05 → 2,21 ms uzar. Uçtan uca ortanca, aşama ortancalarının toplamına yaklaşıktır, eşit değildir (ortanca doğrusal değildir).*

**Çıktının okunması.**

- **Veri ve sızıntı.** 58 aday klipten 57'si kare verdi (52 numaralı klipte hiçbir kare kutu taşımadı); 449 kare, 2136 kutu; temiz bölmede eğitim 305 kare / 39 klip, doğrulama 144 kare / 18 klip, ortak klip 0. Sızıntılı bölmede ortak klip 56: doğrulamadaki 56 klibin hepsi eğitimde de var. En yakın eğitim karesine uzaklığın ortancası temiz bölmede 0,998, sızıntılı bölmede 0,329. Elle beklenti (1 − 305/449)⁷ = 0,00035.
- **Sızıntı deneyi.** Aynı model, aynı eğitim boyu: sızıntılı bölmede AP 82,93, temiz bölmede 27,93; fark +55,0 AP (AP50 97,31 ve 41,64). Tek tohum ve iki bölmenin doğrulama kümeleri farklı; yine de büyüklük, sıralama kaygısını geçersiz kılar: kare düzeyinde bölünmüş bir AP bu projede genelleme değil yakın kopya tanımadır.
- **Doğruluk.** AP ortalaması ±*s*: YOLO26n 27,31 ± 1,66; RT-DETR-R18 48,45 ± 3,92; D-FINE-nano 42,45 ± 2,36 (3 tohum, FP32). AP50: 40,34, 69,43, 63,87. Tohum 0 tek başına RT-DETR-R18 45,68 ve D-FINE-nano 45,18: fark 0,50 (eşit görünür); üç tohumda ortalama fark 6,00 ama iki aralık çakışır.
- **Boyut dilimleri.** AP\_*M*: 29,27, 42,06, 30,85; AP\_*L*: 29,80, 55,63, 51,06. AP\_*S* (19,40, 6,34, 4,89) 19 gerçek kutuya dayanır: yorumlanmaz (Bölüm 3, adım 4).
- **FP16.** AP farkı +0,01, +0,02, −0,04: ölçüm gürültüsünün (±0,05) altında; yarım duyarlılık doğruluğu bozmadı. Ağırlık belleği tam yarıya iner (2,00). Gecikme ise *kazanç vermedi*: toplam ortanca YOLO26n 16,74 → 20,96, RT-DETR-R18 20,32 → 21,51, D-FINE-nano 31,17 → 30,88 ms. Batch 1'de küçük ağlar hesaplamadan çok çekirdek başlatma ve tür dönüşümüyle sınırlı olabilir; bu bir hipotezdir, bu derste ayrıca ölçülmedi. FP32 ve FP16 turları art arda koştuğu için GPU çekişmesinin değişmiş olması da bir açıklamadır.
- **Gecikme sırası.** Ortanca: YOLO26n NMS'siz 16,74 ms (59,7 FPS), RT-DETR-R18 20,32 (49,2), D-FINE-nano 31,17 (32,1). En küçük değerle sıra aynıdır: 8,10, 11,10, 15,79 ms. Mutlak sayılar tüm cihaz için güvenilir değildir: ölçüm öncesi GPU kullanımı %47, p99/ortanca ≈ 2 ve ortanca en küçüğün yaklaşık iki katı. Nano bir ağın 15 ms'lik ağ süresi, birleştirilmemiş (fuse edilmemiş) PyTorch çıkarımı ve paylaşımlı GPU'nun birleşik etkisidir; TensorRT ile hızlandırma Aşama 8, Ders 0019'dadır. Güvenilen şey sıralama ve aşama oranlarıdır.
- **NMS'siz mi, NMS'li mi (YOLO26n).** Aynı ağırlıkla: NMS'siz uç yolu AP 27,93, son işleme 1,05 ms; bire-çok dalı + NMS AP 28,87, son işleme 2,21 ms. NMS yolu +0,94 AP verir ama bu fark tohum *s* = 1,66 içindedir (tek tohum); son işleme farkı 1,16 ms.
- **Bellek.** Parametre: 2,54, 20,08, 3,72 milyon. Tepe etkinleştirme (FP32): 47,6, 97,5, 51,8 MB. FP16'da RT-DETR-R18 97,5 → 49,3 (yarı) ama YOLO26n 47,6 → 40,3 (yalnız %15): yarıya inmesi garanti değil (Bölüm 8, adım 2).
- **Hata dökümü.** 0,3 güven eşiğinde YOLO26n yüksek kesinlik, düşük anma (0,787 / 0,342); DETR'ler yüksek anma, düşük kesinlik (RT-DETR 0,611 / 0,734; D-FINE 0,518 / 0,788). Arka plan yanlış pozitifi baskındır: 30, 222, 295. Şekil 5'te motosiklet sürücüleri karesinde DETR'lerin motosikletlere `bicycle` demesi görülür; bu alt kümede motosiklet etiketi yoktur. Arka plan sayısının ne kadarının etiketsiz gerçek nesne olduğu bu derste *sayılmadı*; yalnız bu örnekte gözlendi.
- **Üç modelin ortak kaçırdığı kare.** 144 doğrulama karesinin 69'unda üç modelin üçü de en az bir kutuyu kaçırdı: ortak zorluk, ortak etiket sorunu ya da çok küçük/kesik nesne.

### Sık yapılan hatalar

**Hata 1: Videonun karelerini rastgele bölmek.** Belirti: doğrulama AP'si beklenmedik yüksek. Neden: komşu kareler neredeyse aynıdır; doğrulama karesinin en az bir kardeşi eğitimde bulunma olasılığı 0,99965. Kodda aynı model ve eğitim boyuyla kare düzeyinde bölmede AP 82,93, klip düzeyinde 27,93 (+55,0). Düzeltme: bölme birimi klip (kamera, sahne, video kimliği); bölmeden sonra ortak klip sayısını 0 olarak doğrula.

**Hata 2: Tek tohumla model sıralamak.** Belirti: "D-FINE, RT-DETR'e eşit" ya da "RT-DETR 6 AP önde" hükmü tohuma göre değişir. Neden: RT-DETR-R18'in tohum AP'leri 45,68, 52,94, 46,74 (*s* = 3,92); tek tohumla fark 0,50, üç tohumla ortalama fark 6,00. İki %95 aralığı ([38,71; 58,20] ve [36,58; 48,32]) çakışır; klip bootstrap farkı [−10,68; +8,02], sıfırı içerir. Düzeltme: *n*, *x̄*, *s* ve aralık yaz; çakışan aralıkla sıralama iddia etme, "ayırt edilemedi" yaz.

**Hata 3: Gecikmeyi senkronsuz ya da yalnız ağ için ölçmek.** Belirti: aşama toplamı uçtan uca süreden çok küçük; YOLO "ışık hızında". Neden: CUDA eşzamansızdır, süre sonraki senkron noktasında ödenir; NMS ve CPU'ya kopya ağın dışında kalırsa YOLO26n NMS'li yolunda 2,21 ms (ağın %15'i) görünmez. Ayrıca paylaşımlı GPU'da (%47 kullanım) ortanca en küçüğün yaklaşık iki katıdır. Düzeltme: aşama başına `torch.cuda.synchronize`, varyantları dönüşümlü ölç, ortanca ve p90/p99 yaz, ölçüm öncesi kullanımı yaz.

**Hata 4: "Aynı epoch" sözünü "aynı eğitim" saymak.** Belirti: bir model diğerinden 15-21 AP geride (YOLO26n 27,31 ve RT-DETR-R18 48,45). Neden: epoch aynı ama optimizasyon farklı: HF yolunda lr = 2×10⁻⁴, omurgada 10× küçük, norm kırpma; Ultralytics yolunda lr₀ = 10⁻³, kendi kayıp ve eğitim döngüsü; her ikisinde yalnız 780 adım ve 305 kare. Bu derste reçete ablasyonu yapılmadı; fark model mimarisine mi, reçeteye mi ait olduğu *ayrılamaz*. Düzeltme: her model için kendi reçetesini ayrı ayarla ya da sonucu "bu reçetede, bu bütçede" diye sınırla; makale tablolarıyla karıştırma.

**Hata 5: AP\_S'yi 19 kutudan yorumlamak.** Belirti: "YOLO26n küçük nesnede en iyi" (AP\_*S* 19,40 karşı 6,34 ve 4,89). Neden: doğrulama kümesinde yalnız 19 küçük kutu var; her kutu AP'yi büyük ölçüde oynatır. Kaçan oranı da küçüklerde 1,000, 0,737, 0,474 çıktı ama 19 kutuda yön tutarlı değil. Düzeltme: dilim başına en az yüzlerce örnek; yoksa dilimi raporlama.

**Hata 6: Etiketsiz sınıfları "yanlış pozitif" saymak.** Belirti: DETR'lerde arka plan yanlış pozitifi çok yüksek (222 ve 295). Neden: COCO ön eğitimli modeller 80 sınıfı bilir; bu alt kümede yalnız 5 sınıf etiketlidir. Şekil 5'te motosikletler `bicycle` diye tespit edilir ve etiket yoktur. Bu, kesinlikte yapay kayıp yaratabilir; ne kadarının bu yüzden olduğu bu derste ölçülmedi. Düzeltme: etiket kapsamını (hangi sınıflar etiketli) rapora yaz; şüpheli yanlış pozitifleri elle incele.

**Hata 7: Farklı kayıpların değerlerini karşılaştırmak.** Belirti: "RT-DETR kaybı 2,5, D-FINE 13,0: RT-DETR daha iyi öğrendi". Neden: iki modelin toplam kaybı farklı terimlerin toplamıdır (D-FINE ek dağılım terimleri taşır, Ders 0020); mutlak değerler karşılaştırılmaz. Düzeltme: doğrulama AP'sini kullan; kaybı yalnız aynı model içinde eğri olarak izle.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Aynı YOLO26n, aynı 305 eğitim karesi ve aynı epoch sayısıyla: kare düzeyinde bölmede doğrulama AP'si 82,93, klip düzeyinde 27,93. Hangi yorum doğrudur?

a) Kare düzeyinde bölme daha fazla çeşitli klip gösterir, bu yüzden daha iyi bir model verir

b) Fark yalnız doğrulama kümesinin farklı boyundan gelir; iki bölmede de 144 kare olduğu için fark gürültüdür

c) Kare düzeyinde bölmede doğrulama karelerinin kardeşleri eğitimdedir; AP genellemeyi değil yakın kopyayı tanımayı ölçer, gerçek kullanım (yeni video) klip düzeyidir

d) 82,93 bir `pycocotools` hatasıdır; Ders 0014 değerlendiricisi farklı sayı verirdi

**Soru 2.** Üç tohum, FP32: RT-DETR-R18 AP 45,68; 52,94; 46,74; D-FINE-nano 45,18; 41,10; 41,08. Tohum 0 farkı 0,50; üç tohum ortalama farkı 6,00; %95 *t* aralıkları [38,71; 58,20] ve [36,58; 48,32]. Doğru sonuç hangisidir?

a) "RT-DETR-R18 daha doğru" iddiası bu veriyle kanıtlanmadı: ortalama farkı 6,00 ama aralıklar çakışır; klip bootstrap fark aralığı da sıfırı içerir ([−10,68; +8,02]); daha çok tohum ve daha büyük doğrulama kümesi gerekir

b) RT-DETR-R18 kesin daha iyidir; ortalama farkı 6,00 tek başına yeterlidir

c) İki model eşittir, çünkü tohum 0'da fark yalnız 0,50

d) Tohum standart sapması 3,92 ve 2,36 olduğu için hiçbir şey söylenemez; AP ölçümü anlamsızdır

**Soru 3.** Gecikme ölçerken her aşamanın başında ve sonunda `torch.cuda.synchronize()` çağırmanın nedeni nedir?

a) Senkron GPU'yu hızlandırır, ölçümü daha kısa gösterir

b) Senkron yalnız FP16 için gereklidir; FP32'de çekirdekler zaten bitmiş olur

c) Senkron belleği boşaltır ve tepe belleği düşürür

d) CUDA çekirdekleri eşzamansızdır: `perf_counter` senkron olmadan yalnız kuyruğa atma süresini ölçer, iş sonraki senkron noktasında (ör. `.cpu()`) ödenir; böylece süre yanlış aşamaya yazılır ve ön, ağ, son işleme ayrımı anlamsızlaşır

**Soru 4.** Güven ≥ 0,3, IoU 0,5: RT-DETR-R18 TP 491, FP 313, FN 178; D-FINE-nano TP 527, FP 491, FN 142. Hangi ifade doğrudur?

a) D-FINE-nano her iki ölçüde de daha iyidir, çünkü TP sayısı daha büyüktür

b) D-FINE-nano bu eşikte daha çok kutu verir: anma 0,7877 ve 0,7339 ile yüksek, kesinlik 0,5177 ve 0,6107 ile düşük; *F*₁ 0,6248 ve 0,6667. Bu tek bir eşik noktasıdır; AP bütün eşikleri kapsar ve tohum 0'da 45,18 ve 45,68 yakındır

c) Kesinlik ve anma birbirinden bağımsız ölçülerdir; bu yüzden biri yükselirse diğeri de yükselir

d) RT-DETR-R18'in 178 kaçan kutusu AP'nin sıfır olduğunu gösterir

**Soru 5.** Aynı YOLO26n ağırlığıyla: NMS'siz uç yolu AP 27,93, son işleme 1,05 ms; bire-çok dalı + NMS AP 28,87, son işleme 2,21 ms. Tohum *s* = 1,66 (üç tohum). Doğru değerlendirme?

a) NMS yolu kesin daha doğrudur (+0,94 AP); NMS'siz yol bu yüzden terk edilmelidir

b) NMS'siz yol hem daha hızlıdır hem daha doğrudur; fark yoktur

c) 0,94 AP farkı tek tohumda ve tohum standart sapmasının (1,66) altındadır: doğruluk avantajı kanıtlanmadı; NMS'siz yol son işlemede 1,16 ms kazandırır ve bu kazanç ayrı senkronlu ölçümdendir, ağ süresindeki dalgalanmayla (14,63-15,26 ms) karıştırılmamalıdır

d) NMS yalnız FP16'da AP'yi değiştirir; FP32'de iki yol aynıdır

### Kendin yap

1. **Sızıntı olasılığı.** Her klipte 6 kare var, eğitim oranı *p* = 0,7. (a) Bir doğrulama karesinin hiçbir kardeşinin eğitimde olmama olasılığı? (b) En az bir kardeşinin eğitimde olma olasılığı? (c) Klip başına 8 kare ve *p* = 0,5 için (a)'yı tekrarla; hangi durumda sızıntı daha olası? **Cevap:**  (a) Kardeş sayısı 6 − 1 = 5; (1 − *p*)⁵ = 0,3⁵ = 0,00243. (b) 1 − 0,00243 = 0,99757. (c) Kardeş sayısı 7; 0,5⁷ = 1/128 = 0,0078; sızıntı olasılığı 0,9922. (a)'daki durum (0,9976) biraz daha sızıntılıdır. İkisi de ≈ 1: kare düzeyinde bölme, klip başına birkaç kare olduğunda sızıntıyı kaçınılmaz kılar.
2. **Tohum aralığı.** Üç tohumda AP 40,0; 44,0; 42,0. (a) *x̄*, *s*, SE. (b) `t_(0,975;2) = 4,303` ile %95 aralığı. (c) Başka bir modelin aralığı [38,0; 50,0] ise sıralama iddia edilebilir mi? **Cevap:**  (a) *x̄* = 126/3 = 42,0. Sapmalar −2, +2, 0; kareler toplamı 4 + 4 + 0 = 8; 8/2 = 4; *s* = 2,0. SE = 2/√3 = 1,1547. (b) Yarı genişlik 4,303·1,1547 = 4,969; aralık [37,03; 46,97]. (c) [37,03; 46,97] ile [38,0; 50,0] çakışır (38,0-46,97): sıralama iddia edilemez; daha fazla tohum gerekir. Üç tohumda *t* çarpanı 4,303 olduğu için aralık geniş kalır; *n* = 10 için çarpan `t_(0,975;9) = 2,262`.
3. **Gecikme bütçesi ve kuyruk.** Bir modelin uçtan uca ortancası 20 ms, p90 29 ms, p99 40 ms (batch 1). Hedef 30 FPS (kare bütçesi 1000/30 = 33,3 ms). (a) Ortanca FPS? (b) Karelerin kaçta kaçı bütçeyi aşar? (c) Aynı modelin NMS eki 1,16 ms ise yeni ortanca ve FPS? **Cevap:**  (a) 1000/20 = 50 FPS: ortancada hedefin üstünde. (b) 33,3 ms, p90 (29) ile p99 (40) arasındadır: karelerin %1'inden fazlası, %10'undan azı bütçeyi aşar. Ortanca FPS tek başına yetmez; kuyruk gerçek zamanlılığı belirler (Ders 0020, Hata 6). (c) Yaklaşık 20 + 1,16 = 21,16 ms (ortancalar toplanmaz; yaklaşık). FPS 1000/21,16 = 47,26. Not: dağılımın kaymasıyla p90 ve p99 de yaklaşık 1,16 ms artar; 33,3 ms'yi aşan pay biraz büyür.

**Medium yazısı fikri.** Başlık: "Üç tespitçiyi adil karşılaştırmak: sızıntı, tohum ve senkron." Üç şekil: (1) Şekil 1'deki iki bölme düzeni ve +55 AP şişmesi; (2) Şekil 2'deki tohum noktaları ve bootstrap aralıkları; (3) Şekil 6'daki aşama bazlı gecikme.

## Cevaplar

### Konu 1: Tespit değerlendirmesi: IoU, NMS, mAP

#### Önce hatırla

**Soru 1.** TP = 6. Duyarlılık TP/(TP + FN) = 6/10 = 0,6. "Pozitif" denen 8 örneğin 6'sı doğru: kesinlik TP/(TP + FP) = 6/8 = 0,75. Tespitte "örnek" bir tahmin edilen kutudur; "pozitif" bir gerçek nesnedir. Bu derste tek fark, TP ile FP'nin bir kutu eşleme kuralıyla belirlenmesidir (Bölüm 5).

**Soru 2.** Eşik düşünce yakalanan pozitif sayısı hiç azalmaz: duyarlılık azalmayan bir dizidir. Kesinlik hem artıp hem azalabilir: yeni bir TP kesinliği yukarı, yeni bir FP aşağı çeker. Bu yüzden eğri testere dişlidir. AP'yi hesaplamadan önce testere dişini "sağdan en büyük" zarfıyla düzleştiririz (Bölüm 6).

**Soru 3.** *F*₁ = 2*PR*/(*P* + *R*): kesinlik ile duyarlılığın harmonik ortalaması. Tek bir eşikteki tek bir noktadır. İki model aynı eşikte farklı işletim noktalarında olabilir; AP bütün eşikleri tek sayıda toplar. Video uygulamasında ise tam tersi gerekir: tek bir eşik seçilmelidir (Bölüm 11).

#### Kendini sına

**Soru 1: b)** Doğru: kesişim 5·5 = 25, birleşim 100 + 100 − 25 = 175, IoU = 0,1429. *C* = (0, 0, 15, 15), |*C*| = 225. GIoU = 0,1429 − (225 − 175)/225 = 0,1429 − 0,2222 = −0,0794 (kod bu sayıyı verir). Birinci seçenek yalnız IoU'dur; üçüncü seçenek cezanın kendisidir: (|*C*| − |*A* ∪ *B*|)/|*C*| = 0,2222. Kutular örtüştüğü hâlde GIoU negatif olabilir: ceza IoU'dan büyükse.

**Soru 2: c)** Doğru: *b*₁ seçilir; *b*₂ (0,6 > 0,5) silinir; *b*₃ (0,33 ≤ 0,5) kalır ve seçilir. *b*₃'ü silen *b*₂ idi, ama *b*₂ zaten silinmişti: silinmiş kutu kimseyi silemez. Bölüm 4'teki teorem: (a) tutulan çiftte IoU ≤ *ε* (0,33); (b) silinen *b*₂'nin IoU'su tutulan *b*₁ ile 0,6 > *ε* ve *b*₁'in skoru büyük. Zincirleme etki yoktur: silinmiş kutu başkasını silemez.

**Soru 3: a)** Doğru: *p* = (1; 0,5; 0,667; 0,5), *r* = (0,5; 0,5; 1; 1), zarf (1; 0,667; 0,667; 0,5). *r*ⱼ ≤ 0,5 olan 51 nokta 1; \(0{,}5

**Soru 4: d)** Doğru: Bölüm 8'in teoremi: sıranın *sonuna* tespit eklemek AP'yi düşürmez; tersi, sondan tespit çıkarmak AP'yi artırmaz. Ölçüm: 82212 tespit 2679'a inince mAP 0,4287 → 0,3712 ve AP\_50 0,5838 → 0,4873. Sondaki FP'lerin kalkması zarfı yükseltmez (zarf sağdan en büyüktür; sondaki FP'ler onu belirlemez). Kalkan düşük skorlu TP'ler ise duyarlılığın üst sınırını düşürür; ulaşılamayan duyarlılık bölgesinde *p̃* = 0 sayılır.

**Soru 5: c)** Doğru: crowd için IoU = |*d* ∩ *g*|/|*d*| = 1; crowd kutusu birden çok tespit alabilir ve eşleşen tespit yok sayılır. *G* yalnız `iscrowd=0` kutuları sayar (Bölüm 9, kural 1-3; elle örnek Adım 6: AP₅₀ 0,8317 → 0,8653). Crowd'u normal kutu sayınca mAP 0,4287'den 0,4259'a düşer.

### Konu 2: İki aşamalı tespit: Faster R-CNN

#### Önce hatırla

**Soru 1.** Kesişim: *x* yönünde max(20, 30) = 30'dan min(120, 150) = 120'ye, genişlik 90; *y* yönünde max(10, 5) = 10'dan min(60, 85) = 60'a, yükseklik 50. Kesişim alanı 90·50 = 4500. Alanlar 100·50 = 5000 ve 120·80 = 9600. Birleşim 5000 + 9600 − 4500 = 10100. IoU = 4500/10100 = 0,445545. Açgözlü NMS kutuları skora göre sıralar; en yüksek skorlu kutuyu tutar ve onunla IoU'su eşiği geçen bütün kutuları siler; kalanlarla tekrarlar. Bu derste IoU iki yerde daha kullanılır: çapa ile gerçek kutuyu eşlerken (Bölüm 6) ve öneriler arasındaki fazlalığı silerken (Bölüm 13).

**Soru 2.** Her adım-2 katmanı ızgarayı yarıya indirir; toplam adım çarpımdır. Hücre (*i*, *j*), görüntüde *s*×*s* boyutlu [*js*, (*j* + 1)*s*)×[*is*, (*i* + 1)*s*) bloğunu temsil eder; merkezi ((*j* + 0,5)*s*, (*i* + 0,5)*s*)'dir. Alıcı alan bu bloktan çok büyüktür: makaleye göre RPN'in 3×3 penceresi VGG-16'da 228 piksel görür (Faster R-CNN §3.1). Bu iki sayı ayrı şeylerdir: adım "çapalar ne sıklıkta dizilir" sorusunu, alıcı alan "bir hücre ne kadar bağlam görür" sorusunu cevaplar.

**Soru 3.** conv2\_x: 256 kanal, adım 4; conv3\_x: 512 kanal, adım 8; conv4\_x: 1024 kanal, adım 16; conv5\_x: 2048 kanal, adım 32. FPN makalesi bu çıkışlara *C*₂, *C*₃, *C*₄, *C*₅ der ve adımlarını {4, 8, 16, 32} diye yazar (FPN §3). Bu derste piramit bu dört haritadan kurulur (Bölüm 11).

#### Kendini sına

**Soru 1: c)** Doğru: *x* = *x*ₐ + *t*ₓ*w*ₐ = *x*ₐ + 0,5·64 = *x*ₐ + 32; `w = w_a e^(t_w) = 64·2 = 128`; `t_y = t_h = 0` olduğu için *y* ve *h* aynı (Bölüm 5, madde 3). Kayma çapa boyu cinsindendir; boyut oranın logaritmasıdır, toplamsal değildir.

**Soru 2: b)** Doğru: kural (i): bir gerçek kutuyla en yüksek IoU'ya sahip çapa, eşikten bağımsız pozitiftir; makale bu kuralı ikinci koşulun pozitif bulamadığı nadir durumlar için koyar (Faster R-CNN §3.1.2). 0,5 eşiği ikinci aşamanındır. Elle örnek Adım 3'te *a*₃ bu durumdadır.

**Soru 3: d)** Doğru: yuvarlama *X*/*s*'yi en çok yarım hücre kaydırır; *s*/2 = 8 piksel (Bölüm 9, madde 4; kodda −7,75 ile +8). RoIAlign *X*/*s*'yi olduğu gibi kullanır ve örnek noktalarını dört komşudan ara değerler (Mask R-CNN §3). Ortalama ya da en büyük seçimi hizalamayı değiştirmez; makale ikisinin de benzer çalıştığını yazar.

**Soru 4: a)** Doğru: *k* = ⌊4 + log₂(448/224)⌋ = ⌊4 + 1⌋ = 5 (FPN denklem (1)). Kenar 224'ün iki katı olduğu için bir seviye yukarı, adımı iki katı olan haritaya gider. *P*₆ yalnız RPN'in 512² çapaları içindir; ikinci aşama onu kullanmaz (FPN §4.1, dipnot 1).

**Soru 5: c)** Doğru: pozitif sayısı min(40, 512·0,25 = 128) = 40; kalan 512 − 40 = 472 yer negatifle doldurulur (torchvision `BalancedPositiveNegativeSampler`; makale RPN için aynı kuralı yazar: "128'den az pozitif varsa mini-batch negatifle doldurulur", Faster R-CNN §3.1.3). 0,25 bir üst sınırdır; oran zorla korunmaz.

### Konu 3: Tek aşamalı tespit ve YOLO ailesi

#### Önce hatırla

**Soru 1.** Skora göre sıralar; en yüksek skorlu kutuyu tutar, onunla IoU'su eşiği aşan kutuları siler. IoU 0,7 ise eşik 0,5'te kutu silinir, eşik 0,8'de kalır. Eşik 1,0 olursa hiçbir kutunun IoU'su 1,0'ı aşamaz: hiçbir kutu silinmez, NMS kapanmış olur. Bu derste bu ayarı "NMS yok" ölçümü olarak kullanırız (kodun 8. bölümü).

**Soru 2.** Ağırlıklar sıfıra yakın, girdi katkısı ihmal edilirse logit ≈ *b*. İstenen: *σ*(*b*) = *π*. Tersini al: *b* = ln(*π*/(1 − *π*)) = −ln((1 − *π*)/*π*). *π* = 0,01 için *b* = −ln 99 = −4,595120. Matematik Bölüm 6 aynı formülü tespit başlığına uygular.

**Soru 3.** RPN görüntü başına 256 çapa örnekler, en çok yarısı pozitif; kafa 512 RoI örnekler, %25 pozitif. Yani dengesizliği örnekleme ve ikinci aşama (öneri süzgeci) çözer. Tek aşamalı dedektör bütün çapalara (yaklaşık 100 bin) tek seferde sınıf verir; süzgeç yoktur, bu yüzden dengesizlik kayıp fonksiyonunda ya da etiket atamada çözülmelidir. Ders bu iki çözümün tarihini anlatır.

#### Kendini sına

**Soru 1: c)** Doğru: Kayıp oranı 1/(1 − *p*ₜ)² = 1/0,01 = 100. Türev ayrı bir fonksiyondur: CE |*y*(*p*ₜ − 1)| = 0,1; FL 0,01·|2·0,9 ln 0,9 + 0,9 − 1| = 0,01·0,28965 = 0,0029. Oran 0,1/0,0029 ≈ 34. Gradyan kayıp kadar küçülmez: *p*ₜ → 1 iken FL türevi `≈ (γ + 1)(1 − p_t)^(γ+1)`, CE türevi (1 − *p*ₜ); oran `(γ + 1)(1 − p_t)^γ = 3·0,01 = 0,03`, yani yaklaşık 33 kat; kesin hesap 34,5 kat (Matematik Bölüm 5, "Elle sınama").

**Soru 2: a)** Doğru: *σ*(*b*) = *π* ise *b* = ln(*π*/(1 − *π*)) = ln(0,001/0,999) = −ln 999 = −6,907. Pozitif işaret nesne olasılığını 0,999 yapardı (tam tersi). −4,595 *π* = 0,01 içindir (Matematik Bölüm 6).

**Soru 3: d)** Doğru: √(min(*l*, *r*)/max(*l*, *r*)·min(*t*, *b*)/max(*t*, *b*)) = √(8/42·20/30) = √(0,126984) = 0,356348. Kare kök olmadan çarpım 0,127'dir ve iki orandan biri tek başına 0,190 ya da 0,667'dir; formül iki yönün geometrik ortalamasıdır (Matematik Bölüm 7).

**Soru 4: b)** Doğru: `t_A = 0,9^(0,5)·0,5^6 = 0,9487·0,015625 = 0,01482`; `t_B = 0,4^(0,5)·0,6^6 = 0,6325·0,046656 = 0,02951`. *s* oranı 1,5; *u* oranı 1,2⁶ = 2,99. Büyük *β* konum doğruluğunu baskın yapar (Matematik Bölüm 8c).

**Soru 5: c)** Doğru: Yinelemenin sebebi bire-çok atamadır (TAL, *k* = 10). Bire-bir atamada nesneye tek konum pozitiftir; diğerleri negatif hedef alır, skor bastırılır. Kodda bire-bir başlıkta 0,268 yinelenen çift/görüntü, bire-çok NMS'siz 140,7. Skor eşiği (B şıkkı) yinelemeyi kaldırmaz (conf 0,25'te bile 140,7); √*w* YOLOv1 kaybıdır ve örtüşmeyi engellemez (Matematik Bölüm 11).

### Konu 4: Sınıf dengesizliği ve uzun kuyruklu veri

#### Önce hatırla

**Soru 1.** Ağırlıklı log-olabilirlik, pozitifleri *w*₁, negatifleri *w*₀ kez çoğaltılmış veri gibi davranır. Çoğaltılmış verinin önsel odds'u *w*₁/*w*₀ kat büyür. Bu yüzden kestirilen log-odds ln(*w*₁/*w*₀) kadar yukarı kayar; ağırlıklı modelin olasılıkları artık gerçek olasılık değildir. Aynı sınıflandırmayı ağırlıksız modelde eşiği 0,5'ten *w*₀/(*w*₀ + *w*₁)'e çekerek de alırsın. Bu dersin 7. bölümü aynı fikrin çok sınıflı hâlidir: sınıf önseli logite `ln π_y` olarak girer ve çıkarılabilir.

**Soru 2.** Mikro ortalama bütün örneklerin TP, FP, FN sayılarını toplar, sonra F1'i bir kez hesaplar; büyük sınıf sonucu belirler. Makro ortalama her sınıfın F1'ini ayrı hesaplar ve aritmetik ortalamasını alır; her sınıf eşit sayılır. Kuyruğun kötü başarısını makro ortalama görür. ROC eğrisi TPR ve FPR oranlarından kurulur; sınıf oranı değişince değişmez, dengesiz veride iyimser kalır. PR eğrisinin kesinliği (precision) negatif sayısına bağlıdır; dengesizliğe duyarlıdır. Bu ders sınıf başına AP'yi bu yüzden kullanır (Bölüm 10).

**Soru 3.** `FL(p_t) = −α_t (1 − p_t)^γ ln p_t` (odak kaybı makalesi, denklem (5)). Burada *p*ₜ, doğru sınıfın olasılığıdır: *y* = 1 ise *p*, değilse 1 − *p* (denklem (2)). Çarpan (1 − 0,9)² = 0,01: kayıp 100 kat küçülür. *p*ₜ ≈ 0,968'de 1000 kat küçülür (§3.2). RetinaNet *γ* = 2, *α* = 0,25 kullanır (§5.1). Bu ders odak kaybını "sınıf sıklığına göre" değil "örneğin zorluğuna göre" ağırlıklandıran yöntem olarak yerleştirir (Bölüm 6).

#### Kendini sına

**Soru 1: c)** Doğru: `r_c = N/(Cn_c) = 12 406/(10·50) = 24,81` (Bölüm 3, adım 4). 6,07 karekök örneklemenin (*q* = 0,5) tekrarıdır; 1 düz örneklemedir. Bu tekrar kuyrukta aşırı öğrenmenin nedenidir.

**Soru 2: a)** Doğru: *β* = 0'da *E*ₙ = 1, bütün ağırlıklar eşit. *β* → 1'de L'Hôpital ile *E*ₙ → *n*, ağırlık `∝ 1/n_c` (CB Çıkarım 1, denklem (5); CB §4). Arada *E*ₙ en çok *V* = 1/(1 − *β*)'ya ulaşır; çok örnekli sınıfların ağırlığı doyar.

**Soru 3: d)** Doğru: Önerme A: dengeli hatayı en küçükleyen kural `arg max_y p(x | y) = arg max_y[ln p(y | x) − ln π_y]`. Düz modelin logiti ln *p*(*y* | *x*)'i sabit kayma dışında kestirir. `+ln π_y` eğitimde kayba eklenen terimdir (Önerme B); çıkarımda eklenirse önsel iki kez sayılır. `−ln n_y^2` *τ* = 2'ye denk düşer (sabit fark dışında); aşırı düzeltir.

**Soru 4: b)** Doğru: `(1 − p_t)^γ` çarpanı örneğin zorluğuna bakar, sınıf sıklığına bakmaz (CB §2). Elle örnekte kolay negatiflerin kayıp payı %81,4'ten %0,054'e iner. Uzun kuyruklu CIFAR-10'da softmax ve odak kaybının hata oranları neredeyse aynıdır (CB Tablo 2); sınıf sıklığını ele almak için *α*ₜ'yi etkin sayıdan kurmak gerekir (CB denklem (13)).

**Soru 5: c)** Doğru: sınıf *c*'nin skoru `f_c (x) − τ ln π_c`, bütün örneklerde aynı sabit kadar kayar; sınıf *c* için örneklerin sıralaması aynı kalır, AP\_*c* değişmez. Argmax sınıflar arası karşılaştırmadır; doğruluk ve F1 değişir. Softmax olasılığıyla sıralarsan payda örneğe bağlı olduğu için sıra değişebilir; kodda softmax AP'si kamyonda 0,744'ten 0,799'a çıkar.

### Konu 5: Atama problemi ve Macar algoritması

#### Önce hatırla

**Soru 1.** Birincil uygun her *x̃* ve `λ \succeq 0` için Lagrange fonksiyonu `L(x̃, λ, ν) ≤ f_0(x̃)` (kısıt terimleri ≤ 0 ya da = 0). Dual fonksiyon `L`'nin *x* üzerindeki en küçüğüdür; bu yüzden *g*(*λ*, *ν*) ≤ *f*₀(*x̃*) ve `g ≤ p^(⋆)` olur (zayıf dualite, Boyd–Vandenberghe §5.1.3). Birincil ve dual en iyilerde dualite açığı sıfırsa her *i* için `λ_i^(⋆) f_i(x^(⋆)) = 0` olur: kısıt gevşekse (`f_i < 0`) çarpanı sıfırdır, çarpan pozitifse kısıt sıkıdır (BV (5.48), Ders 0009 Bölüm 12). Bu derste çarpanlar "indirgenmiş maliyet"tir ve sıkı kısıt, eşleşmiş çifttir.

**Soru 2.** Kesişim 1×1 = 1; birleşim 4 + 4 − 1 = 7; IoU = 1/7 = 0,1429. NMS kutuları skora göre sıralar, en yüksek skorluyu tutar, ona IoU eşiğinden fazla örtüşenleri siler ve tekrarlar. Her adımda yalnız o anki en iyiyi seçer; sonraki seçimleri geri almaz. Bu bir açgözlü kuraldır. Bu ders, aynı "bir nesne, bir kutu" kısıtını genel (toplam maliyeti en küçükleyen) biçimde çözer.

**Soru 3.** RPN, bir gerçek kutuyla en yüksek IoU'ya sahip çapayı ve bir gerçek kutuyla IoU'su eşikten (0,7) büyük her çapayı pozitif sayar (1506.01497 §3.1.2). Bir gerçek kutuya birçok çapa pozitif olabilir: atama çoktan bire (many-to-one). Çok sayıda yinelenen tahmin doğar ve NMS ile temizlenir. Bu derste atama bire bir (one-to-one) olur: her gerçek nesneye tam bir tahmin düşer, yinelenen tahmin kalmaz (Ders 0019'un temeli).

#### Kendini sına

**Soru 1: b)** Doğru: *u* = (3, 3, 1, 2), Σ *u* = 9; *v* = (3, 0, 0, 0), Σ *v* = 3; toplam 12. (*u*, *v*) dual uygun olduğundan her atama en az 12 öder (Bölüm 4, adım 4). En iyi 13'tür; fark 1, bir güncelleme turunda kapanır (*d*(*n* − |*K*|) = 1·(4 − 3)). 9 yalnız satır indirgemesinin alt sınırıdır; o da geçerli bir alt sınırdır ama sütun indirgemesi 3 ekler.

**Soru 2: d)** Doğru: artış *d* (*n* − |*K*|) = 2,5·(10 − 7) = 7,5 (Bölüm 6, adım 4): `n − |R_K|` satırın *u*'su *d* artar, `|C_K|` sütunun *v*'si *d* azalır; net `d(n − |R_K| − |C_K|)`. 17,5 *d*·|*K*|, 25 *d*·*n* olurdu; ikisi de yanlış. 2,5 yalnız bir potansiyelin değişimidir.

**Soru 3: c)** Doğru: yeterli koşul *M* > *n* *c*ₘₐₓ = 5·0,7 = 3,5, katı eşitsizlik. 3,6 sağlar; 3,5 sağlamaz (eşitlikte yasaklı bir çift uygun bir çiftle aynı maliyete gelebilir). 0,7 yasaklı çifti en pahalı uygun çiftle bir tutar. `np.inf` uygun tam atama yoksa scipy'de `ValueError` verir; kısmi eşlemede güvenli değildir.

**Soru 4: a)** Doğru: *O*(*n*³) en kötü durum sınırına göre (400/200)³ = 8. Kodda rastgele maliyette sütun taraması 366 467 → 2 245 600, 6,1 kat (eğim 2,51: `2^(2,51) = 5,7`); Yapılı *c*ᵢⱼ = *i*·*j* matrisinde 505 000 (*n* = 100) → 4 020 000 (*n* = 200): 7,96 kat, yani *n*³ sınırına yakın. 4 kat *O*(*n*²), 16 kat *O*(*n*⁴) (klasik, her turda baştan kuran sürüm) olurdu.

**Soru 5: c)** Doğru: Bölüm 3. Hall koşulu bir permütasyon matrisini destekte bulur; *ε* ile çıkarıp tümevarım yapmak her çift stokastik matrisi permütasyon matrislerinin konveks birleşimi yapar. Doğrusal amaç bu çokyüzlünün bir köşesinde en küçük değerini alır; köşe 0/1'dir. Yuvarlama gerekmez ve maliyetlerin tam sayı olması şart değildir (kod, gerçel maliyetlerde de 200/200 köşe çözümü bulur).

### Konu 6: DETR: küme tahmini ile tespit

#### Önce hatırla

**Soru 1.** *N* − *M* tane `\varnothing` sütunu eklenir. Bu sütunların maliyeti tahmine bağlı değildir; her sütunda aynı sabit `c_(\varnothing)` alınır. Her mükemmel eşlemede `\varnothing` sütunları tam *N* − *M* satırı alır ve toplama `(N − M) c_(\varnothing)` eklenir. Her atamaya aynı sabit eklendiğinden en iyi atama değişmez (Ders 0018, "satıra ya da sütuna sabit eklemek" kanıtı). Pratikte dolgu hiç kurulmaz: dikdörtgen matris doğrudan çözülür ve eşlenmeyen satırlar `\varnothing` olur.

**Soru 2.** Sorgular bir dizinden (burada: öğrenilen sorgu gömmeleri), anahtarlar ve değerler başka bir diziden (burada: kodlayıcı çıktısı) gelir: Attn(*Q*, *K*, *V*) = softmax(*QK*ᵀ/√(*d*ₖ)) *V*. Dikkat matrisi `N_q×N_k`; *QK*ᵀ `O(N_q N_k d)` işlemdir. Öz-dikkatte `N_q = N_k = n`, maliyet *O*(*n*²*d*) olur.

**Soru 3.** Çapalar gerçek kutuya çoktan bire atanır (IoU eşiği); birçok çapa pozitif olur ve her biri kutu üretir. NMS skora göre sıralar, en yüksek skorluyu tutar, ona IoU eşiğinden fazla örtüşenleri siler. Zayıflıklar: (1) eşik elle seçilir; kalabalık sahnede gerçek nesneyi siler, düşük eşikte çift kutu bırakır; (2) eğitim ve çıkarım uyumsuzdur: kayıp NMS'i görmez, NMS ayrı bir aşamadır ve türevlenemez.

#### Kendini sına

**Soru 1: c)** Doğru: pay 93*w*/(93*w* + 7). *w* = 1: 93/100 = 0,930. *w* = 0,1: 9,3/16,3 = 0,571. Kodun çıktısı da 93,0 ve 57,1'i verir. Ağırlık sorunu ortadan kaldırmaz; `\varnothing` terimi yine büyüktür. %9,3 ağırlığı payın kendisi sanmaktır (paydaya 7 nesneyi unutmak). Son seçenek yönü ters çevirir.

**Soru 2: a)** Doğru: 1 − GIoU, her girdiye aynı *λ*ᵢₒᵤ sabitini ekler. Her atama tam *M* girdi seçer; toplam *Mλ*ᵢₒᵤ artar, sıralama değişmez (Ders 0018). log monoton ama doğrusal değildir ve terimleri farklı ağırlıkla toplayan bir maliyette sıralamayı değiştirir. `λ_(ℓ_1)` göreli ağırlıktır; sınıf, ℓ₁ ve GIoU arasındaki dengeyi değiştirir. Tahmine bağlı `\varnothing` maliyeti sabit olmaktan çıkar ve eşlemeyi etkiler.

**Soru 3: d)** Doğru: makalenin gözlemiyle uyumlu: tek çözücü katmanı sorgular arası ilişkiyi kuramaz ve aynı nesne için birden çok tahmin üretir; sonraki katmanlarda öz-dikkat çift tahmini bastırır. Güvenli tahmin sayısı da katmanda 10,96'dan 9,01'e düşer, yani son katman nesneleri kaybetmez. İlk seçenek ölçümü yok sayar. Son katmanda bile NMS ara sıra siler (10 görüntü); makale bunu gerçek pozitifin kaybı sayar; bizim ölçümümüz silinen kutuları çift ve komşu nesne diye ayırmaz.

**Soru 4: b)** Doğru: öz-dikkat matrisi (4*HW*)² = 16 (*HW*)², deforme dikkat 4*HW*·*MK* = 4 (*HW*·*MK*). Makale DC5 için "16 kat" der; kodda adım 32'den 16'ya 902 500 → 14 440 000 (16,0 kat) ve 30 400 → 121 600 (4 kat). Deforme dikkat kodlayıcıda uzamsal boyutta doğrusaldır (*O*(*HWC*²)).

**Soru 5: c)** Doğru: GIoU = IoU − (|*C*| − |*A* ∪ *B*|)/|*C*|; ayrık kutularda IoU = 0 ve |*C*| uzaklıkla büyür, ceza terimi artar. Kod: merkez uzaklığı 0,5, 0,7, 1,0 için GIoU = −0,4286, −0,5556, −0,6667. Sınır −1'dir ama hiçbir sonlu uzaklıkta ulaşılmaz; sinyal uzaklıkla değişir. IoU kaybı ayrık kutularda sabit 1'dir ve gradyan vermez.

### Konu 7: Gerçek zamanlı DETR'ler: RT-DETR'den RF-DETR'e

#### Önce hatırla

**Soru 1.** Tam öz-dikkat her belirtecin tüm *HW* belirtece bakmasıdır: matris *HW*×*HW*, maliyet *O*((*HW*)²*d*). Deforme dikkat her sorgu için yalnız *K* nokta örnekler: *HW*·*MK*. Adım 32'den 16'ya *HW* 4 kat artar: tam dikkat 16 kat, deforme dikkat 4 kat artar (Ders 0019 kod çıktısı: 902 500 → 14 440 000 ve 30 400 → 121 600).

**Soru 2.** Yardımcı kayıp her katman çıktısını ayrı ayrı gerçek kümeye eşler; ara katman çıktıları da kullanılabilir tahmin olur. Ölçüm: ilk katmanda NMS görüntü başına 2,35 kutu siler, son katmanda 0,14. Yani ara katman çıktısı geçerli bir tespitçidir ama erken katmanda çift tahmin çoktur. Bu ders aynı yapıyı hız ayarı olarak kullanır: katman at, hız kazan.

**Soru 3.** YOLO ızgara başına bir ya da birkaç aday verir (640 girdide 8400 aday); birçok aday aynı nesneyi kapatır ve NMS bunları eler. NMS ağdan ayrı bir adımdır ve süresi aday sayısına (güven eşiğine) ve kutuların örtüşmesine bağlıdır; model gecikmesine eklenmezse karşılaştırma haksız olur. Düşük güven eşiğinde (AP ölçümü: 0,001) aday sayısı çok artar.

#### Kendini sına

**Soru 1: b)** Doğru: makale (§4.1) doğru tahminde küçük eğrilik (ince ayar), yanlış tahminde uçlarda büyük eğrilik ve keskin değişim (büyük düzeltme) ister. Merkezde türev 2*c* ln *r*/(*N* − 2) = 0,0183, *n* = *N* − 1'de 3 kat. Eşit aralıklı sınır (*c* → ∞) kutuyu temsil edebilir: makale bu durumda AP 53,0'a düştüğünü bildirir (en iyi 53,3). Uç adayların sıklığıyla ilgisi yoktur; softmax kararlılığı ağırlık işlevinden değil logit'lerden gelir.

**Soru 2: d)** Doğru: belirteç oranı her çözünürlükte 16: 4: 1, yani toplam/*n*₅ = 21 ve dikkat oranı 21² = 441 (960'ta 357 210 000/810 000). *S*₄ + *S*₅ birleştirilince belirteç 5*n*₅; matris 25 *n*₅², yani 25 kat. 21 yalnız belirteç oranıdır, dikkat matrisi karesidir. 441 çözünürlükle artmaz (*n*₅² ile oran sabit kalır; mutlak fark artar). Kodda tek bir kodlayıcı katmanının GPU süre oranı 29,4 çıktı (matris oranı 441 değil): küçük girdide çekirdek başlatma süreyi belirler; hesap yükü oranı yine 441'dir.

**Soru 3: a)** Doğru: katman 1'den 2'ye RT-DETR'de +2,74 AP, 2'den 3'e +1,01; D-FINE'da +1,82 ve +0,44. Azalan getiri makale Tablo 5'in örüntüsüyle aynıdır (R50, 6 katman: 1 → 2: +2,2, 5 → 6: +0,1). Bu 3 katmanlı küçük modelde ilk katmanın bedeli büyüktür (3,75 ve 2,26 AP); karar kuralı gecikme bütçesine en derin sığan katmandır. "Yarıya düşer" ve "aynı AP" ölçüme aykırıdır; RT-DETR'de katman atmak (Tablo 5) AP'yi sıfırlamaz.

**Soru 4: c)** Doğru: farklar 0,01 ve 0,06 AP; İki modelde fark ters yönlüdür (−0,01 ve +0,06); bu düzeydeki farklar 500 görüntüde gürültü sayılır. Sonuç Ders 0019'daki katman ölçümüyle uyumludur: son katmanda NMS'in sildiği kutu azdır. İlk iki seçenek tek bir ±0,06 farkı yöne çevirir; son seçenek ölçümü yok sayar.

**Soru 5: b)** Doğru: tanım ve algoritma Bölüm 8'de. Kodda 27 noktadan 6'sı cepheye girdi. Üçüncü seçenek yanlıştır: RT-DETR-R18'de çözünürlüğü 640'tan 384'e indirmek AP'yi 50,13'ten 39,93'e düşürdü (eğitimde bu düğme yok); RF-DETR düğmeleri eğitimde örnekleyerek bu çöküşü önler. Cephe nokta sayısı sabit değildir.

### Konu 8: Proje: YOLO26, RT-DETR ve D-FINE karşılaştırması

#### Önce hatırla

**Soru 1.** 10 IoU eşiği (0,50, 0,55, …, 0,95) ve 101 geri çağırma noktası (0, 0,01, …, 1). AP, eşik başına 101 noktalı ara değerli (interpolated) kesinliğin ortalaması; sonra eşikler üzerinden ortalama. Evet, aynı kurallarla yazılmış değerlendirici `pycocotools` ile birebir eşleşmelidir; bu derste fark 0 çıkar (Bölüm 3).

**Soru 2.** Bire-bir eşleme eğitimde çift kutuyu cezalandırır; son katmanda silinecek kutu azdır (RT-DETR-R18: NMS'siz 49,75, NMS ile 49,74). YOLO26n'in `end2end` başlığı da bire-bir eşlenen üst-300 çıktısını ağın içinde üretir; NMS yoluna (bir-çok dalı) bu derste ayrıca bakılır (Bölüm 6).

**Soru 3.** Aynı veri ve aynı kodla bile tohum başlangıcı, veri sırası ve çevirme kararları sonucu değiştirir. Doğru rapor: tohum sayısı *n*, ortalama ve örnek standart sapması *s* (*n* − 1 ile bölünerek). Fark *s*'e yakınsa model farkı değil gürültüdür.

#### Kendini sına

**Soru 1: c)** Doğru: Bölüm 1 ve 7'de ortak klip 56'ya karşı 0; en yakın eğitim karesine uzaklık ortancası 0,329 ve 0,998; aynı klipten en yakın komşu oranı 1,00 ve 0,00. İki doğrulama kümesi aynı boydadır (144) ve fark +55,0 AP: gürültü ölçeği (*s* ≈ 1,7) değil. İlk seçenek sızıntıyı çeşitlilik sanır. Son seçenek yanlıştır: değerlendirici iki durumda aynıdır ve Ders 0014 ile fark 0 ölçüldü.

**Soru 2: a)** Doğru: karar kuralı aralıkların ayrık olmasıdır (Bölüm 5, adım 5). Bu derste hem tohum hem doğrulama belirsizliği farkı kapsar. İkinci seçenek ortalamayı belirsizliksiz kullanır; üçüncüsü tek tohumu genelleştirir (tohum 1'de fark +11,84); sonuncusu aşırıdır: YOLO26n'in aralığı [23,19; 31,43] iki DETR'den ayrıktır, yani bazı sıralamalar yine de desteklenir (reçete uyarısıyla, Hata 4).

**Soru 3: d)** Doğru: Bölüm 7, adım 1. Senkron ölçümü yavaşlatır, hızlandırmaz; yalnız FP16'ya özgü değildir; belleğe etkisi yoktur. Kodda `sync()` her ölçüm noktasında; aşama ortancaları Şekil 6'dadır.

**Soru 4: b)** Doğru: Bölüm 9 ve Elle örnek D. TP + FN her iki modelde 669'dur; fark yanlış pozitiflerden (313 ve 491) gelir. Eşik değişirse nokta kayar. İlk seçenek kesinliği yok sayar; üçüncüsü yanlıştır (aynı skor eşiğinde çoğu zaman tersine hareket ederler); son seçenek anmanın 0,73 olduğunu görmezden gelir.

**Soru 5: c)** Doğru: Bölüm 6 çıktısı. İlk seçenek tek tohumu kanıt sayar; ikincisi doğruluk karşılaştırmasını ters okur (NMS'li yol +0,94); sonuncusu ölçümde yoktur (iki yol da FP32 ölçüldü). 1,16 ms, son işlemenin ayrı senkronlu ölçümünden gelir; ağ ortancaları (aynı ağırlık) 15,24, 14,63, 15,26 ms olduğu için toplam farkları tek başına yorumlanmaz.

## Ders özeti

- IoU kutu örtüşmesini ölçer; GIoU, DIoU ve CIoU kayıp olarak kullanılır. NMS gecikme ekler ve kalabalıkta yanlış bastırır. COCO mAP'i sınıf başına AP'nin IoU eşikleri üzerinden ortalamasıdır.
- Faster R-CNN çapa kutuları ve bölge öneri ağıyla aday üretir; RoIAlign nicemleme hatasını çift doğrusal ara değerlemeyle kaldırır; FPN çok ölçekli öznitelik verir.
- Odak kaybı kolay negatifleri bastırır; çapasız tespit kutuyu uzaklıkla tahmin eder. YOLOv10 ile sonraki sürümler NMS'siz çıkarım yapar; SAHI küçük nesneye gecikme bedeliyle yardım eder.
- Uzun kuyrukta son katman ağırlık normu sınıf sıklığıyla büyür. Etkin örnek sayısı *E**n* = (1−β*n*)/(1−β)'dir; logit ayarlama τ ln π*y* terimini ekler.
- Macar algoritması atama problemini *O*(*n*³) sürede çözer; kaba kuvvet *n*! maliyetlidir. König teoremi en az çizgi sayısını eşleme boyutuna bağlar.
- DETR tespiti küme tahmini sayar; Macar kaybıyla bire-bir eşler ve NMS gerektirmez. Yakınsama yavaştır (500 epoch); Deformable DETR ve gürültülü sorgularla hızlanır.
- RT-DETR melez kodlayıcı ve IoU farkında sorgu seçimi kullanır; D-FINE kenarı dağılımla iyileştirir; RF-DETR DINOv2 omurgayı mimari araması ile uyarlar.
- Karşılaştırmada aynı çözünürlük, epoch bütçesi ve artırma kullanılır; aynı videonun kareleri eğitim ve doğrulamaya bölünmez; FPS batch 1, ısınmalı ve NMS dahil ölçülür.

## Gezinme

- Önceki ders: Derin Öğrenme 5.4 — Öz-denetimli öğrenme (yakında)
- Sonraki ders: Derin Öğrenme 5.6 — Açık sözlüklü tanıma (yakında)
- Aşama dizini: [Derin Öğrenme 5 — Modern bilgisayarlı görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-5/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1:  — Konu 1: Ren, He, Girshick, Sun — [Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks](https://arxiv.org/abs/1506.01497) (arXiv 1506.01497v3). §3.1.3 öneri NMS'i: eşik 0,7, görüntü başına yaklaşık 2000 öneri, NMS'in son doğruluğa zarar vermediği.

Kaynak 2:  — Konu 1: Redmon, Divvala, Girshick, Farhadi — [You Only Look Once: Unified, Real-Time Object Detection](https://arxiv.org/abs/1506.02640) (arXiv 1506.02640). §2.3 çıkarım: çok hücreli çoklu tespit ve NMS'in mAP'ye %2-3 katkısı.

Kaynak 3:  — Konu 1: Carion ve ark. — [End-to-End Object Detection with Transformers (DETR)](https://arxiv.org/abs/2005.12872) (arXiv 2005.12872). §3.1 "Bounding box loss": ℓ1'in ölçeğe duyarlılığı, *L*ᵢₒᵤ ölçek değişmezliği, `L_box = λ_iou L_iou + λ_L1‖·‖_1`; ek, denklem (9)-(10): genelleştirilmiş IoU; `λ_L1 = 5`, *λ*ᵢₒᵤ = 2.

Kaynak 4:  — Konu 1: Zhao ve ark. — [DETRs Beat YOLOs on Real-time Object Detection (RT-DETR)](https://arxiv.org/abs/2304.08069) (arXiv 2304.08069). §1: NMS'in gecikme ve eşik kararsızlığı.

Kaynak 5:  — Konu 1: Zhang, Lipton, Li, Smola — [Dive into Deep Learning](https://d2l.ai) (çevrim içi PDF). §32.4.2 IoU; §32.4.4 NMS algoritması ve `nms` kodu.

Kaynak 6:  — Konu 1: COCO değerlendirme tanımları: `pycocotools` belgesi ve `cocoeval.py` (AP, AR, *τ* ∈ [0,5; 0,95], 101 nokta, alan aralıkları, `maxDets`, `iscrowd`).

Kaynak 7:  — Konu 2: Ren, He, Girshick, Sun — [Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks](https://arxiv.org/abs/1506.01497) (arXiv 1506.01497v3). §1 öneri darboğazı (s. 1); Şekil 1 çok ölçek şemaları (s. 2); §3 ve Şekil 2 birleşik ağ (s. 3); §3.1 RPN, *n* = 3 kayan pencere (s. 3); §3.1.1 çapalar, *k* = 9, öteleme değişmezliği, çıkış katmanı parametre sayısı, dipnot 4-5 (s. 3-4); §3.1.2 etiketleme kuralları, denklem (1) kayıp, denklem (2) kutu parametreleştirmesi, *k* regresör (s. 4-5); §3.1.3 256 çapa, 1:1 örnekleme (s. 5); §3.2 dört adımlı, yaklaşık ve tam ortak eğitim (s. 5-6); §3.3 *s* = 600, çapa boyutları, sınır aşan çapalar, NMS 0,7 (s. 6-7); Tablo 2 RPN ablasyonları (s. 7); Tablo 5 süre (s. 8); Tablo 9 *λ* (s. 9); Tablo 10 tek aşama ile iki aşama (s. 10); §4.2 COCO deneyleri, [0, 0,5) negatifleri, Tablo 11 (s. 10-11).

Kaynak 8:  — Konu 2: Lin, Dollár, Girshick, He, Hariharan, Belongie — [Feature Pyramid Networks for Object Detection](https://arxiv.org/abs/1612.03144) (arXiv 1612.03144). §3 aşağıdan yukarı yol, yukarıdan aşağı yol, yanal bağlantı, Şekil 3, *d* = 256 (s. 3-4); §4.1 FPN'li RPN, seviye başına çapa alanları, *P*₆, dipnot 1 (s. 4); §4.2 FPN'li Fast R-CNN, denklem (1) RoI seviyesi, *k*₀ = 4, 2 tam bağlı kafa (s. 4-5); §5.2 512 RoI, Tablo 3 ve 5, çalışma süresi (s. 6-7).

Kaynak 9:  — Konu 2: He, Gkioxari, Dollár, Girshick — [Mask R-CNN](https://arxiv.org/abs/1703.06870) (arXiv 1703.06870). §3 Faster R-CNN özeti, çok görevli kayıp, RoIPool'un nicemlemesi ve RoIAlign, Şekil 3 (s. 3-4); §4.2 Tablo 2c-d RoIAlign ablasyonu (s. 6).

Kaynak 10:  — Konu 2: Zhang, Lipton, Li, Smola — [Dive into Deep Learning](https://d2l.ai) (çevrim içi PDF). §32.4.1 çapa üretimi; §32.4.3.2 denklem (32.3) ofset standartlaştırması (*σ* = 0,1; 0,2); §32.8.1-32.8.4 R-CNN, Fast R-CNN ve RoI Pooling örneği, Faster R-CNN, Mask R-CNN.

Kaynak 11:  — Konu 3: Redmon, Divvala, Girshick, Farhadi — [You Only Look Once: Unified, Real-Time Object Detection](https://arxiv.org/abs/1506.02640) (arXiv 1506.02640v5). §2 birleşik tespit, *S*×*S*×(5*B* + *C*) tensörü, 7×7×30 (§2, §2.1); §2.2 eğitim ve toplam kareli hata kaybı, `λ_(coord) = 5`, `λ_(noobj) = 0,5`, √*w*, √*h*; §2.3 çıkarım (98 kutu); §2.4 kısıtlar.

Kaynak 12:  — Konu 3: Redmon, Farhadi — [YOLOv3: An Incremental Improvement](https://arxiv.org/abs/1804.02767) (arXiv 1804.02767). §2.1 kutu tahmini: *b*ₓ = *σ*(*t*ₓ) + *c*ₓ, `b_w = p_w e^(t_w)`; lojistik nesnellik; Şekil 2.

Kaynak 13:  — Konu 3: Lin, Goyal, Girshick, He, Dollár — [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002) (arXiv 1708.02002). §1 dengesizlik; §3 denklem (1)-(5) CE, *p*ₜ, *α*-dengeli CE, odak kaybı; §3.3 sınıf dengesizliği ve ilklendirme; §3.4 iki aşamalı karşılaştırma; §4 RetinaNet, çapalar ve atama kuralı (IoU ≥ 0,5 pozitif, [0; 0,4) arka plan); §4.1 kayıp normalizasyonu ve ilklendirme *b* = −log((1 − *π*)/*π*); §5.1 *γ*, *α* seçimi; Ek A denklem (6)-(8), Ek B türevler (9)-(11).

Kaynak 14:  — Konu 3: Wang, Bochkovskiy, Liao — [YOLOv7: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors](https://arxiv.org/abs/2207.02696) (arXiv 2207.02696). §3.1 E-ELAN; §4.2 yardımcı ve önder başlık için kaba-ince etiket atama.

Kaynak 15:  — Konu 3: Zhang, Lipton, Li, Smola — [Dive into Deep Learning](https://d2l.ai). Nesne tespiti bölümleri (çapa kutuları, çok ölçekli tespit, SSD).

Kaynak 16:  — Konu 4: Cui, Jia, Lin, Song, Belongie — [Class-Balanced Loss Based on Effective Number of Samples](https://arxiv.org/abs/1901.05555) (CB, arXiv 1901.05555). §1 uzun kuyruk ve Şekil 1 (s. 1); §2 yeniden örnekleme ve maliyete duyarlı öğrenme (s. 2); §3.1 rastgele örtme ve Tanım 1, Şekil 2 (s. 3); §3.2 Önerme 1, denklem (1)-(4) (s. 3); Çıkarım 1, denklem (5) (s. 4); §4 sınıf dengeli kayıp, denklem (6), Şekil 3 (s. 4); §4.1 softmax, denklem (7)-(8) (s. 4-5); §4.3 sınıf dengeli odak kaybı, denklem (12)-(13) (s. 5); §5.1 uzun kuyruklu CIFAR, Tablo 1 (s. 5-6); Tablo 2 (s. 6); §5.2 sigmoid kayıpta sapma ilklendirmesi (s. 6).

Kaynak 17:  — Konu 4: Lin, Goyal, Girshick, He, Dollár — [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002) (arXiv 1708.02002). §2 "Class Imbalance" (s. 3); §3 denklem (1)-(2) (s. 3); §3.1 dengeli çapraz entropi, denklem (3); §3.2 odak kaybı, denklem (4)-(5) (s. 3); §3.3 önsel ile sapma ilklendirmesi (s. 4); §3.4 iki aşamalı dedektörlerde dengesizlik (s. 4); §5.1 *γ* = 2, *α* = 0,25, Şekil 4 (s. 6-7).

Kaynak 18:  — Konu 4: Murphy — Probabilistic Machine Learning: An Introduction (MIT Press; çevrim içi sürüm). §10.3.8.2 "Class imbalance and the long tail": sapma ile önsel, logit ayarlama, denklem (10.97) örnekleme ailesi `p_c ∝ N_c^q`, denklem (10.98) en yakın sınıf ortalaması (s. 358-359). Aşama 1 kaynak metinlerinden.

Kaynak 19:  — Konu 4: Zhang, Lipton, Li, Smola — [Dive into Deep Learning](https://d2l.ai) (çevrim içi PDF). §3.4.1.1 sınıf dengesizliği ve doğruluğun sınırı; §3.6.3 etiket kayması düzeltmesi, denklem (3.34) ve Bayes logit ayarlaması.

Kaynak 20: [Prince — Understanding Deep Learning](https://udlbook.github.io/udlbook/) — Konu 4: (MIT Press 2023; PDF sürümü 2026-09-02). Böl. 5 notları, "Class imbalance and focal loss".

Kaynak 21:  — Konu 5: Carion, Massa, Synnaeve, Usunier, Kirillov, Zagoruyko — [End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872) (DETR, arXiv 2005.12872). §3.1 "Object detection set prediction loss": bire bir eşleme, denklem (1); eşleme maliyeti `L_(match)`; `\varnothing` maliyetinin sabit olması; Macar kaybı, denklem (2); `\varnothing` için log-olasılık ağırlığı 0,1 (s. 5-6).

Kaynak 22:  — Konu 5: Bewley, Ge, Ott, Ramos, Upcroft — [Simple Online and Realtime Tracking](https://arxiv.org/abs/1602.00763) (SORT, arXiv 1602.00763). §3.3 "Data Association": IoU uzaklığı maliyeti, Macar algoritması, IOUₘᵢₙ ile reddetme (Modül 8'in kaynağı).

Kaynak 23:  — Konu 5: Boyd, Vandenberghe — [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/) (2004). §5.1 Lagrange dual fonksiyonu, §5.1.3 zayıf dualite, §5.5 optimallik koşulları, §5.5.2 tümleyen gevşeklik (5.48). Aşama 1, Ders 0009'un kaynağı.

Kaynak 24:  — Konu 5: Faster R-CNN (arXiv 1506.01497) §3.1.2: çapa ataması (hatırlatma sorusu 3).

Kaynak 25:  — Konu 6: Carion, Massa, Synnaeve, Usunier, Kirillov, Zagoruyko — [End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872) (DETR, arXiv 2005.12872). §3.1 "Object detection set prediction loss": eşleme denklem (1), eşleme maliyeti, Macar kaybı denklem (2), `\varnothing` log-olasılık ağırlığı 0,1, kutu kaybı ℓ₁ ve GIoU; §3.2 mimari (omurga, kodlayıcı, çözücü, nesne sorguları, FFN, yardımcı kayıplar); §4 deneyler (500 epoch; Tablo 1; çözücü katman sayısı ve NMS); Ek A.2 kayıplar (`λ_(ℓ_1) = 5`, *λ*ᵢₒᵤ = 2), A.4 2B konum kodlaması.

Kaynak 26:  — Konu 6: Zhu, Su, Lu, Li, Wang, Dai — [Deformable DETR](https://arxiv.org/abs/2010.04159) (arXiv 2010.04159). §3 (yavaş yakınsama, dikkat ağırlığı ≈ 1/*N*ₖ, karmaşıklık), §4.1 deforme dikkat modülü, denklem (2) ve (3), *M* = 8, *K* = 4, Tablo 1 (50 epoch, 43,8 AP).

Kaynak 27:  — Konu 6: RT-DETR (arXiv 2304.08069) §2: DN-DETR'in gürültü giderme eğitimi, Group-DETR'in grup bazında bire-çok ataması ve DINO'nun karışık sorgu seçimi için ilgili çalışmalar paragrafı; D-FINE (arXiv 2410.13842) §3: sınıflandırmanın bire bir eşlemede kalması.

Kaynak 28:  — Konu 6: Ders 0018 (Macar algoritması) ve Ders 0008 (çapraz dikkat) bu dersin ön koşuludur.

Kaynak 29:  — Konu 7: Zhao, Lv, Xu, Wei, Wang, Dang, Liu, Chen — [DETRs Beat YOLOs on Real-time Object Detection](https://arxiv.org/abs/2304.08069) (RT-DETR, arXiv 2304.08069). §4.1 genel bakış, §4.2 verimli melez kodlayıcı (AIFI, CCFF, denklem (1), Şekil 3, 5, Tablo 3), §4.3 belirsizliği en aza indiren sorgu seçimi (denklem (2), (3), Şekil 6, Tablo 4), §4.4 ölçeklenmiş RT-DETR, §5.4 çözücü ablasyonu (Tablo 5), §6 sınırlama, Ek (hiperparametreler, Tablo A).

Kaynak 30:  — Konu 7: Peng, Li, Wu, Zhang, Sun, Wu — [D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement](https://arxiv.org/abs/2410.13842) (arXiv 2410.13842). §4.1 FDR (denklem (2), (3), (4), (5), Şekil 2), §4.2 GO-LSD (denklem (6), Şekil 3), §5.4.2 hiperparametre duyarlılığı (*a*, *c*, *N*, *T*), §5.4.3 damıtma karşılaştırması.

Kaynak 31:  — Konu 7: Robinson, Robicheaux, Popov, Ramanan, Peri — [RF-DETR: Neural Architecture Search for Real-Time Detection Transformers](https://arxiv.org/abs/2511.09554) (arXiv 2511.09554, ICLR 2026). §3 (DINOv2 omurga, uçtan uca ağırlık paylaşımlı arama, Şekil 3 düğmeleri, zamanlayıcı ve artırma yanlılığı), §4 (gecikmenin standartlaştırılması, Tablo 1, COCO sonuçları, Tablo 2), Ek A (eğitim ve çıkarım yapılandırmaları, 6468 yapılandırma), Ek B (sorgu ve çözücü katmanı atma).

Kaynak 32:  — Konu 7: Carion ve ark. (DETR, arXiv 2005.12872) ve Zhu ve ark. (Deformable DETR, arXiv 2010.04159): Ders 0019'daki çerçeve; DINOv3 (Siméoni ve ark., arXiv 2508.10104).

Kaynak 33:  — Konu 8: Zhao ve ark. — [DETRs Beat YOLOs on Real-time Object Detection](https://arxiv.org/abs/2304.08069) (RT-DETR, arXiv 2304.08069). §4 (verimli melez kodlayıcı, belirsizliği en aza indiren sorgu seçimi); bu derste RT-DETR-R18 (`PekingU/rtdetr_r18vd`).

Kaynak 34:  — Konu 8: Peng ve ark. — [D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement](https://arxiv.org/abs/2410.13842) (arXiv 2410.13842). §4.1 FDR ve §4.2 GO-LSD (Ders 0020 numaralandırması); bu derste D-FINE-nano (`ustc-community/dfine-nano-coco`).

Kaynak 35:  — Konu 8: Robinson ve ark. — [RF-DETR](https://arxiv.org/abs/2511.09554) (arXiv 2511.09554): gecikmenin standartlaştırılması ve Tablo 1 (FP16 ve ölçüm düzeni uyarısı; Ders 0020, Hata 2).

Kaynak 36:  — Konu 8: Carion ve ark. (DETR, arXiv 2005.12872): küme tahmini, Macar eşleme, NMS'siz tasarımın temeli (Ders 0019).

Kaynak 37:  — Konu 8: COCO değerlendirme tanımları: `pycocotools` belgesi (10 IoU eşiği, 101 geri çağırma noktası, alan dilimleri); Ders 0014 ve bu dersteki çapraz kontrol.

Kaynak 38:  — Konu 8: YOLO26: Ultralytics belgeleri (docs.ultralytics.com). Bu derste kurulu `ultralytics` 8.4.223 ve `yolo26n.pt` kullanıldı; NMS'siz uç başlık davranışı kodda `end2end` bayrağıyla gözlendi; belge sayfası bu derste yeniden okunmadı.

Kaynak 39:  — Konu 8: Tohum raporlama ve deney tekrarı için Aşama 3, [Ders 0030](../../asama-3/lessons/0030-deney-takibi-yeniden-uretilebilirlik.html) (tohum, ortalama ve standart sapma); UDL ve D2L nesne tespiti bölümleri.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
