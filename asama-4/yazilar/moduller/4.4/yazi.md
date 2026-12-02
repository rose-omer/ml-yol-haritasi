# Derin Öğrenme 4.4 — İki görüntü geometrisi ve stereo: epipolar geometri, göreli poz, üçgenleme ve stereo derinlik

Derin Öğrenme Türkçe · Aşama 4 · Ders 4.4 · Okuma süresi: yaklaşık 442 dk

**Bu dersin sonunda:**

- Epipolar düzlemi, epipolleri ve epipolar doğruları tanımlar, eş düzlemlilikten *x̂*′ᵀ[*t*]×*R* *x̂* = 0 kısıtını ve temel matrisi *F* = *K*′⁻ᵀ[*t*]×*R* *K*⁻¹ türetirsin; *F*'nin rütbesinin 2, serbestliğinin 7 olduğunu ispatlar, epipolar doğruya uzaklıkla Sampson uzaklığını ayırırsın.
- Sekiz nokta algoritmasını SVD ile kurar, rütbe 2 zorlamasını ve Hartley normalleştirmesini yazar, koşul sayısını ve hatayı ölçersin; yedi nokta algoritmasının kübik denklemini çözer, Sampson uzaklığıyla RANSAC eşiğini seçer, düzlem sahnenin dejenere olduğunu ispatlarsın.
- Esas matrisi *E* = [*t*]×*R* olarak türetir, dört (*R*, *t*) çözümünü ve kiralite denetimini NumPy ile yazar, `findEssentialMat` ile `recoverPose` hattını doğru eşik biriminde kurar, tek kameralı videoda göreli poz zinciri çıkarırsın.
- Üçgenlemeyi orta nokta ve DLT yöntemiyle çözer, Hartley-Sturm optimal üçgenlemesinin altıncı derece polinomunu çıkarır, derinlik belirsizliğini üçgenleme açısından türetir; iki IP kameradan bir kişinin başının 3B konumunu hesaplarsın.
- Bouguet düzeltme dönmelerini sıfırdan türetir, *Z* = *fB*/*d* ve Δ*Z* ≈ *Z*²Δ*d*/(*fB*) formüllerinden taban çizgisini ve arama aralığını seçer, iki kamera arasındaki zaman farkının derinliği nasıl bozduğunu hesaplarsın.
- SAD, SSD, NCC ve census maliyetlerini, blok eşlemeyi ve SGM yol yinelemesini yazar, sol-sağ denetim, benzersizlik oranı ve WLS filtresini uygular, `StereoBM` ile `StereoSGBM` parametrelerini ayarlarsın.
- Kendi kamera çiftinde kalibrasyonu, düzeltmeyi ve SGBM derinliğini kurar; RMS yeniden projeksiyon hatasını, bilinen uzaklıktaki yüzde derinlik hatasını ve FPS'i ölçüp raporlarsın.

## Bu derste

- Konu 1: Epipolar geometri ve temel matris
- Konu 2: Sekiz nokta algoritması
- Konu 3: Esas matris ve göreli poz
- Konu 4: Üçgenleme ile 3B nokta kestirimi
- Konu 5: Stereo düzeltme ve disparite
- Konu 6: Stereo eşleme: blok eşleme ve SGM
- Konu 7: Proje: kendi kamera çiftinde stereo derinlik

## Konu 1: Epipolar geometri ve temel matris

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 4.1, Konu 1](0001-delikli-kamera-ic-ve-dis-parametreler.html)): Dünya noktası kamera koordinatına `X_c = RX_w + t` ile geçiyor. Kameranın dünyadaki merkezi nedir? İzdüşüm matrisi nasıl yazılır?

**Soru 2.** Soru 2 ([Ders 4.3](0012-homografi-dlt-ve-duzlem-esleme.html)): Homografi hangi iki durumda iki görüntüyü tam olarak birbirine bağlar? Saf dönmede homografi nedir?

**Soru 3.** Soru 3 ([Aşama 1, Ders 0002](../../asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html)): 3×3 bir *A* matrisinin rütbesi 2 ise *Av* = 0 çözümü nasıl bulunur? *A*ᵀ*w* = 0 çözümü nasıl bulunur?

### Neden gerekli

Bir otoparkı iki IP kamera görüyor. Birinci kamerada bir plakanın köşesine tıklıyorsun. İkinci kamerada aynı köşe nerededir? Derinliği bilmiyorsun; bu yüzden tek bir piksel söylenemez. Ama aday bölge bütün görüntü de değildir. Aday bölge ikinci görüntüde tek bir doğrudur. Bu doğrunun adı epipolar doğrudur (epipolar line).

- **Eşleştirme hızlanır.** 1920×1080 görüntüde 2 milyondan çok aday piksel vardır. Epipolar doğru boyunca en çok 2203 aday vardır. Arama 2B'den 1B'ye iner.
- **Yanlış eşleşme ayıklanır.** SIFT ya da ORB eşleşmesi (Ders 4.3, Konu 1, Ders 4.3) doğrudan uzaksa yanlıştır. RANSAC (Ders 4.3) bu uzaklığı eşikle karşılaştırır.
- **Hareket ve derinlik çıkar.** Temel matristen göreli poz (Konu 3), üçgenleme (Konu 4) ve stereo düzeltme (Konu 5) gelir.

Bütün bu işlerin ortak aracı tek bir 3×3 matristir: temel matris (fundamental matrix) *F*. Bu ders *F*'yi kamera parametrelerinden türetir. *F*'yi eşleşmelerden kestirmek Konu 2'nin konusudur.

### Sezgi

İki kamera merkezi *C* ve *C*′ ile bir 3B nokta *X* üç nokta oluşturur. Üç nokta bir düzlem belirler. Bu düzlemin adı epipolar düzlemdir (epipolar plane). *X*'in iki görüntüsü *x* ve *x*′ de bu düzlemdedir, çünkü *x*, *C* ile *X* arasındaki ışının üstündedir; *x*′ de *C*′ ile *X* arasındaki ışının üstündedir.

Epipolar düzlem her görüntü düzlemini bir doğru boyunca keser. Bu doğrular epipolar doğrulardır. İki merkezi birleştiren doğru taban çizgisidir (baseline). Taban çizgisi bütün epipolar düzlemlerde vardır. Bu yüzden bütün epipolar doğrular tek bir noktadan geçer: taban çizgisinin görüntü düzlemini kestiği nokta. Bu noktanın adı epipoldür (epipole). Epipol, öteki kameranın merkezinin görüntüsüdür.

![Epipolar geometri: iki kamera merkezi, 3B nokta, epipolar düzlem, epipoller ve epipolar doğrular](gorsel/k1-sek-01.png)

*Şekil 1. Epipolar geometri (SZ Şekil 7.3 ve 11.3 düzeninde). C, C' ve X epipolar düzlemi (mavi zemin) belirler. Işınlar (mavi) görüntü düzlemlerini x ve x' noktalarında keser. Taban çizgisi görüntü düzlemlerini epipollerde (e, e') keser. Epipolar düzlemin görüntü düzlemleriyle kesişimi epipolar doğrulardır (yeşil): l, x ile e'den; l', x' ile e''den geçer.*

Şimdi derinliği bilmediğini düşün. *x* yalnız bir ışın verir: *C*'den çıkan ve *x*'ten geçen ışın. *X* bu ışının herhangi bir yerinde olabilir. Işının her noktası ikinci görüntüde bir noktaya düşer. Bu noktaların hepsi aynı epipolar düzlemdedir; bu yüzden hepsi *l*′ doğrusunun üstündedir. Işının *C*'ye yakın ucu *e*′'ye, sonsuzdaki ucu ise `x′_(∞)` noktasına düşer (SZ §11.1, Şekil 11.3a). Derinlik aralığı biliniyorsa arama bu doğrunun bir parçasına iner.

![Işın üstündeki farklı derinliklerin ikinci görüntüde epipolar doğru üstüne düşmesi](gorsel/k1-sek-02.png)

*Şekil 2. Elle örnekteki x = (70; 70) pikselinin ışını, ikinci görüntüde l' doğrusuna düşer. Z küçüldükçe görüntü e''ye, Z büyüdükçe x'∞ = H∞x noktasına yaklaşır. Derinlik 4 ile 6 arasındaysa aday bölge 29,7 piksellik bir parçadır (kalın mavi). Ölçek iki eksende aynıdır.*

### Matematik: adım adım

Gösterim. Bu derste *x* = (*x*, *y*, 1)ᵀ ve *x*′ = (*x*′, *y*′, 1)ᵀ homojen piksel vektörleridir (Ders 4.1, Konu 1'deki *ũ*). Birinci kamera dünya koordinatını tanımlar: *P* = *K*[*I*| 0]. İkinci kamera: *X*′ = *RX* + *t*, *P*′ = *K*′[*R*| *t*]. Normalleştirilmiş ışın yönü *x̂* = *K*⁻¹*x*, *x̂*′ = *K*′⁻¹*x*′. "∼" ölçeğe kadar eşitliktir. Kaynak: Szeliski (SZ) 2010 taslağı; SZ'de birinci kamera 0, ikinci kamera 1 indisi taşır: *x̂*₀ = *x̂*, *x̂*₁ = *x̂*′. Sayfa numaraları kitabın sayfasıdır.

#### 1. İki kamera düzeneği ve varsayımlar

![Türetme kartı: 1. İki kamera düzeneği ve varsayımlar](gorsel/k1-tur-01.png)

*Türetme kartı: İki kamera düzeneği ve varsayımlar (adımlar numaralı).*

#### 2. Tanımlar

- **Taban çizgisi** (baseline): *C* ile *C*′'yi birleştiren doğru.
- **Epipolar düzlem** (epipolar plane): taban çizgisini içeren her düzlem. Bir *X* noktası (taban çizgisinde değilse) tek bir epipolar düzlem seçer: *C*, *C*′, *X*'ten geçen düzlem.
- **Epipol** (epipole): taban çizgisinin görüntü düzlemini kestiği nokta. Eşdeğer tanım: öteki kamera merkezinin görüntüsü. *e* = *P* (*C*′, 1)ᵀ = *KC*′ = −*KR*ᵀ*t*. *e*′ = *P*′(0, 0, 0, 1)ᵀ = *K*′*t*.
- **Epipolar doğru** (epipolar line): epipolar düzlemin görüntü düzlemiyle kesişimi. Bir görüntüdeki her epipolar doğru o görüntünün epipolünden geçer.

Epipol görüntünün içinde olmak zorunda değildir. Kameralar yan yana ve aynı yöne bakıyorsa taban çizgisi görüntü düzlemine neredeyse paraleldir. Bu durumda epipol çok uzaktadır ve epipolar doğrular neredeyse paraleldir (kodun 7. bölümü: epipol *x* ≈ −43 235).

#### 3. Homojen doğru: kısa tekrar

![Türetme kartı: 3. Homojen doğru: kısa tekrar](gorsel/k1-tur-02.png)

*Türetme kartı: Homojen doğru: kısa tekrar (adımlar numaralı).*

#### 4. Çapraz çarpım matrisi `[t]_(×)`

Tanım (SZ (2.32), s. 42): *t* = (*t*₁, *t*₂, *t*₃)ᵀ için

![Formül: [t]_\times = \begin{pmatrix} 0 & -t_3 & t_2 \\ t_3 & 0 & -t_1 \\ -t_2 & t_1 & 0 \end{pmatrix}.](gorsel/k1-form-01.png)

Beş özellik. Her biri sonraki bölümlerde kullanılır.

![Türetme kartı: 4. Çapraz çarpım matrisi [t]_(×)](gorsel/k1-tur-03.png)

*Türetme kartı: Çapraz çarpım matrisi [t]\_(×) (adımlar numaralı, sonuç kutusu en altta).*

#### 5. Kalibre durum: `x̂′^T[t]_(×) R x̂ = 0`

*K* ve *K*′ biliniyor. Bu yüzden her pikselden ışın yönü hesaplanır: *x̂* = *K*⁻¹*x*. Türetme SZ §7.2'yi (7.7)-(7.11) izler (s. 347-348).

![Türetme kartı: 5. Kalibre durum: x̂′^T[t]_(×) R x̂ = 0](gorsel/k1-tur-04.png)

*Türetme kartı: Kalibre durum: x̂′^T[t]\_(×) R x̂ = 0 (adımlar numaralı).*

Matrisin adı esas matristir (essential matrix): `E = [t]_(×) R` (SZ (7.10)-(7.11)). *E*'nin özellikleri ve ayrıştırması Konu 3'ün konusudur.

**Eş düzlemlilik ile ikinci türetme** (SZ (7.12)). Üç vektör bir düzlemdedir ancak ve ancak üçlü çarpımları sıfırdır. Bu üç vektörü ikinci kameranın koordinatında yaz:

![Türetme kartı: 5. Kalibre durum: x̂′^T[t]_(×) R x̂ = 0](gorsel/k1-tur-05.png)

*Türetme kartı: Kalibre durum: x̂′^T[t]\_(×) R x̂ = 0 (adımlar numaralı, sonuç kutusu en altta).*

#### 6. Kalibresiz durum: temel matris *F*

![Türetme kartı: 6. Kalibresiz durum: temel matris F](gorsel/k1-tur-06.png)

*Türetme kartı: Kalibresiz durum: temel matris F (adımlar numaralı).*

*F* yalnız piksel koordinatlarıyla çalışır. Bu yüzden eşleşmelerden, kalibrasyon bilinmeden kestirilebilir (Konu 2). *F* ölçeğe kadar tanımlıdır: *λF* de kısıtı sağlar. Sıra önemlidir: *x*′ᵀ*Fx* = 0 ise *x*ᵀ*F*ᵀ*x*′ = 0; ters yönde çalışan matris *F*ᵀ'dir.

> **Sonuç: temel matris.** *x*′ᵀ*Fx* = 0, `F = K′^(−T)[t]_(×) RK^(−1)`, *X*′ = *RX* + *t*. İkinci görüntünün noktası solda, birincinin noktası sağdadır.

#### 7. Epipolar doğrular: *l*′ = *Fx*, *l* = *F*ᵀ*x*′

![Türetme kartı: 7. Epipolar doğrular: l′ = Fx, l = Fᵀx′](gorsel/k1-tur-07.png)

*Türetme kartı: Epipolar doğrular: l′ = Fx, l = Fᵀx′ (adımlar numaralı).*

Bu türetme bir sonuç daha verir: `F ∼ [e′]_(×) H_(∞)`. Genel biçim SZ (7.29)'dadır: `F = [e]_(×) H̃`. Burada *H̃*, sahnedeki herhangi bir düzlemin homografisi olabilir. Kanıt: düzlemdeki noktalar için *x*′ ∼ *H̃x*; *l*′, *e*′ ve *x*′'ten geçer; *l*′ = *e*′×*H̃x*. *H̃* tek değildir: *H̃* + *e*′*v*ᵀ aynı *F*'yi verir, çünkü `[e′]_(×) e′ = 0` (SZ s. 354).

#### 8. Epipoller: *Fe* = 0, *F*ᵀ*e*′ = 0

![Türetme kartı: 8. Epipoller: Fe = 0, Fᵀe′ = 0](gorsel/k1-tur-08.png)

*Türetme kartı: Epipoller: Fe = 0, Fᵀe′ = 0 (adımlar numaralı).*

#### 9. Rütbe 2 ve 7 serbestlik

![Türetme kartı: 9. Rütbe 2 ve 7 serbestlik](gorsel/k1-tur-09.png)

*Türetme kartı: Rütbe 2 ve 7 serbestlik (adımlar numaralı, sonuç kutusu en altta).*

#### 10. Arama daralması, doğruya uzaklık ve Sampson uzaklığı

**2B'den 1B'ye.** *x*'in eşi *l*′ üstündedir. *W*×*H* görüntüde 2B arama *WH* aday tarar. Bir doğru görüntüyü en çok köşegen boyunca keser: en çok √(*W*² + *H*²) aday. 1920×1080 için 2 073 600 yerine en çok 2203; oran en az 941. Derinlik aralığı [*Z*ₘᵢₙ, *Z*ₘₐₓ] biliniyorsa aday bölge *X*(*Z*ₘᵢₙ) ile *X*(*Z*ₘₐₓ)'ün görüntüleri arasındaki parçadır (Şekil 2). Gürültü yüzünden arama tam doğruda değil, birkaç piksellik bir şeritte yapılır.

**Noktanın doğruya uzaklığı.**

![Türetme kartı: 10. Arama daralması, doğruya uzaklık ve Sampson uzaklığı](gorsel/k1-tur-10.png)

*Türetme kartı: Arama daralması, doğruya uzaklık ve Sampson uzaklığı (adımlar numaralı).*

**Cebirsel artık bir uzaklık değildir.** *ε* = *x*′ᵀ*Fx*, *F*'nin ölçeğiyle büyür: *F* → 1000*F* ise *ε* 1000 kat büyür. Birimi de piksel değildir. Bu yüzden eşik doğrudan *ε*'a uygulanmaz.

![Noktanın epipolar doğruya dik uzaklığı ve Sampson düzeltmesi](gorsel/k1-sek-03.png)

*Şekil 3. Tek yönlü uzaklık d(x', l') yalnız x''yü oynatır; x'i kusursuz sayar (kesikli). Sampson uzaklığı iki noktayı birlikte, en kısa toplam yer değiştirmeyle (turuncu oklar) kısıtı sağlayan çifte taşır. Gürültü iki görüntüde de varsa doğru ölçü budur.*

**Sampson uzaklığı: türetme.** Amaç: ölçülen dört sayıyı **z** = (*x*, *y*, *x*′, *y*′) en az oynatıp kısıtı sağlatmak. Kesin çözüm (geometrik hata) altıncı derece bir polinom ister (Hartley-Sturm; SZ s. 347; OpenCV'de `correctMatches`; Konu 4). Sampson bu sorunu birinci mertebede çözer.

![Türetme kartı: 10. Arama daralması, doğruya uzaklık ve Sampson uzaklığı](gorsel/k1-tur-11.png)

*Türetme kartı: Arama daralması, doğruya uzaklık ve Sampson uzaklığı (adımlar numaralı).*

![Formül: d_S^2 = \frac{(x'^\top F x)^2}{(Fx)_1^2 + (Fx)_2^2 + (F^\top x')_1^2 + (F^\top x')_2^2}.](gorsel/k1-form-02.png)

Üç not. (1) `d_S`, *F*'nin ölçeğinden bağımsızdır: pay ve payda *λ*² ile çarpılır. Birimi pikseldir. (2) Payda, iki tek yönlü uzaklığın paydalarının toplamıdır; bu yüzden `d_S ≤ min(d(x′, Fx), d(x, F^T x′))`. (3) `cv2.sampsonDistance` bu formülün *karesini* döndürür (OpenCV belgesi, calib3d). Gürültü iki görüntüde de *σ* standart sapmalı ve bağımsız Gauss ise `d_S^2/σ^2` yaklaşık tek serbestlikli *χ*² dağılır: kısıt dört boyutlu uzayda tek bir denklemdir; gürültünün yalnız bir bileşeni (yüzeye dik olanı) ölçülür. Bu, RANSAC eşiğinin (Ders 4.3) *χ*₁² ile seçilmesinin gerekçesidir.

> **Sonuç: uzaklıklar.** Tek yönlü: |*x*′ᵀ*Fx*|/√((*Fx*)₁² + (*Fx*)₂²). Sampson: |*x*′ᵀ*Fx*|/√((*Fx*)₁² + (*Fx*)₂² + (*F*ᵀ*x*′)₁² + (*F*ᵀ*x*′)₂²). İkisi de pikseldir ve *F*'nin ölçeğinden bağımsızdır; cebirsel artık değildir.

#### 11. Saf dönme: *F* tanımsız, homografi geçerli

![Türetme kartı: 11. Saf dönme: F tanımsız, homografi geçerli](gorsel/k1-tur-12.png)

*Türetme kartı: Saf dönme: F tanımsız, homografi geçerli (adımlar numaralı, sonuç kutusu en altta).*

#### 12. İki IP kameralı düzenekte epipolar doğru çizimi

Aynı alanı gören iki sabit IP kamera için iş akışı:

![Türetme kartı: 12. İki IP kameralı düzenekte epipolar doğru çizimi](gorsel/k1-tur-13.png)

*Türetme kartı: İki IP kameralı düzenekte epipolar doğru çizimi (adımlar numaralı).*

Bu makinede kamera yok. Bu derste kamera karesi yerine OpenCV örnek görüntüsü kullanılır: `left01..14.jpg` ve `right01..14.jpg` bir stereo kamera çiftinin satranç tahtası kareleridir (kodun 7. bölümü). Sentetik iki IP kamera (1280×720 ve 1920×1080) kodun 3. bölümündedir.

### Elle örnek: *K*, *R*, *t*'den *F*'ye, *F*'den doğruya ve uzaklığa

Küçük sayılar: 100×100 piksellik iki aynı kamera. *K* = *K*′ = `[[100, 0, 50], [0, 100, 50], [0, 0, 1]]`. İkinci kamera *C*′ = (3; 0; 1)'de durur ve *y* ekseni çevresinde dönerek (0; 0; 5) noktasına bakar. cos = 0,8, sin = 0,6 (36,87°).

#### Adım 1: *R* ve *t*

*R*'nin satırları ikinci kameranın eksenleridir (birinci kamera koordinatında). Üçüncü satır bakış yönüdür: *C*′'den (0, 0, 5)'e: (−3, 0, 4)/5 = (−0,6; 0; 0,8).

![Formül: R = \begin{pmatrix} 0{,}8 & 0 & 0{,}6 \\ 0 & 1 & 0 \\ -0{,}6 & 0 & 0{,}8 \end{pmatrix}.](gorsel/k1-form-03.png)

- Denetim: 1. satır × 2. satır = (0,8; 0; 0,6)×(0; 1; 0) = (−0,6; 0; 0,8) = 3. satır. det *R* = 1.
- *t* = −*RC*′: *RC*′ = (0,8·3 + 0,6·1; 0; − 0,6·3 + 0,8·1) = (3; 0; − 1). *t* = (−3; 0; 1).

#### Adım 2: `[t]_(×)` ve *E*

![Formül: [t]_\times = \begin{pmatrix} 0 & -1 & 0 \\ 1 & 0 & 3 \\ 0 & -3 & 0 \end{pmatrix}, \qquad E = [t]_\times R = \begin{pmatrix} 0 & -1 & 0 \\ -1 & 0 & 3 \\ 0 & -3 & 0 \end{pmatrix}.](gorsel/k1-form-04.png)

- `[t]_(×)`: −*t*₃ = −1, *t*₂ = 0, *t*₃ = 1, −*t*₁ = 3, −*t*₂ = 0, *t*₁ = −3.
- *E*'nin 1. satırı = −1·(*R*'nin 2. satırı) = (0, −1, 0). 2. satır = 1·(0,8; 0; 0,6) + 3·(−0,6; 0; 0,8) = (−1; 0; 3). 3. satır = −3·(0, 1, 0) = (0, −3, 0).

#### Adım 3: *F* = *K*′⁻ᵀ*EK*⁻¹

- *K*⁻¹ = `[[0,01, 0, −0,5], [0, 0,01, −0,5], [0, 0, 1]]`, *K*′⁻ᵀ = `[[0,01, 0, 0], [0, 0,01, 0], [−0,5, −0,5, 1]]`.
- *EK*⁻¹: 1. satır (0; − 0,01; 0,5). 2. satır (−0,01; 0; 0,5 + 3) = (−0,01; 0; 3,5). 3. satır (0; − 0,03; 1,5).
- Soldan *K*′⁻ᵀ: 1. satır = 0,01·(1. satır) = (0; − 0,0001; 0,005). 2. satır = (−0,0001; 0; 0,035). 3. satır = −0,5·(1.) −0,5·(2.) + (3.) = (0,005; 0,005 − 0,03; − 0,25 − 1,75 + 1,5) = (0,005; − 0,025; − 0,5).
- Ölçek serbest; 10⁴ ile çarp:

![Formül: F \sim \begin{pmatrix} 0 & -1 & 50 \\ -1 & 0 & 350 \\ 50 & -250 & -5000 \end{pmatrix}.](gorsel/k1-form-05.png)

Bundan sonra bu ölçekli *F* kullanılır. det *F* = 0·(…) − (−1)·((−1)(−5000) − 350·50) + 50·((−1)(−250) − 0) = (5000 − 17 500) + 12 500 = 0. Rütbe 2.

#### Adım 4: iki nokta ve kısıt

- *X*₁ = (0, 0, 5): *x* = (50, 50). *X*₁′ = *RX*₁ + *t* = (3; 0; 4) + (−3; 0; 1) = (0; 0; 5); *x*′ = (50, 50).
- *l*′ = *Fx* = (0 − 50 + 50; − 50 + 350; 2500 − 12 500 − 5000) = (0; 300; − 15 000). Doğru: 300*y*′ = 15 000, yani *y*′ = 50. *x*′ᵀ*l*′ = 300·50 − 15 000 = 0.
- *X*₂ = (1, 1, 5): *x* = (70, 70). *RX*₂ = (0,8 + 3; 1; − 0,6 + 4) = (3,8; 1; 3,4). *X*₂′ = (0,8; 1; 4,4). *x*′ = (100·0,8/4,4 + 50; 100/4,4 + 50) = (68,1818; 72,7273).
- *l*′ = *Fx* = (−70 + 50; − 70 + 350; 3500 − 17 500 − 5000) = (−20; 280; − 19 000). *x*′ᵀ*l*′ = −20·68,1818 + 280·72,7273 − 19 000 = −1363,636 + 20 363,636 − 19 000 = 0.

#### Adım 5: epipoller

- *e* = *KC*′ = (100·3 + 50·1; 50·1; 1) = (350; 50; 1). *Fe*: −50 + 50 = 0; −350 + 350 = 0; 17 500 − 12 500 − 5000 = 0.
- *e*′ = *K*′*t* = (−300 + 50; 0 + 50; 1) = (−250; 50; 1). *e*′ᵀ*F*: 0 − 50 + 50 = 0; 250 + 0 − 250 = 0; −12 500 + 17 500 − 5000 = 0.
- İki epipol de 100×100 görüntünün dışındadır. *X*₂'nin doğrusu *e*′'den geçer: −20·(−250) + 280·50 − 19 000 = 5000 + 14 000 − 19 000 = 0.

#### Adım 6: ışın parçası (Şekil 2)

- *x* = (70, 70)'in ışını *X*(*Z*) = *Z* *K*⁻¹*x* = *Z* (0,2; 0,2; 1).
- *Z* = 4: *X* = (0,8; 0,8; 4), *X*′ = (0,64 + 2,4 − 3; 0,8; − 0,48 + 3,2 + 1) = (0,04; 0,8; 3,72), *x*′ = (51,0753; 71,5054).
- *Z* = 6: *X* = (1,2; 1,2; 6), *X*′ = (1,56; 1,2; 5,08), *x*′ = (80,7087; 73,6220). Parça boyu √(29,6334² + 2,1166²) = 29,709 piksel.
- *Z* → ∞: `H_(∞) x = KRK^(−1) x`. *R*(0,2; 0,2; 1) = (0,76; 0,2; 0,68); *K*· = (110; 54; 0,68); `x′_(∞) = (161,7647; 79,4118)`. Görüntünün dışında.

#### Adım 7: gürültülü ölçüm, iki uzaklık

*X*₂'nin eşi (69, 72) olarak ölçülmüş olsun (doğru değer (68,18; 72,73)).

- Cebirsel artık: *ε* = −20·69 + 280·72 − 19 000 = −1380 + 20 160 − 19 000 = −220.
- Tek yönlü uzaklık: √((−20)² + 280²) = √(78 800) = 280,7134. *d* = 220/280,7134 = 0,783718 piksel.
- *F*ᵀ*x*′: *F*'nin sütunlarıyla iç çarpım. 1. sütun (0, −1, 50): −72 + 50 = −22. 2. sütun (−1, 0, −250): −69 − 250 = −319. 3. sütun (50, 350, −5000): 3450 + 25 200 − 5000 = 23 650.
- Sampson paydası: 400 + 78 400 + 484 + 101 761 = 181 045. `d_S^2 = 48 400/181 045 = 0,267337`. `d_S = 0,517046` piksel. `d_S < d`: Sampson düzeltmeyi iki görüntüye paylaştırır.

![Tablo](gorsel/k1-tab-01.png)

### Kod: *F*'yi kur, doğrula, çiz

Dosya: `asama-4/kod/0014_epipolar_temel_matris.py`. Ortam: Python 3.12, NumPy 2.5.5, OpenCV (contrib) 5.1.0, Matplotlib; yalnız CPU, bu makinede yaklaşık 3 saniye. Tohum sabit (`default_rng(14)`). Yardımcı işlevler:

- `capraz(t)`: `[t]_(×)` matrisini 4. bölümdeki tanımla kurar.
- `temel_matris(K1, K2, R, t)`: `F = K′^(−T)[t]_(×) RK^(−1)`. `np.linalg.inv(K2).T`, *K*′⁻ᵀ'dir.
- `homojen(p)`: (*N*, 2) noktalara 1 sütunu ekler.
- `izdusum(K, R, t, X)`: Ders 4.1, Konu 1'deki izdüşüm; satır vektörleriyle `X @ R.T + t`, sonra `@ K.T` ve son bileşene bölme. Derinliği de döndürür; "önde mi" denetimi için.
- `dogruya_uzaklik(F, x1, x2)`: `homojen(x1) @ F.T` her satırda *Fx*'i verir. Pay |*x*′ᵀ*Fx*|, payda `np.hypot(a, b)`.
- `sampson(F, x1, x2)`: 10. bölümdeki formül. `h2 @ F` her satırda *F*ᵀ*x*′'yü verir (*x*′ᵀ*F* satırı). Karesini değil, kendisini döndürür.
- `bos_uzay(A)`: SVD'nin son sağ tekil vektörü. Sol sıfır uzayı için `bos_uzay(F.T)` çağrılır.
- `isaretli_normal(F)`: iki *F*'yi karşılaştırmak için Frobenius normunu 1 yapar ve işareti sabitler. *F* ile −*F* aynı geometriyi verir.

Bölümler: (1) elle örnek; (2) `[t]_(×)`'in beş özelliği 1000 rastgele vektörde; (3) iki sentetik IP kamera, 500 nokta; rütbe-2 matristen kamera çifti (karşıt yön); (4) gürültü ve uzaklık ölçüleri; (5) şerit araması; (6) saf dönme; (7) gerçek kare çifti. Her bölüm eşiğini ve GEÇTİ/KALDI sonucunu yazar.

```
"""Ders 0014 — Epipolar geometri ve temel matris.

Bölümler:
  1. Elle örnek: [t]x, E = [t]x R, F = K'^-T E K^-1, kısıt, epipolar doğrular, epipoller,
     doğruya uzaklık ve Sampson uzaklığı (cv2.sampsonDistance ile karşılaştırma)
  2. Çapraz çarpım matrisi: özellikler ve (Ma)x(Mb) = det(M) M^-T (a x b) özdeşliği
  3. Sentetik iki kamera: F'yi K, K', R, t'den kurma; kısıt, epipol, rütbe, F = [e']x H_inf;
     karşıt yön: rütbe-2 matristen K', R, t kurma
  4. Gürültü: epipolar uzaklık, Sampson ve kesin geometrik hata (cv2.correctMatches)
  5. Arama daralması: 2B aramadan 1B şeride
  6. Saf dönme: F = 0, homografi ve (7.13) sisteminin 3 boyutlu sıfır uzayı
  7. Gerçek kare çifti (OpenCV örneği left/right): stereoCalibrate, F'yi K, R, t'den kurma,
     epipolar doğru çizimi
Bu derste kamera karesi yerine OpenCV örnek görüntüleri kullanılır (asama-4/veri/opencv).
Yalnız CPU, birkaç saniye. Tohum sabit.
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf
KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri" / "opencv"
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
rng = np.random.default_rng(14)
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
DESEN = (9, 6)                             # iç köşe sayısı (sütun, satır)
ESIK = 1e-9                                # sayısal eşitlik eşiği


def veri_yolu(ad):
    """Örnek dosyanın yolunu döndürür; yoksa indirme adresini yazar ve çıkar."""
    yol = VERI / ad
    if not yol.exists():
        print(f"{yol} yok. İndir: {ADRES}{ad}")
        sys.exit(1)
    return yol


def capraz(t):
    """[t]x: capraz(t) @ a == np.cross(t, a). SZ (2.32)."""
    return np.array([[0, -t[2], t[1]],
                     [t[2], 0, -t[0]],
                     [-t[1], t[0], 0]], dtype=float)


def temel_matris(K1, K2, R, t):
    """F = K2^-T [t]x R K1^-1. X2 = R X1 + t (1. kameradan 2. kameraya)."""
    return np.linalg.inv(K2).T @ capraz(t) @ R @ np.linalg.inv(K1)


def homojen(p):
    """(N, 2) noktalara 1 sütunu ekler: (N, 3)."""
    return np.c_[p, np.ones(len(p))]


def izdusum(K, R, t, X):
    """(N, 3) noktaları K[R|t] ile piksele götürür; derinliği de döndürür."""
    Xc = X @ R.T + t
    u = Xc @ K.T
    return u[:, :2] / u[:, 2:], Xc[:, 2]


def dogruya_uzaklik(F, x1, x2):
    """x2'nin l' = F x1 doğrusuna dik uzaklığı (piksel). x1, x2: (N, 2)."""
    l2 = homojen(x1) @ F.T                 # her satır F x1
    pay = np.abs(np.sum(homojen(x2) * l2, axis=1))
    return pay / np.hypot(l2[:, 0], l2[:, 1])


def sampson(F, x1, x2):
    """Sampson uzaklığı (karesi değil). Payda: (Fx)_1^2+(Fx)_2^2+(F^T x')_1^2+(F^T x')_2^2."""
    h1, h2 = homojen(x1), homojen(x2)
    Fx = h1 @ F.T                          # F x
    Ftx = h2 @ F                           # F^T x'
    eps = np.sum(h2 * Fx, axis=1)          # x'^T F x
    payda = Fx[:, 0]**2 + Fx[:, 1]**2 + Ftx[:, 0]**2 + Ftx[:, 1]**2
    return np.abs(eps) / np.sqrt(payda)


def bos_uzay(A):
    """A v = 0 için birim v: SVD'nin son sağ tekil vektörü (Aşama 1, Ders 0002)."""
    return np.linalg.svd(A)[2][-1]


def isaretli_normal(F):
    """F / ||F||_F; en büyük mutlak eleman pozitif olacak biçimde işaret seçilir."""
    G = F / np.linalg.norm(F)
    return G * np.sign(G.flat[np.argmax(np.abs(G))])


def rodrigues(w):
    return cv2.Rodrigues(np.asarray(w, dtype=float))[0]


# ======================================================================== 1. Elle örnek
print("=== 1. Elle örnek ===")
K = np.array([[100., 0, 50], [0, 100, 50], [0, 0, 1]])
R = np.array([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]])
C2 = np.array([3., 0, 1])                  # 2. kameranın merkezi (1. kamera koordinatında)
t = -R @ C2
print("det R =", round(np.linalg.det(R), 12), " R^T R = I:", np.allclose(R.T @ R, np.eye(3)))
print("t = -R C' =", t)
print("[t]x =\n", capraz(t))
E = capraz(t) @ R
print("E = [t]x R =\n", E)
F = temel_matris(K, K, R, t)
print("F =\n", F)
Fs = F * 1e4
print("F x 10^4 =\n", Fs)
print("det F =", np.linalg.det(Fs))
X = np.array([[0., 0, 5], [1, 1, 5]])
x1, _ = izdusum(K, np.eye(3), np.zeros(3), X)
x2, Z2 = izdusum(K, R, t, X)
print("x  =", x1.tolist())
print("x' =", x2.round(4).tolist(), " Z' =", Z2)
for i in range(2):
    l2 = Fs @ np.r_[x1[i], 1]
    print(f"nokta {i}: l' = F x = {l2}, x'^T F x = {np.r_[x2[i], 1] @ l2:.3e}")
e1 = K @ C2                                # 1. kameranın gördüğü 2. merkez
e2 = K @ t                                 # 2. kameranın gördüğü 1. merkez (C = 0)
print("e  = K C' =", e1, " F e =", Fs @ e1)
print("e' = K' t =", e2, " e'^T F =", e2 @ Fs)
print("SVD ile e  =", (bos_uzay(Fs) / bos_uzay(Fs)[2]).round(6))
print("SVD ile e' =", (bos_uzay(Fs.T) / bos_uzay(Fs.T)[2]).round(6))
xo = np.array([[69., 72.]])                # ölçülen (gürültülü) x'
d = dogruya_uzaklik(Fs, x1[1:], xo)[0]
s = sampson(Fs, x1[1:], xo)[0]
eps = np.r_[xo[0], 1] @ Fs @ np.r_[x1[1], 1]
print(f"x'=(69,72): x'^T F x = {eps:.4f}, doğruya uzaklık = {d:.6f}, Sampson = {s:.6f}, "
      f"Sampson^2 = {s*s:.6f}")
s_cv = cv2.sampsonDistance(np.r_[x1[1], 1].reshape(3, 1), np.r_[xo[0], 1].reshape(3, 1), Fs)
print(f"cv2.sampsonDistance = {s_cv:.6f}  (karesini döndürür)")
print("ölçek değişmezliği: Sampson(F) - Sampson(1000 F) =",
      f"{sampson(Fs, x1[1:], xo)[0] - sampson(1000 * Fs, x1[1:], xo)[0]:.1e}")
ln = cv2.computeCorrespondEpilines(x1[1:].reshape(-1, 1, 2), 1, Fs).reshape(3)
print("computeCorrespondEpilines (a^2+b^2=1):", ln, " bizim:", (Fs @ np.r_[x1[1], 1])
      / np.hypot(*(Fs @ np.r_[x1[1], 1])[:2]))
isin = np.array([[z * 0.2, z * 0.2, z] for z in (4.0, 5.0, 6.0)])  # x=(70,70) ışını, Z = 4, 5, 6
uc, _ = izdusum(K, R, t, isin)
print("ışın parçası Z=4,5,6 -> x' =", uc.round(4).tolist(),
      " doğruya uzaklık:", dogruya_uzaklik(Fs, np.repeat(x1[1:], 3, 0), uc).max().round(12))
hinf = K @ R @ np.linalg.inv(K) @ np.r_[x1[1], 1]
print("Z -> sonsuz: x'_inf = H_inf x =", (hinf[:2] / hinf[2]).round(4),
      f" parça boyu (Z=4..6) = {np.linalg.norm(uc[2] - uc[0]):.4f} px")
x3, x3p = np.array([[50., 50.]]), np.array([[50., 51.]])          # Alıştırma 3
print(f"Alıştırma 3: doğruya uzaklık = {dogruya_uzaklik(Fs, x3, x3p)[0]:.6f}, "
      f"Sampson = {sampson(Fs, x3, x3p)[0]:.6f}")
elle_F = np.array([[0., -1, 50], [-1, 0, 350], [50, -250, -5000]])  # Adım 3-7'deki elle değerler
hata1 = max(np.abs(Fs - elle_F).max(), abs(d - 220 / np.sqrt(78800)),
            abs(s - 220 / np.sqrt(181045)), abs(s_cv - s * s))
print("GEÇTİ" if hata1 < ESIK else "KALDI",
      f"(eşik {ESIK:g}: 10^4 F, d, d_S elle değerle; sampsonDistance = d_S^2)")

# ======================================================================== 2. [t]x özellikleri
print("\n=== 2. Çapraz çarpım matrisi ===")
hata = [0.0] * 5
for _ in range(1000):
    a, b, tt = rng.normal(size=(3, 3))
    M = rng.normal(size=(3, 3))
    T = capraz(tt)
    hata[0] = max(hata[0], np.abs(T @ a - np.cross(tt, a)).max())
    hata[1] = max(hata[1], np.abs(T + T.T).max())
    hata[2] = max(hata[2], abs(a @ T @ a), np.abs(T @ tt).max())
    sol = np.cross(M @ a, M @ b)
    sag = np.linalg.det(M) * np.linalg.inv(M).T @ np.cross(a, b)
    hata[3] = max(hata[3], np.abs(sol - sag).max() / np.abs(sol).max())
    hata[4] = max(hata[4], np.linalg.svd(T, compute_uv=False)[2])
print(f"max |[t]x a - t x a|            = {hata[0]:.1e}")
print(f"max |[t]x + [t]x^T|             = {hata[1]:.1e}")
print(f"max |a^T [t]x a|, |[t]x t|      = {hata[2]:.1e}")
print(f"max göreli |(Ma)x(Mb) - det M M^-T (a x b)| = {hata[3]:.1e}")
print(f"max 3. tekil değer ([t]x rütbe 2) = {hata[4]:.1e}")
tt = np.array([1., 2, 2])
print("t = (1,2,2) için [t]x tekil değerleri:", np.linalg.svd(capraz(tt), compute_uv=False),
      " ||t|| =", np.linalg.norm(tt))
print("GEÇTİ" if max(hata) < ESIK else "KALDI", f"(eşik {ESIK:g})")

# ======================================================================== 3. Sentetik iki kamera
print("\n=== 3. Sentetik iki kamera ===")
K1 = np.array([[900., 0, 640], [0, 900, 360], [0, 0, 1]])           # IP kamera 1, 1280x720
K2 = np.array([[1150., 0, 960], [0, 1150, 540], [0, 0, 1]])         # IP kamera 2, 1920x1080
R2 = rodrigues([0.05, -0.35, 0.02])
C2s = np.array([2.0, 0.3, 0.4])            # metre; 1. kamera koordinatında
t2 = -R2 @ C2s
N = 500
X = np.c_[rng.uniform(-3, 3, N), rng.uniform(-2, 2, N), rng.uniform(4, 12, N)]
x1, Z1 = izdusum(K1, np.eye(3), np.zeros(3), X)
x2, Z2s = izdusum(K2, R2, t2, X)
print(f"{N} nokta; iki kamerada da önde: {np.all(Z1 > 0) and np.all(Z2s > 0)}")
F = temel_matris(K1, K2, R2, t2)
Fn = F / np.linalg.norm(F)
artik = np.abs(np.sum(homojen(x2) * (homojen(x1) @ Fn.T), axis=1))
print(f"max |x'^T F x| (||F||=1)       = {artik.max():.2e}")
print(f"max doğruya uzaklık (px)        = {dogruya_uzaklik(F, x1, x2).max():.2e}")
print(f"max Sampson (px)                = {sampson(F, x1, x2).max():.2e}")
sv = np.linalg.svd(Fn, compute_uv=False)
print("F tekil değerleri:", sv, f" s3/s1 = {sv[2]/sv[0]:.1e}, det F = {np.linalg.det(Fn):.1e}")
e1 = K1 @ C2s; e1 = e1 / e1[2]
e2 = K2 @ t2; e2 = e2 / e2[2]
e1s = bos_uzay(Fn); e1s = e1s / e1s[2]
e2s = bos_uzay(Fn.T); e2s = e2s / e2s[2]
print("e  = K C'  =", e1[:2], " SVD:", e1s[:2])
print("e' = K' t  =", e2[:2], " SVD:", e2s[:2])
l2 = homojen(x1) @ Fn.T
print(f"max |e'^T (F x)| / ||F x||      = {np.max(np.abs(l2 @ e2) / np.linalg.norm(l2, axis=1)):.2e}"
      "  (bütün l' doğruları e' noktasından geçer)")
Hinf = K2 @ R2 @ np.linalg.inv(K1)
F_alt = capraz(K2 @ t2) @ Hinf / np.linalg.det(K2)
print(f"max |[e']x H_inf / det K' - F|  = {np.abs(F_alt - F).max() / np.abs(F).max():.1e} (göreli)")
F_cv, _ = cv2.findFundamentalMat(x1, x2, cv2.FM_8POINT)
print(f"cv2.findFundamentalMat (8 nokta, gürültüsüz) ile fark = "
      f"{np.abs(isaretli_normal(F_cv) - isaretli_normal(F)).max():.1e}  (Ders 15)")
# Karşıt yön: herhangi bir rütbe-2 matris bir kamera çiftinin F'sidir (K = I, K', R, t geri kurulur)
U_, s_, Vt_ = np.linalg.svd(np.array([[1., 2, 3], [4, 5, 6], [7, 8, 10]]))
Fr = U_ @ np.diag([s_[0], s_[1], 0]) @ Vt_                  # sabit, rütbesi 2
er = bos_uzay(Fr.T)                                         # e': sol sıfır uzayı
Hg = -capraz(er) @ Fr / (er @ er) + np.outer(er, bos_uzay(Fr))   # v = e: H tersinir
Hg = Hg * np.sign(np.linalg.det(Hg))                        # det H > 0 (F'nin işareti önemsiz)
Kg, Rg = cv2.RQDecomp3x3(Hg)[1:3]                         # H = K' R
D = np.diag(np.sign(np.diag(Kg)))
Kg, Rg = Kg @ D, D @ Rg                                     # K' köşegeni pozitif
tg = np.linalg.solve(Kg, er)                                # e' = K' t
fark_g = np.abs(isaretli_normal(temel_matris(np.eye(3), Kg, Rg, tg)) - isaretli_normal(Fr)).max()
print(f"karşıt yön: K' üst üçgen {np.allclose(np.tril(Kg, -1), 0)}, det R = {np.linalg.det(Rg):.6f}, "
      f"geri kurulan F farkı = {fark_g:.1e}")
gecti = (artik.max() < ESIK and sv[2] / sv[0] < 1e-12 and np.abs(e1s - e1).max() < 1e-6
         and fark_g < ESIK)
print("GEÇTİ" if gecti else "KALDI",
      "(eşik: artık < 1e-9, s3/s1 < 1e-12, epipol farkı < 1e-6 px, karşıt yön farkı < 1e-9)")

# ======================================================================== 4. Gürültü
print("\n=== 4. Gürültü: uzaklık ölçüleri ===")
sigma = 0.5
x2g = x2 + rng.normal(0, sigma, x2.shape)
d1 = dogruya_uzaklik(F, x1, x2g)
print(f"yalnız x' gürültülü (sigma={sigma}): ortalama d^2 / sigma^2 = {np.mean(d1**2)/sigma**2:.3f}"
      "  (beklenen 1: tek serbestlikli ki-kare)")
x1g = x1 + rng.normal(0, sigma, x1.shape)
ds = sampson(F, x1g, x2g)
dd = dogruya_uzaklik(F, x1g, x2g)
dsim = dogruya_uzaklik(F.T, x2g, x1g)
n1, n2 = cv2.correctMatches(F, x1g.reshape(1, -1, 2), x2g.reshape(1, -1, 2))
dgeo = np.sqrt(np.sum((n1.reshape(-1, 2) - x1g)**2, 1) + np.sum((n2.reshape(-1, 2) - x2g)**2, 1))
print(f"iki görüntü de gürültülü: ortalama Sampson^2 / sigma^2 = {np.mean(ds**2)/sigma**2:.3f}")
print(f"ortalama |Sampson - geometrik| = {np.mean(np.abs(ds - dgeo)):.2e} px, "
      f"max göreli fark = {np.max(np.abs(ds - dgeo) / dgeo):.2e}")
print(f"ortalama tek yönlü d(x', Fx) = {dd.mean():.4f}, d(x, F^T x') = {dsim.mean():.4f}, "
      f"Sampson = {ds.mean():.4f}, geometrik = {dgeo.mean():.4f}")
oran = np.mean(ds**2) / sigma**2
print("GEÇTİ" if abs(oran - 1) < 0.15 and np.max(np.abs(ds - dgeo) / dgeo) < 1e-3 else "KALDI",
      "(eşik: |oran - 1| < 0,15; Sampson ile geometrik göreli fark < 1e-3)")

# ======================================================================== 5. Arama daralması
print("\n=== 5. Arama daralması ===")
W, H = 1920, 1080
kosegen = np.hypot(W, H)
print(f"{W}x{H}: 2B aday = {W*H}, 1B doğru boyu <= {kosegen:.0f} px, oran >= {W*H/kosegen:.0f}")
bant = 2.0
uz = np.abs(homojen(x2g) @ (homojen(x1g) @ F.T).T)        # uz[j, i] = |x'_j^T F x_i|
uz = uz / np.linalg.norm((homojen(x1g) @ F.T)[:, :2], axis=1)[None, :]
aday = (uz < bant).sum(axis=0)
print(f"{N} aday içinden {bant} px şeritte kalan: ortalama {aday.mean():.1f}, "
      f"en çok {aday.max()}; doğru eşleşme şeritte: {np.mean(np.diag(uz) < bant):.3f}")
gecti = (int(W * H / kosegen) >= 941 and aday.mean() < 0.02 * N
         and np.mean(np.diag(uz) < bant) > 0.9)
print("GEÇTİ" if gecti else "KALDI",
      "(eşik: oran >= 941; ortalama aday < %2 N; doğru eşleşmenin > %90'ı şeritte)")

# ======================================================================== 6. Saf dönme
print("\n=== 6. Saf dönme ===")
x2r, _ = izdusum(K2, R2, np.zeros(3), X)
F0 = temel_matris(K1, K2, R2, np.zeros(3))
print("t = 0: ||F|| =", np.linalg.norm(F0))
Hr = K2 @ R2 @ np.linalg.inv(K1)
p = homojen(x1) @ Hr.T
print(f"H = K' R K^-1 ile max aktarım hatası = {np.abs(p[:, :2]/p[:, 2:] - x2r).max():.1e} px")
art = 0.0
for _ in range(100):
    G = capraz(rng.normal(size=3)) @ Hr
    G = G / np.linalg.norm(G)
    art = max(art, np.abs(np.sum(homojen(x2r) * (homojen(x1) @ G.T), axis=1)).max())
print(f"100 rastgele v için [v]x H kısıtı sağlar: max |x'^T [v]x H x| = {art:.1e}")


def a_matrisi(xa, xb):
    """SZ (7.13): her eşleşme için z = vec(x' x^T) (satır sırası); A f = 0."""
    ha, hb = homojen(xa), homojen(xb)
    return np.einsum("ni,nj->nij", hb, ha).reshape(len(xa), 9)


def koordinat_olcekle(x, Kx):
    """Koşulu iyileştirmek için K^-1 ile normalleştirilmiş koordinat (yalnız sayım için)."""
    return (homojen(x) @ np.linalg.inv(Kx).T)[:, :2]


sifir = {}
for ad, xb in [("t != 0", x2), ("t = 0 ", x2r)]:
    s_A = np.linalg.svd(a_matrisi(koordinat_olcekle(x1, K1), koordinat_olcekle(xb, K2)),
                        compute_uv=False)
    print(f"{ad}: A'nın en küçük 4 tekil değeri / en büyük = {(s_A[-4:] / s_A[0])}")
    sifir[ad.strip()] = int(np.sum(s_A / s_A[0] < 1e-12))
print("sıfır tekil değer sayısı:", sifir)
print("GEÇTİ" if np.linalg.norm(F0) == 0 and sifir == {"t != 0": 1, "t = 0": 3} else "KALDI",
      "(eşik: ||F|| = 0; s/s1 < 1e-12 olan tekil değer: t != 0 iken 1, t = 0 iken 3)")

# ======================================================================== 7. Gerçek kare çifti
print("\n=== 7. Gerçek kare çifti (OpenCV left/right) ===")
nesne = np.zeros((DESEN[0] * DESEN[1], 3), np.float32)
nesne[:, :2] = np.mgrid[0:DESEN[0], 0:DESEN[1]].T.reshape(-1, 2)   # kare kenarı = 1 birim
kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
op, ip1, ip2, adlar = [], [], [], []
for i in range(1, 15):
    yol1, yol2 = VERI / f"left{i:02d}.jpg", VERI / f"right{i:02d}.jpg"
    if not yol1.exists() or not yol2.exists():
        continue
    g1 = cv2.imread(str(yol1), cv2.IMREAD_GRAYSCALE)
    g2 = cv2.imread(str(yol2), cv2.IMREAD_GRAYSCALE)
    b1, k1 = cv2.findChessboardCorners(g1, DESEN)
    b2, k2 = cv2.findChessboardCorners(g2, DESEN)
    if not (b1 and b2):
        continue
    op.append(nesne)
    ip1.append(cv2.cornerSubPix(g1, k1, (11, 11), (-1, -1), kriter))
    ip2.append(cv2.cornerSubPix(g2, k2, (11, 11), (-1, -1), kriter))
    adlar.append(i)
if not adlar:
    veri_yolu("left01.jpg")
boy = g1.shape[::-1]
print("kullanılan çiftler:", adlar)
r1, Kl, dl, _, _ = cv2.calibrateCamera(op, ip1, boy, None, None)
r2, Kr, dr, _, _ = cv2.calibrateCamera(op, ip2, boy, None, None)
rs, Kl, dl, Kr, dr, Rs, Ts, Es, Fs_cv = cv2.stereoCalibrate(
    op, ip1, ip2, Kl, dl, Kr, dr, boy, flags=cv2.CALIB_FIX_INTRINSIC)
print(f"tek kamera RMS: sol {r1:.4f}, sağ {r2:.4f} px; stereo RMS {rs:.4f} px")
print("K sol =\n", Kl, "\nK sağ =\n", Kr)
print("R =\n", Rs, "\nt =", Ts.ravel(), " (kare kenarı birimi)  |t| =", np.linalg.norm(Ts))
F_biz = temel_matris(Kl, Kr, Rs, Ts.ravel())
print(f"bizim F ile stereoCalibrate F farkı = "
      f"{np.abs(isaretli_normal(F_biz) - isaretli_normal(Fs_cv)).max():.1e}")
print(f"bizim E ile stereoCalibrate E farkı = "
      f"{np.abs(isaretli_normal(capraz(Ts.ravel()) @ Rs) - isaretli_normal(Es)).max():.1e}")
sv = np.linalg.svd(F_biz / np.linalg.norm(F_biz), compute_uv=False)
print("F tekil değerleri (||F||=1):", sv)
eL = bos_uzay(F_biz); eR = bos_uzay(F_biz.T)
print("epipol sol =", (eL / eL[2])[:2], " sağ =", (eR / eR[2])[:2])
for ad, j in [("left01/right01", 0)]:
    ham1, ham2 = ip1[j].reshape(-1, 2), ip2[j].reshape(-1, 2)
    duz1 = cv2.undistortPoints(ip1[j], Kl, dl, P=Kl).reshape(-1, 2)
    duz2 = cv2.undistortPoints(ip2[j], Kr, dr, P=Kr).reshape(-1, 2)
    dh = dogruya_uzaklik(F_biz, ham1, ham2)
    du = dogruya_uzaklik(F_biz, duz1, duz2)
    su = sampson(F_biz, duz1, duz2)
    print(f"{ad}, 54 köşe: bozulma düzeltmesiz doğruya uzaklık ort {dh.mean():.3f}, "
          f"max {dh.max():.3f} px")
    print(f"{ad}, 54 köşe: bozulma düzeltmeli  doğruya uzaklık ort {du.mean():.3f}, "
          f"max {du.max():.3f} px; Sampson ort {su.mean():.3f} px")
tum = np.concatenate([sampson(F_biz, cv2.undistortPoints(a, Kl, dl, P=Kl).reshape(-1, 2),
                              cv2.undistortPoints(b, Kr, dr, P=Kr).reshape(-1, 2))
                      for a, b in zip(ip1, ip2)])
print(f"bütün çiftler ({len(tum)} köşe): Sampson ortanca {np.median(tum):.3f}, "
      f"%95 {np.percentile(tum, 95):.3f} px")
print("GEÇTİ" if np.percentile(tum, 95) < 1.0 else "KALDI", "(eşik: %95 Sampson < 1 px)")

# ---------------------------------------------------------------- şekil 1: sentetik
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
sec = rng.choice(N, 8, replace=False)
renk = plt.cm.tab10(np.arange(8))
for k, i in enumerate(sec):
    ax[0].plot(*x1[i], "o", color=renk[k])
    ax[1].plot(*x2[i], "o", color=renk[k])
    a, b, c = F @ np.r_[x1[i], 1]          # sağda l' = F x
    xs = np.array([0, 1920.])
    ax[1].plot(xs, -(a * xs + c) / b, color=renk[k], lw=1)
    a, b, c = F.T @ np.r_[x2[i], 1]        # solda l = F^T x'
    xs = np.array([0, 1280.])
    ax[0].plot(xs, -(a * xs + c) / b, color=renk[k], lw=1)
ax[0].set_xlim(0, 1280); ax[0].set_ylim(720, 0)
ax[1].set_xlim(0, 1920); ax[1].set_ylim(1080, 0)
ax[0].set_title(f"Kamera 1 (1280x720): l = F^T x'; epipol ({e1[0]:.0f}, {e1[1]:.0f}) dışarıda")
ax[1].set_title(f"Kamera 2 (1920x1080): l' = F x; epipol ({e2[0]:.0f}, {e2[1]:.0f})")
for a_ in ax:
    a_.set_aspect("equal")
fig.tight_layout()
fig.savefig(CIKTI / "0014_sentetik_epipolar.png", dpi=100)
plt.close(fig)

# ---------------------------------------------------------------- şekil 2: gürültü dağılımı
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(ds**2 / sigma**2, bins=40, range=(0, 8), density=True, alpha=0.7, label="Sampson$^2/\\sigma^2$")
z = np.linspace(0.02, 8, 300)
ax[0].plot(z, np.exp(-z / 2) / np.sqrt(2 * np.pi * z), "k", label="ki-kare, 1 serbestlik")
ax[0].set_ylim(0, 1.2); ax[0].legend(); ax[0].set_title("Gürültü σ = 0,5 px, 500 eşleşme")
ax[1].plot(dgeo, ds, ".", ms=3)
ax[1].plot([0, dgeo.max()], [0, dgeo.max()], "k", lw=0.8)
ax[1].set_xlabel("kesin geometrik hata (correctMatches), px"); ax[1].set_ylabel("Sampson, px")
ax[1].set_title("Sampson birinci mertebe yaklaşımı")
fig.tight_layout()
fig.savefig(CIKTI / "0014_sampson.png", dpi=100)
plt.close(fig)

# ---------------------------------------------------------------- şekil 3: gerçek çift
j = 0
img1 = cv2.undistort(cv2.imread(str(VERI / f"left{adlar[j]:02d}.jpg")), Kl, dl)
img2 = cv2.undistort(cv2.imread(str(VERI / f"right{adlar[j]:02d}.jpg")), Kr, dr)
duz1 = cv2.undistortPoints(ip1[j], Kl, dl, P=Kl).reshape(-1, 2)
duz2 = cv2.undistortPoints(ip2[j], Kr, dr, P=Kr).reshape(-1, 2)
fig, ax = plt.subplots(1, 2, figsize=(12, 5.0))
ax[0].imshow(img1[..., ::-1]); ax[1].imshow(img2[..., ::-1])
for k, i in enumerate([0, 8, 22, 31, 45, 53]):
    c = plt.cm.tab10(k)
    ax[0].plot(*duz1[i], "o", color=c, ms=6)
    ax[1].plot(*duz2[i], "o", color=c, ms=6)
    a, b, cc = F_biz @ np.r_[duz1[i], 1]
    xs = np.array([0, boy[0] - 1.])
    ax[1].plot(xs, -(a * xs + cc) / b, color=c, lw=1.2)
    a, b, cc = F_biz.T @ np.r_[duz2[i], 1]
    ax[0].plot(xs, -(a * xs + cc) / b, color=c, lw=1.2)
for a_ in ax:
    a_.set_xlim(0, boy[0]); a_.set_ylim(boy[1], 0); a_.axis("off")
ax[0].set_title(f"left{adlar[j]:02d} (bozulması düzeltilmiş): l = F^T x'", fontsize=11)
ax[1].set_title(f"right{adlar[j]:02d}: l' = F x, F = K'^-T [t]x R K^-1", fontsize=11)
fig.tight_layout()
fig.savefig(CIKTI / "0014_gercek_epipolar.png", dpi=100)
plt.close(fig)
print("\nyazıldı: 0014_sentetik_epipolar.png, 0014_sampson.png, 0014_gercek_epipolar.png")
```

Bu makinedeki gerçek çıktı:

```
=== 1. Elle örnek ===
det R = 1.0  R^T R = I: True
t = -R C' = [-3.  0.  1.]
[t]x =
 [[ 0. -1.  0.]
 [ 1.  0.  3.]
 [-0. -3.  0.]]
E = [t]x R =
 [[ 0. -1.  0.]
 [-1.  0.  3.]
 [ 0. -3.  0.]]
F =
 [[ 0.     -0.0001  0.005 ]
 [-0.0001  0.      0.035 ]
 [ 0.005  -0.025  -0.5   ]]
F x 10^4 =
 [[    0.    -1.    50.]
 [   -1.     0.   350.]
 [   50.  -250. -5000.]]
det F = 0.0
x  = [[50.0, 50.0], [70.0, 70.0]]
x' = [[50.0, 50.0], [68.1818, 72.7273]]  Z' = [5.  4.4]
nokta 0: l' = F x = [     0.    300. -15000.], x'^T F x = 1.819e-12
nokta 1: l' = F x = [   -20.    280. -19000.], x'^T F x = 3.638e-12
e  = K C' = [350.  50.   1.]  F e = [ 0. -0.  0.]
e' = K' t = [-250.   50.    1.]  e'^T F = [ 0.  0. -0.]
SVD ile e  = [350.  50.   1.]
SVD ile e' = [-250.   50.    1.]
x'=(69,72): x'^T F x = -220.0000, doğruya uzaklık = 0.783718, Sampson = 0.517046, Sampson^2 = 0.267337
cv2.sampsonDistance = 0.267337  (karesini döndürür)
ölçek değişmezliği: Sampson(F) - Sampson(1000 F) = 2.2e-16
computeCorrespondEpilines (a^2+b^2=1): [ -0.071247   0.997459 -67.684697]  bizim: [ -0.071247   0.997459 -67.684697]
ışın parçası Z=4,5,6 -> x' = [[51.0753, 71.5054], [68.1818, 72.7273], [80.7087, 73.622]]  doğruya uzaklık: 0.0
Z -> sonsuz: x'_inf = H_inf x = [161.7647  79.4118]  parça boyu (Z=4..6) = 29.7089 px
Alıştırma 3: doğruya uzaklık = 1.000000, Sampson = 0.707105
GEÇTİ (eşik 1e-09: 10^4 F, d, d_S elle değerle; sampsonDistance = d_S^2)

=== 2. Çapraz çarpım matrisi ===
max |[t]x a - t x a|            = 8.9e-16
max |[t]x + [t]x^T|             = 0.0e+00
max |a^T [t]x a|, |[t]x t|      = 2.2e-15
max göreli |(Ma)x(Mb) - det M M^-T (a x b)| = 4.5e-15
max 3. tekil değer ([t]x rütbe 2) = 4.8e-16
t = (1,2,2) için [t]x tekil değerleri: [3. 3. 0.]  ||t|| = 3.0
GEÇTİ (eşik 1e-09)

=== 3. Sentetik iki kamera ===
500 nokta; iki kamerada da önde: True
max |x'^T F x| (||F||=1)       = 2.84e-14
max doğruya uzaklık (px)        = 4.61e-13
max Sampson (px)                = 1.99e-13
F tekil değerleri: [0.999946 0.010344 0.      ]  s3/s1 = 7.2e-18, det F = 4.6e-23
e  = K C'  = [5140. 1035.]  SVD: [5140. 1035.]
e' = K' t  = [2813.29762   861.304728]  SVD: [2813.29762   861.304728]
max |e'^T (F x)| / ||F x||      = 2.43e-14  (bütün l' doğruları e' noktasından geçer)
max |[e']x H_inf / det K' - F|  = 3.9e-15 (göreli)
cv2.findFundamentalMat (8 nokta, gürültüsüz) ile fark = 1.2e-07  (Ders 15)
karşıt yön: K' üst üçgen True, det R = 1.000000, geri kurulan F farkı = 2.2e-16
GEÇTİ (eşik: artık < 1e-9, s3/s1 < 1e-12, epipol farkı < 1e-6 px, karşıt yön farkı < 1e-9)

=== 4. Gürültü: uzaklık ölçüleri ===
yalnız x' gürültülü (sigma=0.5): ortalama d^2 / sigma^2 = 1.065  (beklenen 1: tek serbestlikli ki-kare)
iki görüntü de gürültülü: ortalama Sampson^2 / sigma^2 = 1.078
ortalama |Sampson - geometrik| = 2.23e-06 px, max göreli fark = 3.72e-05
ortalama tek yönlü d(x', Fx) = 0.7988, d(x, F^T x') = 0.4895, Sampson = 0.4154, geometrik = 0.4154
GEÇTİ (eşik: |oran - 1| < 0,15; Sampson ile geometrik göreli fark < 1e-3)

=== 5. Arama daralması ===
1920x1080: 2B aday = 2073600, 1B doğru boyu <= 2203 px, oran >= 941
500 aday içinden 2.0 px şeritte kalan: ortalama 3.4, en çok 11; doğru eşleşme şeritte: 0.956
GEÇTİ (eşik: oran >= 941; ortalama aday < %2 N; doğru eşleşmenin > %90'ı şeritte)

=== 6. Saf dönme ===
t = 0: ||F|| = 0.0
H = K' R K^-1 ile max aktarım hatası = 4.5e-13 px
100 rastgele v için [v]x H kısıtı sağlar: max |x'^T [v]x H x| = 1.3e-12
t != 0: A'nın en küçük 4 tekil değeri / en büyük = [0.057058 0.029938 0.010397 0.      ]
t = 0 : A'nın en küçük 4 tekil değeri / en büyük = [0.031695 0.       0.       0.      ]
sıfır tekil değer sayısı: {'t != 0': 1, 't = 0': 3}
GEÇTİ (eşik: ||F|| = 0; s/s1 < 1e-12 olan tekil değer: t != 0 iken 1, t = 0 iken 3)

=== 7. Gerçek kare çifti (OpenCV left/right) ===
kullanılan çiftler: [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]
tek kamera RMS: sol 0.4087, sağ 0.4586 px; stereo RMS 0.4478 px
K sol =
 [[536.073453   0.       342.370468]
 [  0.       536.016363 235.536871]
 [  0.         0.         1.      ]] 
K sağ =
 [[542.354938   0.       328.324232]
 [  0.       541.615161 246.94735 ]
 [  0.         0.         1.      ]]
R =
 [[ 0.999985  0.004129  0.003531]
 [-0.004128  0.999991 -0.000278]
 [-0.003532  0.000264  0.999994]] 
t = [-3.34425   0.041722  0.052964]  (kare kenarı birimi)  |t| = 3.3449294880139924
bizim F ile stereoCalibrate F farkı = 6.8e-16
bizim E ile stereoCalibrate E farkı = 1.1e-16
F tekil değerleri (||F||=1): [0.999958 0.009138 0.      ]
epipol sol = [-43235.12433     599.368875]  sağ = [-33916.981152    673.599526]
left01/right01, 54 köşe: bozulma düzeltmesiz doğruya uzaklık ort 1.213, max 4.403 px
left01/right01, 54 köşe: bozulma düzeltmeli  doğruya uzaklık ort 0.171, max 0.524 px; Sampson ort 0.121 px
bütün çiftler (702 köşe): Sampson ortanca 0.072, %95 0.259 px
GEÇTİ (eşik: %95 Sampson < 1 px)

yazıldı: 0014_sentetik_epipolar.png, 0014_sampson.png, 0014_gercek_epipolar.png
```

Çıktının okunuşu:

- **1. bölüm:** elle örneğin bütün ara sonuçları birebir çıktı. `cv2.sampsonDistance` 0,267337 döndürdü; bu `d_S^2`'dir, `d_S` değil. `computeCorrespondEpilines` bizim *Fx*'imizi *a*² + *b*² = 1 ölçeğinde verdi. Işın parçasının üç noktası doğrunun üstünde (uzaklık 0). 10⁴*F*, *d*, `d_S` elle değerlerle ve `sampsonDistance` `d_S^2` ile eşleşti; eşik 10⁻⁹: GEÇTİ.
- **2. bölüm:** beş özellik 10⁻¹⁵ düzeyinde sağlandı; eşik 10⁻⁹: GEÇTİ. *t* = (1, 2, 2) için tekil değerler (3, 3, 0) = (‖*t*‖, ‖*t*‖, 0).
- **3. bölüm:** 500 noktada en büyük |*x*′ᵀ*Fx*| (‖*F*‖ = 1) 2,84×10⁻¹⁴; doğruya uzaklık 4,6×10⁻¹³ piksel. *σ*₃/*σ*₁ = 7,2×10⁻¹⁸: rütbe 2. SVD'den bulunan epipoller *KC*′ ve *K*′*t* ile aynı. Bütün *l*′ doğruları *e*′'den geçiyor. `F = [e′]_(×) H_(∞)/det K′` özdeşliği 3,9×10⁻¹⁵ göreli farkla sağlandı. `findFundamentalMat` gürültüsüz veriden aynı *F*'yi 1,2×10⁻⁷ farkla buldu (yöntem Konu 2'de). Karşıt yön: sabit bir rütbe-2 matristen *K*′ (üst üçgen), *R* (det *R* = 1) ve *t* kuruldu; geri kurulan *F* ile fark 2,2×10⁻¹⁶. GEÇTİ.
- **4. bölüm:** yalnız *x*′ gürültülüyken ortalama *d*²/*σ*² = 1,065; iki görüntü de gürültülüyken ortalama `d_S^2/σ^2 = 1,078`. İkisi de *χ*₁²'in beklenen değerine (1) yakın. Sampson ile kesin geometrik hata (`correctMatches`) arasındaki en büyük göreli fark 3,7×10⁻⁵: birinci mertebe yaklaşım bu gürültüde neredeyse kesin. Tek yönlü uzaklık (0,80) Sampson'dan (0,42) büyük: tek yönlü uzaklık, iki görüntünün gürültüsünü bir görüntüye yükler. GEÇTİ (eşik: |oran − 1| < 0,15, göreli fark < 10⁻³).
- **5. bölüm:** 2 piksellik şeritte 500 adaydan ortalama 3,4'ü kalıyor; doğru eşleşmelerin %95,6'sı şeritte. Kalan %4,4 gürültünün kuyruğudur; eşik *σ*'ya göre seçilir (Ders 4.3). GEÇTİ (eşik: oran ≥ 941, ortalama aday *N*'nin %2'sinden az, doğru eşleşmelerin %90'ından çoğu şeritte).
- **6. bölüm:** *t* = 0 iken ‖*F*‖ = 0. *H* = *K*′*RK*⁻¹ eşleşmeleri 4,5×10⁻¹³ piksel hatayla taşıdı. 100 rastgele *v* için `[v]_(×) H` kısıtı sağladı. *A* matrisinin sıfır tekil değer sayısı: *t* ≠ 0 iken 1, *t* = 0 iken 3 (*s*/*s*₁ < 10⁻¹² sayıldı): GEÇTİ.
- **7. bölüm:** 13 stereo çift kullanıldı (OpenCV örneğinde 10 numara yok). `stereoCalibrate` *R* ≈ *I* ve *t* ≈ (−3,34; 0,04; 0,05) kare kenarı verdi: kameralar yan yana, taban çizgisi *x* ekseninde. Kare kenarı 25 mm ise (`left_intrinsics.yml`) taban çizgisi yaklaşık 8,4 cm'dir. Bizim *F* ile OpenCV'nin *F*'si 6,8×10⁻¹⁶ farkla aynı. Epipoller *x* ≈ −43 000 ve −34 000'de: doğrular neredeyse yataydır. Bozulma düzeltilmeden ortalama uzaklık 1,213 piksel (en çok 4,403); düzeltildikten sonra 0,171 piksel. 702 köşede Sampson uzaklığının %95'i 0,259 pikselin altında; eşik 1 piksel: GEÇTİ.

![İki sentetik IP kamerada sekiz nokta ve karşılık gelen epipolar doğrular](gorsel/k1-sek-04.png)

*Şekil 4. Kodun 3. bölümü. Solda 1280×720, sağda 1920×1080 sentetik kamera. Her renk bir 3B noktadır. Sağdaki doğrular l' = Fx, soldakiler l = Fᵀx'. Her nokta kendi rengindeki doğrunun üstündedir. Doğrular görüntü dışındaki epipolde kesişir: solda (5140; 1035), sağda (2813; 861).*

![Sampson uzaklığının karesinin ki-kare dağılımıyla karşılaştırılması ve kesin geometrik hatayla ilişkisi](gorsel/k1-sek-05.png)

*Şekil 5. Kodun 4. bölümü. Solda: σ = 0,5 piksel gürültüde Sampson²/σ² histogramı ve tek serbestlikli ki-kare yoğunluğu. Sağda: Sampson uzaklığı ile correctMatches'in verdiği kesin geometrik hata; noktalar y = x doğrusunun üstünde.*

![OpenCV left01 ve right01 görüntülerinde satranç tahtası köşeleri ve epipolar doğrular](gorsel/k1-sek-06.png)

*Şekil 6. Kodun 7. bölümü. Bozulması düzeltilmiş left01/right01 çifti. F, stereoCalibrate'in R, t'sinden ve iki K'den kuruldu. Seçilen altı köşenin doğrusu öteki görüntüde aynı köşeden geçiyor. Kameralar yan yana olduğu için doğrular neredeyse yatay; epipol çok uzakta.*

**OpenCV kullanım notları.** `stereoCalibrate` dönüşü: `(rms, K1, d1, K2, d2, R, T, E, F)`; `CALIB_FIX_INTRINSIC` önceden bulunan *K*'leri sabit tutar. `computeCorrespondEpilines(noktalar, hangi_goruntu, F)`: ikinci argüman 1 ise noktalar birinci görüntüdedir ve *Fx* döner; 2 ise *F*ᵀ*x*′ döner. `correctMatches(F, x1, x2)` girdiyi (1, *N*, 2) biçiminde ister. Bu işlevler OpenCV 5.1.0'da denendi; belge bağlantısı 4.x'tir.

### Sık yapılan hatalar

**Hata 1: x ile x′'nün yerini değiştirmek.** Belirti: kısıt artığı büyük; çizilen doğrular noktalardan geçmiyor. Neden: *x*′ᵀ*Fx* = 0'da ikinci görüntünün noktası soldadır. *x*ᵀ*Fx*′ hesaplamak *F*ᵀ kullanmak demektir. Düzeltme: ters yönde *F*ᵀ kullan. `computeCorrespondEpilines`'ta görüntü numarasını (1 ya da 2) doğru ver.

**Hata 2: Lens bozulmasını düzeltmeden F kullanmak.** Belirti: görüntünün kenarlarında noktalar doğrudan birkaç piksel sapıyor. Neden: *F* delikli kamera modelinden türer; bozulmalı görüntüde epipolar "doğru" bir eğridir. Kodun 7. bölümü: düzeltmesiz ortalama 1,213 px (en çok 4,403 px), düzeltmeli 0,171 px. Düzeltme: `undistortPoints(..., P=K)` ile noktaları, `undistort` ile görüntüyü düzelt.

**Hata 3: cv2.sampsonDistance çıktısını piksel sanmak.** Belirti: eşik 1 piksel seçilir ama gerçekte 1 piksel² uygulanır; ya da kare kökü iki kez alınır. Neden: OpenCV işlevi `d_S^2` döndürür (elle örnek: 0,267337; `d_S = 0,517`). Düzeltme: kökünü al ya da eşiğin karesiyle karşılaştır.

**Hata 4: Cebirsel artığı (x′ᵀFx) eşiklemek.** Belirti: aynı eşik bir *F*'de her şeyi kabul eder, öbüründe her şeyi reddeder. Neden: artık *F*'nin ölçeğiyle büyür ve birimi piksel değildir (elle örnekte −220, ama uzaklık 0,78 px). Düzeltme: tek yönlü uzaklık ya da Sampson uzaklığı kullan.

**Hata 5: Saf dönme ya da çok kısa taban çizgisiyle F kestirmek.** Belirti: *F* her denemede başka çıkar; epipol rastgele yerlere atlar. Neden: *t* → 0 iken *F* → 0; eşleşmeler *x*′ ∼ *K*′*RK*⁻¹*x*'e uyar ve `[v]_(×) H` ailesinin hepsi kısıtı sağlar (kodun 6. bölümü: 3 sıfır tekil değer). Düzeltme: önce homografi uydur; homografi yeterliyse *F* kestirme. Kamerayı yalnız döndürerek "stereo" yapma.

**Hata 6: R, t yönünü karıştırmak.** Belirti: *F* kurulur ama kısıt sağlanmaz. Neden: formül *X*′ = *RX* + *t* içindir. Bir kaynak ikinci kameranın konumunu (*C*′) ya da ters dönüşümü verirse *t* yerine *C*′ yazılır. Düzeltme: *t* = −*RC*′ hesapla. `stereoCalibrate`'in *R*, *T*'si birinciden ikinciye dönüşümdür; doğrudan kullanılır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Temel matrisin serbestliği kaçtır?

a) 9: matrisin eleman sayısı

b) 8: ölçek bir serbestlik götürür

c) 7: ölçek ve det *F* = 0 birer serbestlik götürür

d) 5: dönme 3, öteleme yönü 2

**Soru 2.** Birinci görüntüdeki *x* için *l*′ = *Fx* doğrusu ikinci görüntüde hangi noktadan her zaman geçer?

a) *e*′ = *K*′*t*: birinci kamera merkezinin görüntüsü

b) *e* = *KC*′: ikinci kamera merkezinin görüntüsü

c) Ana nokta `(c_x′, c_y′)`

d) *x* ile aynı piksel koordinatı

**Soru 3.** Bir kamera yalnız kendi merkezi çevresinde döndü (*t* = 0). İki kareden ne kestirilmeli?

a) Temel matris; 8 nokta yeterli

b) Esas matris; *K* biliniyorsa

c) Temel matris; ama yalnız RANSAC ile

d) Homografi *K*′*RK*⁻¹; *F* bu durumda sıfırdır ve tek değildir

**Soru 4.** Bir eşleşme için *x*′ᵀ*Fx* = 6, *Fx* = (3, 4, ·), *F*ᵀ*x*′ = (0, 0, ·). Tek yönlü uzaklık *d*(*x*′, *Fx*) ve Sampson uzaklığı nedir?

a) 6 ve 6

b) 1,2 ve 1,2

c) 1,2 ve 0,6

d) 6 ve 1,2

**Soru 5.** Bir eşleşme *x*′ᵀ*Fx* = 0'ı tam sağlıyor. Bu eşleşme kesinlikle doğru mudur?

a) Evet; kısıt yalnız doğru eşleşmede sıfırdır

b) Evet, eğer *F* rütbe 2 ise

c) Hayır; *l*′ üstündeki her nokta kısıtı sağlar, doğru üstündeki yanlış nokta da

d) Hayır; kısıt yalnız kalibre kameralarda anlamlıdır

### Kendin yap

1. **Üçüncü nokta.** Elle örnekte *X*₃ = (−1, 1, 5) al. *x*, *x*′, *l*′ = *Fx* değerlerini hesapla. *x*′ᵀ*l*′ = 0'ı ve *l*′'nün *e*′'den geçtiğini denetle. **Cevap:**  *x* = (100·(−1)/5 + 50; 100/5 + 50) = (30; 70). *RX*₃ = (−0,8 + 3; 1; 0,6 + 4) = (2,2; 1; 4,6); *X*₃′ = (−0,8; 1; 5,6); *x*′ = (−80/5,6 + 50; 100/5,6 + 50) = (35,7143; 67,8571). *l*′ = *Fx* = (−70 + 50; − 30 + 350; 1500 − 17 500 − 5000) = (−20; 320; − 21 000). *x*′ᵀ*l*′ = −714,286 + 21 714,286 − 21 000 = 0. *e*′: −20·(−250) + 320·50 − 21 000 = 5000 + 16 000 − 21 000 = 0. Kodun `izdusum` ve `temel_matris` işlevleriyle doğrula.
2. **Saf öteleme.** *R* = *I*, *K*′ = *K* olsun. *F*'nin ters simetrik olduğunu ve `F ∼ [e]_(×)` yazıldığını göster. İki epipol arasındaki ilişki nedir? Kısıt geometrik olarak ne söyler? **Cevap:**  `F = K^(−T)[t]_(×) K^(−1)`. Özellik 5'i *M* = *K*, *a* = *t* ile uygula: `[Kt]_(×) K = det K·K^(−T)[t]_(×)`. Sağdan *K*⁻¹ ile çarp: `K^(−T)[t]_(×) K^(−1) = [Kt]_(×)/det K`. Demek ki `F ∼ [Kt]_(×)`: ters simetrik. Epipoller: *e*′ = *Kt*; *e* = *KC*′ = −*KR*ᵀ*t* = −*Kt* ∼ *e*′. İki epipol aynı pikseldedir (genişleme odağı, focus of expansion; SZ s. 352). Kısıt `x′^T[e]_(×) x = 0`, yani det[*x*′, *e*, *x*] = 0: *x*, *x*′ ve *e* aynı doğrudadır. Her nokta epipolden çıkan bir doğru boyunca kayar. *F*'nin serbestliği 2'ye iner (*e*'nin konumu).
3. **Sampson ve tek yönlü uzaklık.** Elle örnekte *x* = (50, 50) ve ölçülen *x*′ = (50, 51) olsun. *d*(*x*′, *Fx*) ve `d_S`'yi hesapla. Oran neden 1/√2'ye bu kadar yakın? **Cevap:**  *Fx* = (0; 300; − 15 000). *ε* = 300·51 − 15 000 = 300. *d* = 300/300 = 1. *F*ᵀ*x*′: 1. sütun −51 + 50 = −1; 2. sütun −50 − 250 = −300; 3. sütun 2500 + 17 850 − 5000 = 15 350. Payda: 0 + 300² + 1 + 300² = 180 001. `d_S = 300/√(180 001) = 0,707105`. Kod: `Alıştırma 3: doğruya uzaklık = 1.000000, Sampson = 0.707105`. İki görüntüde gradyanın büyüklüğü neredeyse eşit (300 ve √(300² + 1)); Sampson düzeltmeyi iki görüntüye yarı yarıya böler. Bu durumda her nokta 1/2 piksel oynar ve toplam uzunluk √(2·0,5²) = 1/√2 olur.

**Yazı fikri.** Başlık: "İki kamera, bir doğru: otoparkta eşleşme aramasını 2 milyondan 2 bine indirmek". Üç şekil: (1) epipolar düzlem ve epipoller (Şekil 1), (2) derinlik aralığından epipolar parçaya (Şekil 2), (3) gerçek kare çiftinde epipolar doğrular, bozulma düzeltmeli ve düzeltmesiz (Şekil 6).

## Konu 2: Sekiz nokta algoritması

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0014).** Temel matris hangi kısıtı sağlar? Rütbesi neden 2'dir?

**Soru 2.** Soru 2 (Aşama 1, Ders 0002): ‖*f*‖ = 1 koşuluyla ‖*Af*‖'yi en küçük yapan *f* hangisidir?

**Soru 3 (Ders 0011).** Aykırı olmayan oranı *w*, en küçük örnek boyu *s* ise RANSAC kaç yineleme ister?

### Neden gerekli

Ders 0014'te *F*'yi bilinen *K*, *R*, *t*'den kurduk. Gerçekte bunların hiçbiri elimizde olmayabilir. Elimizde yalnız iki görüntü ve öznitelik eşleşmeleri (Ders 0009, 0010) vardır. *F*'yi bu eşleşmelerden kestirmek gerekir. Sekiz nokta algoritması (eight-point algorithm) bunun en temel yoludur. Şu işlerde kullanılır:

- **Eşleşme süzme.** RANSAC içinde *F* kestirilir; epipolar kısıtı sağlamayan eşleşmeler atılır. Arama 2B'den 1B'ye iner (Ders 0014).
- **Göreli poz.** Kalibre kamerada *E* = *K*′ᵀ*FK* olur; *E*'den *R* ve *t*'nin yönü çıkar (Ders 0016).
- **Kalibrasyonsuz stereo düzeltme.** `stereoRectifyUncalibrated` doğrudan *F* ister (Ders 0018).
- **Hareketten yapı ilk değeri.** İki görüntülü başlangıç *F* ya da *E* ile kurulur (Ders 0023).

Algoritma doğrusaldır ve kapalı biçimlidir. Hızlıdır; yerel en küçük noktaya takılmaz. Zayıf yanları da vardır: gürültüye duyarlıdır, geometrik değil cebirsel hatayı küçültür, düzlem sahnede çöker. Bu ders hepsini sayıyla gösterir.

### Sezgi

*F*'nin 9 bilinmeyeni var. Kısıt *x*′ᵀ*Fx* = 0, *F*'nin elemanlarında *doğrusaldır*: her eleman, iki koordinatın çarpımıyla çarpılıp toplanır. Bir eşleşme bu yüzden 9 bilinmeyenli tek bir doğrusal denklem verir. *F*'nin ölçeği belirsizdir; 9 bilinmeyenden 8'i bağımsızdır. Sekiz eşleşme sekiz denklem verir ve *F*'yi ölçek dışında belirler. Adın kaynağı budur.

Gürültüde sekizden fazla eşleşme kullanılır. Denklemler artık tam sağlanmaz. "En az bozulan" *F* aranır: bu bir en küçük kareler problemidir ve SVD ile çözülür. Çözüm iki düzeltme ister:

- **Rank 2.** Gürültülü çözümün rütbesi genelde 3'tür. Epipolar doğrular tek bir epipolde buluşmaz. En küçük tekil değeri sıfırlarız.
- **Normalleştirme.** Piksel koordinatları 1000 mertebesindedir. Bir satırda *x*′*x* ≈ 10⁶ ile 1 yan yana durur. Denklem kötü ölçeklenir. Önce noktaları merkeze çekip küçültürüz; sonra sonucu geri çeviririz.

Şekil 1 bütün hattı gösterir.

![Normalleştirilmiş sekiz nokta algoritmasının adımları](gorsel/k2-sek-01.png)

*Şekil 1. Normalleştirilmiş sekiz nokta algoritması. Mavi kutular normalleştirme ve en küçük kareler, turuncu kutu rank 2 zorlaması, yeşil kutu geri dönüşümdür. Rank 2 adımı normalleştirilmiş koordinatta yapılır; geri dönüşüm rütbeyi değiştirmez (Bölüm 5).*

### Matematik: adım adım

**Gösterim.** Birinci görüntüdeki nokta *x* = (*x*, *y*, 1)ᵀ, ikincideki eşi *x*′ = (*x*′, *y*′, 1)ᵀ (homojen, piksel). Kısıt Ders 0014'teki gibi *x*′ᵀ*Fx* = 0'dır. SZ aynı kısıtı *x*₁ᵀ*Fx*₀ = 0 diye yazar (SZ (7.28)); bizim *x* SZ'nin *x*₀'ı, *x*′ ise *x*₁'idir. OpenCV de aynı sırayı kullanır: `findFundamentalMat(points1, points2)` *p*₂ᵀ*Fp*₁ = 0 sağlayan *F*'yi döndürür (OCV belgesi). *F*ᵢⱼ, *F*'nin *i*. satır *j*. sütun elemanıdır. *f* ∈ ℝ⁹, *F*'nin satırlarını arka arkaya dizen vektördür: *f* = (*F*₁₁, *F*₁₂, *F*₁₃, *F*₂₁, …, *F*₃₃)ᵀ (NumPy'de `F.ravel()`). `‖·‖_F` Frobenius normudur.

#### 1. Bir eşleşmeden bir doğrusal denklem

![Türetme kartı: 1. Bir eşleşmeden bir doğrusal denklem](gorsel/k2-tur-01.png)

*Türetme kartı: Bir eşleşmeden bir doğrusal denklem (adımlar numaralı).*

#### 2. *Af* = 0 ve neden en az 8 nokta

*N* eşleşmenin satırlarını alt alta koy: *A* ∈ ℝᴺˣ⁹, *i*. satırı *a*ᵢᵀ. Bütün kısıtlar birlikte *Af* = 0 olur.

![Türetme kartı: 2. Af = 0 ve neden en az 8 nokta](gorsel/k2-tur-02.png)

*Türetme kartı: Af = 0 ve neden en az 8 nokta (adımlar numaralı).*

#### 3. SVD ile çözüm

**İddia.** *A* = *U*Σ*V*ᵀ, *σ*₁ ≥ … ≥ *σ*₉ ≥ 0 olsun (*N* ≥ 9; *N* = 8 ise *σ*₉ = 0 alınır). ‖*f*‖ = 1 koşulunda ‖*Af*‖'nin en küçük değeri *σ*₉'dur ve *f* = *v*₉'da (*V*'nin son sütunu) alınır.

![Türetme kartı: 3. SVD ile çözüm](gorsel/k2-tur-03.png)

*Türetme kartı: SVD ile çözüm (adımlar numaralı).*

Kodda: `_, _, Vt = np.linalg.svd(A)`, `f = Vt[-1]`. NumPy *V* değil *V*ᵀ döndürür; *v*₉, `Vt`'nin son *satırıdır*. *A*ᵀ*A*'nın en küçük özvektörü de aynı vektördür. Ama *A*ᵀ*A* koşul sayısının karesini taşır (Aşama 1, Ders 0002, Hata 4). SVD doğrudan *A* üzerinde daha güvenlidir.

#### 4. Rank 2 zorlaması

**Sorun.** Bölüm 3'ün *F̂*'si (*f*'nin 3×3 biçimi) gürültüde rütbe 3'tür. O zaman ne *F̂e* = 0 ne *F̂*ᵀ*e*′ = 0 sağlayan sıfır olmayan vektör vardır: epipol yoktur. İkinci görüntünün epipolar doğruları *l*′ = *F̂x* ortak bir *e*′'de buluşmaz (*e*′ᵀ*l*′ = *e*′ᵀ*F̂x* = 0 her *x* için ancak *F̂*ᵀ*e*′ = 0 ise sağlanır). Elle örnek bunu somut gösterir.

**Düzeltme.** *F̂* = *U* diag(*σ*₁, *σ*₂, *σ*₃) *V*ᵀ olsun. *F*₂ = *U* diag(*σ*₁, *σ*₂, 0) *V*ᵀ al. *F*₂'nin rütbesi 2'dir; sağ sıfır vektörü *v*₃, sol sıfır vektörü *u*₃'tür (SZ (7.30)).

**Teorem.** Rütbesi en çok 2 olan bütün *G* matrisleri içinde `‖F̂ − G‖_F`'yi en küçük yapan *F*₂'dir ve en küçük değer *σ*₃'tür. Bu, Eckart-Young teoreminin (Aşama 1, Ders 0002) özel hâlidir. MML Teorem 4.25 sonucu spektral norm ‖·‖₂ için yazar; Frobenius hâli de doğrudur. Burada tek tekil değer atıldığından iki norm aynı *σ*₃ değerini verir. Kısa ve tam bir ispat vardır; aşağıdaki ispat iki norm için de geçerlidir (adım 3'te `‖Mw‖ ≤ ‖M‖_2 ≤ ‖M‖_F`, adım 1'de ‖*σ*₃*u*₃*v*₃ᵀ‖₂ = *σ*₃).

![Türetme kartı: 4. Rank 2 zorlaması](gorsel/k2-tur-04.png)

*Türetme kartı: Rank 2 zorlaması (adımlar numaralı).*

**Dikkat.** Frobenius normunda en yakın olmak, geometrik olarak en iyi olmak demek değildir. Bu adım *F̂*'nin elemanlarına eşit ağırlık verir. Hangi koordinat sisteminde yapıldığı sonucu değiştirir. Bu yüzden normalleştirilmiş koordinatta yaparız. Geometrik olarak en iyi çözüm altın standarttır (Bölüm 9).

#### 5. Hartley normalleştirmesi

**Dönüşüm.** Birinci görüntünün noktalarının ağırlık merkezi *m* = (1/*N*) Σᵢ(*x*ᵢ, *y*ᵢ), ortalama uzaklığı *d̄* = (1/*N*) Σᵢ ‖(*x*ᵢ, *y*ᵢ) − *m*‖ olsun. Ölçek *s* = √2/*d̄*. Dönüşüm:

![Formül: T = \begin{pmatrix} s & 0 & -s\,m_x \\ 0 & s & -s\,m_y \\ 0 & 0 & 1 \end{pmatrix}, \qquad \hat x_i = T x_i.](gorsel/k2-form-01.png)

*x̂*ᵢ'nin ilk iki koordinatı *s* ((*x*ᵢ, *y*ᵢ) − *m*)'dir. Ağırlık merkezi 0'dır; ortalama uzaklık *sd̄* = √2'dir. √2 seçimi tipik noktayı (±1, ±1)'e, yani 1 koordinatıyla aynı büyüklüğe getirir. İkinci görüntü için ayrı *T*′ kurulur. SZ (7.15)-(7.16) birim varyans biçimini verir (Σᵢ *x̃*ᵢ² + *ỹ*ᵢ² = 2*N*); SZ'nin 3. dipnotu Hartley'nin özgün önerisinin "ortalama uzaklık √2" olduğunu yazar. Müfredat ve OpenCV bu ikincisini kullanır. (SZ (7.16)'nın metninde `s(x_i − μ_y)` görünür; doğrusu `s(y_i − μ_y)`'dir.)

**Geri dönüşümün türetmesi.**

![Türetme kartı: 5. Hartley normalleştirmesi](gorsel/k2-tur-05.png)

*Türetme kartı: Hartley normalleştirmesi (adımlar numaralı).*

**Neden işe yarar: koşul sayısı.** Piksel koordinatında bir satır (*x*′*x*, *x*′*y*, *x*′, *y*′*x*, *y*′*y*, *y*′, *x*, *y*, 1) biçimindedir. *x*, *y* ∼ 10³ ise sütunların ölçeği 10⁶, 10³ ve 1 olur. Bunun koşul sayısına etkisini bir alt sınırla gösterelim. *a*ⱼ, *A*'nın *j*. sütunu olsun. Çözümün duyarlılığını *κ*₈ = *σ*₁/*σ*₈ belirler (aşağıdaki pertürbasyon adımı).

![Türetme kartı: 5. Hartley normalleştirmesi](gorsel/k2-tur-06.png)

*Türetme kartı: Hartley normalleştirmesi (adımlar numaralı).*

**Pertürbasyon: *κ*₈ neden önemli.** *M* = *A*ᵀ*A*, *f* = *v*₉, *Mv*ₖ = *σ*ₖ²*v*ₖ. Gürültü *A*'yı *A* + Δ*A* yapsın; *M* yaklaşık Δ*M* = *A*ᵀΔ*A* + Δ*A*ᵀ*A* değişir. Yeni çözüm *f* + *δf*, *δf* ⊥ *f* (birim norm, birinci mertebe).

![Türetme kartı: 5. Hartley normalleştirmesi](gorsel/k2-tur-07.png)

*Türetme kartı: Hartley normalleştirmesi (adımlar numaralı).*

**İkinci etki: ağırlıklandırma.** Gürültü *A*'nın elemanlarına eşit girmez. *x*′*x* teriminde *x*'teki 1 piksellik hata *x*′ ≈ 10³ ile çarpılır. SZ (s. 349) aynı noktayı vurgular: çarpım terimlerinde gürültü öteki çarpanla büyür, büyük koordinatlı noktalar orantısız etki eder. Normalleştirme bütün terimleri aynı ölçeğe getirir. float64'te *κ*₈ ≈ 10⁵ yuvarlama hatasını yalnız 10⁻¹¹ düzeyine çıkarır; kodda gördüğümüz hata farkının asıl nedeni bu ağırlıklandırmadır (Bölüm 6).

![Hartley normalleştirmesi: piksel noktaları merkeze taşınır ve ortalama uzaklık kök ikiye ölçeklenir](gorsel/k2-sek-02.png)

*Şekil 2. Hartley normalleştirmesi, sekiz noktalı örnek. Solda piksel düzlemi (*y* aşağı doğru), noktalar görüntünün sağ yarısında toplanmış. *m* = (1025; 411,25), *d̄* = 175,10, *s* = √2/*d̄* = 0,008077. Sağda *Tx*: ağırlık merkezi orijinde, ortalama uzaklık tam √2 (turuncu çember). Tek tek noktalar çemberin içinde ya da dışında olabilir; yalnız ortalama √2'dir.*

#### 6. Normalleştirmesiz ve normalleştirmeli çözüm

Kodun 2. ve 3. bölümü iki çözümü aynı veride karşılaştırır. Gürültüsüz veride ikisi de *F*'yi bulur (fark 10⁻¹⁶). Fark yalnız gürültüde ortaya çıkar. Sentetik sahne: *f* = 800 piksel, 1280×720 görüntü, *N* = 50, *σ* = 1 piksel.

![Tablo](gorsel/k2-tab-01.png)

Hata, gürültüsüz 1000 test eşleşmesinde simetrik epipolar uzaklığın RMS değeridir: her noktanın karşı görüntüdeki epipolar doğruya uzaklığı (Ders 0014). Normalleştirme hatayı *σ* = 1'de 2,7 kat, *N* = 200'de 4,1 kat düşürür. Ham çözümde hata *N* ile yavaş azalır (1,11 piksel, *N* = 200); Hartley çözümü 1/√*N*'e yakın iner (0,27 piksel). Ham çözüm sistematik bir ağırlık hatası taşır; daha çok veri bunu gidermez.

#### 7. Yedi nokta algoritması ve kübik denklem

*F*'nin 7 serbestliği var. Yedi eşleşme yeter, ama det *F* = 0 kısıtı doğrusal değildir.

![Türetme kartı: 7. Yedi nokta algoritması ve kübik denklem](gorsel/k2-tur-08.png)

*Türetme kartı: Yedi nokta algoritması ve kübik denklem (adımlar numaralı).*

**RANSAC'a etkisi.** *N* = ln(1 − *p*)/ln(1 − *w*ˢ), *p* = 0,99:

![Tablo](gorsel/k2-tab-02.png)

Yarı yarıya aykırı veride yedi nokta yineleme sayısını yarıya indirir. Bedeli: bazı örnekler üç aday verir, her birinin iç değeri sayılır.

![Yedi nokta kübiği p(alfa) ve üç kökü](gorsel/k2-sek-03.png)

*Şekil 3. Elle örneğin kübiği: *F*₁ = diag(2, −1, 1), *F*₂ = diag(−1, 1, 0), *p*(*α*) = −6*α*³ + 5*α*² − *α*. Eğri yatay ekseni üç kez keser; her kesişim rütbesi 2 olan bir matristir (etiketler). Gerçek yedi nokta örneklerinde de durum budur: 1000 rastgele örneğin 801'inde üç, 199'unda bir gerçel kök çıktı (kod, bölüm 4). Dikey eksen ölçeği okunurluk için büyütüldü (1 birim = 700 piksel).*

#### 8. Sampson uzaklığı ve RANSAC eşiği

RANSAC her eşleşme için bir hata ister. Cebirsel hata *x*′ᵀ*Fx* birimsizdir ve *F*'nin ölçeğine bağlıdır; eşik veremez. Geometrik hata gerekir. Ders 0014'te tanıttığımız Sampson uzaklığını burada türetip eşiğe çeviriyoruz.

![Türetme kartı: 8. Sampson uzaklığı ve RANSAC eşiği](gorsel/k2-tur-09.png)

*Türetme kartı: Sampson uzaklığı ve RANSAC eşiği (adımlar numaralı).*

**RANSAC döngüsü** (Ders 0011; SZ §6.1.4):

1. 8 eşleşmeyi rastgele seç; normalleştirilmiş sekiz nokta ile *F* kestir.
2. Bütün eşleşmelerde `d_S`'yi hesapla; `d_S < 1,96σ` olanları say.
3. Sayı en iyiyi geçerse sakla; *w*'yi güncelle; gereken yineleme sayısını ⌈ln(1 − *p*)/ln(1 − *w*⁸)⌉ ile yeniden hesapla (uyarlamalı yineleme).
4. Döngü bitince en iyi iç değer kümesinin *hepsiyle* normalleştirilmiş sekiz noktayı yeniden çalıştır; iç değerleri son *F* ile yeniden belirle.

![Sampson uzaklığı ile tek görüntü epipolar uzaklığı arasındaki fark](gorsel/k2-sek-04.png)

*Şekil 4. Elle örneğin geometrisi (Bölüm "Elle örnek", adım 5). Düzeltilmiş çiftte kısıt *y*′ = *y*'dir; *x* ve *x*′ kısıta girmez. Ölçüm (*y*, *y*′) = (1, −1). Tek görüntüde düzeltme (turuncu) *y*′'yü 2 birim taşır. Sampson (mavi) iki koordinatı birer birim taşır: uzaklık √2. Kısıt burada doğrusal olduğu için Sampson yaklaşımı kesindir.*

#### 9. Altın standart yöntem

Sekiz nokta cebirsel hatayı küçültür. İstatistik olarak doğru amaç başkadır. Gürültü Gauss ise en çok olabilirlik (maximum likelihood) kestirimi şudur: ölçülen noktalara en yakın, kısıtı *tam* sağlayan noktaları ve *F*'yi bul.

![Formül: \min_{F,\ \hat x_i,\ \hat x'_i}\ \sum_{i=1}^{N} \|x_i - \hat x_i\|^2 + \|x'_i - \hat x'_i\|^2 \quad \text{koşul: } \hat x_i'^\top F \hat x_i = 0,\ \ \mathrm{rank}\,F = 2.](gorsel/k2-form-02.png)

Bu, altın standart (gold standard) yöntemdir. Koşullu biçim zordur. Kısıtı kendiliğinden sağlayan bir parametreleme kullanırız:

![Türetme kartı: 9. Altın standart yöntem](gorsel/k2-tur-10.png)

*Türetme kartı: Altın standart yöntem (adımlar numaralı).*

Altın standart pahalıdır: her LM adımı 12 + 3*N* değişkenli bir sistem çözer. Bu yüzden RANSAC'ın *içinde* değil, sonunda, iç değerlerle bir kez çalıştırılır. Demet ayarı (bundle adjustment, Ders 0022) aynı fikrin çok görüntülü hâlidir.

#### 10. Dejenere yapılandırma: düzlem sahne

**Teorem.** Bütün 3B noktalar bir düzlem üstündeyse ve eşleşmeler tersinir bir homografiyle bağlıysa (*x*′ ∼ *Hx*), *Af* = 0'ın çözüm uzayı en az 3 boyutludur. Sekiz nokta *F*'yi belirleyemez.

![Türetme kartı: 10. Dejenere yapılandırma: düzlem sahne](gorsel/k2-tur-11.png)

*Türetme kartı: Dejenere yapılandırma: düzlem sahne (adımlar numaralı).*

**Uygulamada.** Satranç tahtası, duvar, yer düzlemi gibi sahneler dejeneredir. "Neredeyse düzlem" sahne (geniş bir duvar ve önünde birkaç nesne) kötü koşulludur: *σ*₇, *σ*₈ küçülür. RANSAC'ta tehlike büyüktür: yalnız düzlem noktalarından oluşan bir örnek düzlemdeki bütün eşleşmelerle uyuşan yanlış bir *F* verir ve çok iç değer toplar. Önlem: tekil değerleri izle (*σ*₇/*σ*₁), homografi modeliyle karşılaştır (Ders 0012), sahnede derinlik çeşitliliği sağla. Saf dönme de dejeneredir: *t* = 0, *F* = 0 (Ders 0014).

#### 11. `cv2.findFundamentalMat` yöntem seçenekleri

İmza: `F, mask = cv2.findFundamentalMat(points1, points2, method, ransacReprojThreshold, confidence, maxIters)`. Varsayılanlar: `method=FM_RANSAC`, eşik 3 piksel, güven 0,99 (OCV belgesi; 5.1.0 yardım metni). Dönüş *p*₂ᵀ*Fp*₁ = 0 sağlar. Maske iç değerleri 1 ile işaretler.

![Tablo](gorsel/k2-tab-03.png)

İki pratik not. (1) OpenCV noktaları içeride float32'ye çevirir. Kod bunu ölçtü: float64 girdide kendi sonucumuzla en büyük fark 1,8×10⁻⁴ (en kötü durum *N* = 8); aynı girdiyi önce float32'ye yuvarlayınca fark 6,2×10⁻¹⁰'a iner. Yani algoritma aynıdır; fark girdinin yuvarlanmasından gelir. (2) `FM_RANSAC`'ın eşiği Sampson değil, tek görüntüdeki epipolar uzaklıktır. Sampson eşiğini çevirmek için √2 ile çarp (Bölüm 8, adım 5).

### Elle örnek

Küçük sayılarla her adım. Sonuçlar kodun 1. bölümünde doğrulanır.

**Adım 1: bir eşleşmenin satırı.** *x* = (2, 1), *x*′ = (3, −1). Bölüm 1'deki sıra: (*x*′*x*, *x*′*y*, *x*′, *y*′*x*, *y*′*y*, *y*′, *x*, *y*, 1).

- *x*′*x* = 3·2 = 6, *x*′*y* = 3·1 = 3, *x*′ = 3.
- *y*′*x* = −1·2 = −2, *y*′*y* = −1·1 = −1, *y*′ = −1.
- *x* = 2, *y* = 1, 1.

Satır: *a* = (6, 3, 3, −2, −1, −1, 2, 1, 1). Düzeltilmiş (rectified) bir çiftin temel matrisi *F*D = `[[0, 0, 0], [0, 0, −1], [0, 1, 0]]`'dir: `x′^T F_D x = y − y′`, yani eşleşme aynı satırda olmalıdır. `f_D = (0, 0, 0, 0, 0, −1, 0, 1, 0)`. `a^T f_D = (−1)(−1) + (1)(1) = 2`. Doğrudan: `F_D x = (0, −1, 1)^T`, `x′^T F_D x = 3·0 + (−1)(−1) + 1·1 = 2`. İkisi aynıdır. Sonuç sıfır değil: bu eşleşme `F_D`'ye uymaz (*y* = 1, *y*′ = −1).

**Piksel ölçeği.** *x* = (640, 360), *x*′ = (600, 380) için satır (384 000; 216 000; 600; 243 200; 136 800; 380; 640; 360; 1). En büyük ile en küçük eleman oranı 384 000. Normalleştirmenin nedeni budur.

**Adım 2: Hartley dönüşümü.** Dört nokta: (0, 0), (4, 0), (4, 2), (0, 2).

- Ağırlık merkezi: *m* = ((0 + 4 + 4 + 0)/4, ((0 + 0 + 2 + 2)/4)) = (2, 1).
- Merkeze uzaklıklar: hepsi √(2² + 1²) = √5 = 2,23607. *d̄* = √5.
- Ölçek: *s* = √2/√5 = √(0,4) = 0,63246.
- *T* = `[[0,63246, 0, −1,26491], [0, 0,63246, −0,63246], [0, 0, 1]]`; −*s* *m*ₓ = −1,26491, `−s m_y = −0,63246`.
- Yeni noktalar: (0, 0) ↦ (−1,26491; −0,63246), (4, 0) ↦ (1,26491; −0,63246), (4, 2) ↦ (1,26491; 0,63246), (0, 2) ↦ (−1,26491; 0,63246). Her birinin uzaklığı √(1,6 + 0,4) = √2 = 1,41421.

**Adım 3: rank 2 zorlaması.** Gürültülü bir kestirim: *F̂* = `[[0,2, 0, 0], [0, 0, −1], [0, 1, 0]]` (`F_D`'ye 0,2 eklenmiş).

- **Tekil değerler.** Sütunlar (0,2; 0; 0), (0; 0; 1), (0; −1; 0). Üçü birbirine diktir; normları 0,2, 1, 1. Dik sütunlu bir matrisin tekil değerleri sütun normlarıdır (*F̂*ᵀ*F̂* = diag(0,04; 1; 1)). Sıralı: *σ* = (1, 1, 0,2).
- **Epipol yok.** *F̂* tersinirdir. Üç epipolar doğruya bak: *x* = (0, 0, 1) için *l*′ = *F̂x* = (0, −1, 0), yani *y*′ = 0. *x* = (1, 0, 1) için *l*′ = (0,2; −1; 0), yani *y*′ = 0,2 *x*′. *x* = (0, 1, 1) için *l*′ = (0, −1, 1), yani *y*′ = 1. Birinci ve ikinci doğru (0, 0)'da kesişir. Birinci ve üçüncü paraleldir; sonsuzda kesişir. Ortak bir epipol yoktur.
- **Düzeltme.** *σ*₃ = 0,2'yi sıfırla. *σ*₃'ün sağ ve sol tekil vektörü *e*₁ = (1, 0, 0)'dır. `F_2 = F̂ − 0,2 e_1 e_1^T = F_D`. `‖F̂ − F_2‖_F = 0,2 = σ_3` (Bölüm 4'ün teoremi).
- **Epipol geri geldi.** `F_D (1, 0, 0)^T = 0`: epipol (1, 0, 0), yatay yönde sonsuzdaki noktadır. Bütün epipolar doğrular yataydır. Düzeltilmiş bir çiftten beklenen budur.

**Adım 4: yedi nokta kübiği.** *F*₁ = diag(2, −1, 1), *F*₂ = diag(−1, 1, 0) olsun (iki boyutlu sıfır uzayının iki tabanı gibi).

- *αF*₁ + (1 − *α*)*F*₂'nin köşegeni: 2*α* − (1 − *α*) = 3*α* − 1; −*α* + (1 − *α*) = 1 − 2*α*; *α* + 0 = *α*.
- Köşegen matrisin determinantı köşegen çarpımıdır: *p*(*α*) = (3*α* − 1)(1 − 2*α*)*α*.
- Aç: (3*α* − 1)(1 − 2*α*) = 3*α* − 6*α*² − 1 + 2*α* = −6*α*² + 5*α* − 1. *α* ile çarp: *p*(*α*) = −6*α*³ + 5*α*² − *α*. Katsayılar (*c*₃, *c*₂, *c*₁, *c*₀) = (−6, 5, −1, 0).
- Dört nokta yöntemiyle denetim: *p*(0) = 0, *p*(1) = −6 + 5 − 1 = −2, *p*(−1) = 6 + 5 + 1 = 12, *p*(2) = −48 + 20 − 2 = −30. Vandermonde sistemi bu dört değerden aynı katsayıları verir (kod).
- Kökler: *α* = 0, *α* = 1/3, *α* = 1/2. Üç gerçel kök, üç aday: diag(−1, 1, 0), diag(0; 0,33333; 0,33333), diag(0,5; 0; 0,5). Her birinde bir köşegen eleman sıfırdır: rütbe 2.

**Adım 5: Sampson uzaklığı.** Adım 1'in eşleşmesi ve `F_D`.

- `ε = x′^T F_D x = 2` (Adım 1).
- `F_D x = (0, −1, 1)`: (*Fx*)₁ = 0, (*Fx*)₂ = −1.
- *F*Dᵀ = `[[0, 0, 0], [0, 0, 1], [0, −1, 0]]`, `F_D^T x′ = (0; 0·3 + 0·(−1) + 1·1; 0·3 + (−1)(−1) + 0) = (0, 1, 1)`: (*F*ᵀ*x*′)₁ = 0, (*F*ᵀ*x*′)₂ = 1.
- Payda: 0 + 1 + 0 + 1 = 2. `d_S^2 = 2^2/2 = 2`, `d_S = √2 = 1,41421`.
- Tek görüntü epipolar uzaklığı: *d*′ = |*ε*|/√(0² + (−1)²) = 2. `d′ = √2 d_S`: iki görüntü eşit katkı verir (Şekil 4).

**Adım 6: RANSAC sayıları.** `χ_(1;0,95)^2 = 3,8415`, √(3,8415) = 1,9600. *σ* = 1 piksel için Sampson eşiği 1,96 piksel, epipolar eşik 1,96√2 = 2,77 piksel. Yineleme sayıları Bölüm 7'deki tablodadır: örneğin *s* = 8, *w* = 0,5: ln 0,01/ln(1 − 1/256) = −4,6052/ − 0,0039139 = 1176,6 → 1177.

**Adım 7: sekiz düzeltilmiş eşleşme.** *x*ᵢ: (1, 0), (3, 1), (0, 2), (2, 3), (4, 4), (1, 5), (5, 1), (3, 6). Disparite *d*ᵢ: 1, 2, 1, 3, 2, 1, 4, 2. *x*′ᵢ = *x*ᵢ − (*d*ᵢ, 0), yani *y*′ᵢ = *y*ᵢ. Her satırda `a^T f_D = −y′ + y = 0`: `F_D` bütün denklemleri sağlar. Kod: rank *A* = 8, SVD'nin bulduğu *F* ile `F_D` arasındaki fark 1,2×10⁻¹⁵ (işaret ve ölçek dışında aynı).

### Kod: sıfırdan ve doğrulama

Dosya: `asama-4/kod/0015_sekiz_nokta.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0015_sekiz_nokta.py`. Yalnız CPU, yaklaşık 15 saniye. Tohum sabit (`default_rng(0)`, `cv2.setRNGSeed(0)`); süreler dışında iki çalıştırmanın çıktısı aynıdır. Ortam: Python 3.12, NumPy 2.5.5, SciPy 1.18.1, OpenCV contrib 5.1.0, Matplotlib. Girdi: sentetik iki kamera ve `asama-4/veri/opencv/` altındaki `left01.jpg`, `right01.jpg`, `aloeL.jpg`, `aloeR.jpg`. Bu derste kamera karesi yerine OpenCV örnek görüntüsü kullanılır; dosya yoksa kod indirme adresini yazar.

**Yardımcı fonksiyonlar.**

- `capraz(v)`: `[v]_(×)`. `hom(p)`: (*N*, 2)'yi (*N*, 3) homojene çevirir.
- `satirlar(x1, x2)`: Bölüm 1'in satırları; sütun sırası `F.ravel()` ile aynı. Döngü yok: her sütun iki koordinat dizisinin eleman eleman çarpımıdır.
- `normallestirme(p)`: Hartley *T* (Bölüm 5). `uygula(T, p)`: *Tp*'yi hesaplar ve üçüncü bileşene böler.
- `rank2(F)`: SVD, *σ*₃ ← 0, yeniden kurma (Bölüm 4).
- `birim(F)`: `‖F‖_F = 1` yapar, en büyük mutlak elemanı pozitife çevirir. `fark(F, G)`: `min(‖F − G‖_F, ‖F + G‖_F)`, ikisi birim normlu. *F* ve −*F* aynı geometriyi verir; işaret belirsizliği hata sayılmaz.
- `sekiz_nokta(x1, x2, normalize)`: Şekil 1'in hattı. `normalize=False` ise *T* = *T*′ = *I* (ham piksel).
- `kubik_katsayi(F1, F2)`: *p*(*α*)'yı *α* ∈ {0, 1, −1, 2}'de hesaplar, `np.vander` ile Vandermonde sistemini çözer (Bölüm 7, adım 4). `yedi_nokta`: normalleştirir, son iki sağ tekil vektörü alır, gerçel kökleri (sanal kısmı 10⁻⁸'den küçük) aday *F*'ye çevirir.
- `sampson(F, x1, x2)`: Bölüm 8'in formülü, bütün eşleşmeler için bir kerede. `a @ F.T`'nin her satırı *Fx*ᵢ'dir; `b @ F`'nin her satırı *F*ᵀ*x*′ᵢ'dir.
- `epi_hata(F, x1, x2)`: simetrik epipolar uzaklığın RMS'i. `hata_px(F)` bunu 1000 gürültüsüz test eşleşmesinde hesaplar: *F*'nin doğruluk ölçüsü.
- `sahne(n, duzlem)`: *K* (*f* = 800, merkez (640, 360)), *R* (Rodrigues, (3°, −8°, 2°)), *t* = (−1; 0,1; 0,15). 3B noktalar [−4, 4]×[−2,5; 2,5]×[5, 12] kutusundan; iki görüntüde de içeride ve önde olanlar tutulur. `duzlem=(n, d)` verilirse *Z*, *n*ᵀ*X* = *d*'den çözülür. Gerçek *F* Ders 0014'teki formülle kurulur.
- `ransac_F`: Bölüm 8'in döngüsü; uyarlamalı yineleme, en çok 10 000. `altin_standart`: Bölüm 9; artık fonksiyonu 4*N* uzunlukta, kamera ve noktalar normalleştirilmiş koordinatta, artık pikselde (*T*⁻¹ ile geri çevrilir).

**Bölümler.**

1. Elle örnek: Adım 1-7'nin bütün sayıları.
2. Gürültüsüz sahne: iki yöntem de gerçek *F*'yi bulur mu? *σ* = 1 gürültüde *A*'nın tekil değerleri, *κ*₈ ve Bölüm 5'in alt sınırı.
3. Gürültü deneyi: her ayar için 200 deneme, medyan test hatası. *N* = 50'de *σ* taraması; *σ* = 1'de *N* taraması. Kendi Hartley çözümümüz `cv2.FM_8POINT` ile karşılaştırılır (eşik 10⁻⁶), float64 ve float32'ye yuvarlanmış girdiyle.
4. Yedi nokta: kökler, det *F*, kısıt artığı, `cv2.FM_7POINT` ile eşleme; 1000 örnekte kök sayısı dağılımı.
5. RANSAC: 200 iç (*σ* = 1) + 100 rastgele aykırı. Kesinlik (precision) ve duyarlılık (recall) gerçek etiketlerle ölçülür. OpenCV yöntemlerine epipolar eşik 1,96√2 verilir.
6. Altın standart: RANSAC iç değerleriyle; sonra 30 tekrar (*N* = 100, aykırı yok) ve artığın kuramla karşılaştırması.
7. Dejenere: düzlem sahnede tekil değerler, sıfır uzayı boyutu, `[v]_(×) H` ailesi; gerçek satranç tahtası çifti (`findChessboardCorners` + `cornerSubPix`, Ders 0013).
8. Gerçek çift: SIFT (3000 nokta), oran testi 0,75 (Ders 0009), kendi RANSAC ve `USAC_MAGSAC`; epipoller, *y*′ − *y* dağılımı.

```
"""Ders 0015 — Sekiz nokta algoritması.

Bölümler:
  1. Elle örnek: bir eşleşmenin satırı, Hartley T, rank 2 zorlaması, yedi nokta kübiği, Sampson uzaklığı
  2. Sentetik sahne: gürültüsüz veride 8 nokta F'yi buluyor mu? Koşul sayısı ve alt sınır
  3. Gürültü deneyi: normalleştirmesiz, normalleştirmeli ve cv2.FM_8POINT (sigma ve N taraması)
  4. Yedi nokta algoritması: kübik, üç kök, cv2.FM_7POINT ile karşılaştırma
  5. RANSAC + Sampson eşiği: kendi döngümüz ve cv2.findFundamentalMat yöntemleri
  6. Altın standart: yeniden projeksiyon hatasının Levenberg-Marquardt ile en küçüklenmesi
  7. Dejenere yapılandırma: düzlem sahne (sentetik ve gerçek satranç tahtası)
  8. Gerçek çift: aloeL/R (düzeltilmiş çift), SIFT + RANSAC, yatay epipolar doğrular
Bu derste kamera karesi yerine OpenCV örnek görüntüleri kullanılır (asama-4/veri/opencv).
Yalnız CPU, yaklaşık 15 saniye. Tohum sabit.
"""
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf
KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri" / "opencv"
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=5, suppress=True)
rng = np.random.default_rng(0)             # tohum sabit
cv2.setRNGSeed(0)                          # OpenCV RANSAC örneklemesi de sabit
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"


def veri_yolu(ad):
    """Örnek dosyanın yolunu döndürür; yoksa indirme adresini yazar ve çıkar."""
    yol = VERI / ad
    if not yol.exists():
        print(f"{yol} yok. İndir: {ADRES}{ad}")
        sys.exit(1)
    return yol


# ---------------------------------------------------------------- temel araçlar
def capraz(v):
    """[v]_x: capraz(v) @ w == np.cross(v, w)."""
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def hom(p):
    """(N, 2) -> (N, 3): sona 1 ekle."""
    return np.c_[p, np.ones(len(p))]


def satirlar(x1, x2):
    """A matrisi: her eşleşme bir satır. f = F.ravel() (satır sırası) ile x2^T F x1 = A f."""
    x, y = x1[:, 0], x1[:, 1]
    u, v = x2[:, 0], x2[:, 1]
    one = np.ones(len(x1))
    return np.c_[u * x, u * y, u, v * x, v * y, v, x, y, one]


def normallestirme(p):
    """Hartley: ağırlık merkezi orijine, ortalama uzaklık sqrt(2). 3x3 T döner."""
    m = p.mean(axis=0)
    s = np.sqrt(2) / np.mean(np.linalg.norm(p - m, axis=1))
    return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])


def uygula(T, p):
    """T ile dönüştür ve homojen olmayan koordinata dön."""
    q = (T @ hom(p).T).T
    return q[:, :2] / q[:, 2:]


def rank2(F):
    """En küçük tekil değeri sıfırla: Frobenius normunda en yakın rank 2 matris."""
    U, s, Vt = np.linalg.svd(F)
    return U @ np.diag([s[0], s[1], 0.0]) @ Vt


def birim(F):
    """Ölçek ve işaret belirsizliğini kaldır: ||F||_F = 1, en büyük mutlak eleman pozitif."""
    F = F / np.linalg.norm(F)
    return F * np.sign(F.flat[np.argmax(np.abs(F))])


def fark(F, G):
    """İki F arasındaki uzaklık (ölçek ve işaretten bağımsız)."""
    F, G = F / np.linalg.norm(F), G / np.linalg.norm(G)
    return min(np.linalg.norm(F - G), np.linalg.norm(F + G))


def sekiz_nokta(x1, x2, normalize=True):
    """(Normalleştirilmiş) 8 nokta: x2^T F x1 = 0. N >= 8."""
    if normalize:
        T1, T2 = normallestirme(x1), normallestirme(x2)
        a, b = uygula(T1, x1), uygula(T2, x2)
    else:
        T1 = T2 = np.eye(3)
        a, b = x1, x2
    A = satirlar(a, b)
    _, _, Vt = np.linalg.svd(A)
    Fh = rank2(Vt[-1].reshape(3, 3))        # en küçük tekil değerin sağ tekil vektörü
    return birim(T2.T @ Fh @ T1)            # geri dönüşüm F = T'^T F^ T


def kubik_katsayi(F1, F2):
    """det(a F1 + (1-a) F2) = c3 a^3 + c2 a^2 + c1 a + c0; dört noktada değerlendirip çözer."""
    a = np.array([0.0, 1.0, -1.0, 2.0])
    d = [np.linalg.det(t * F1 + (1 - t) * F2) for t in a]
    V = np.vander(a, 4)                     # sütunlar: a^3, a^2, a, 1
    return np.linalg.solve(V, d)


def yedi_nokta(x1, x2):
    """Yedi nokta: 1 ya da 3 çözüm döner (liste)."""
    T1, T2 = normallestirme(x1), normallestirme(x2)
    A = satirlar(uygula(T1, x1), uygula(T2, x2))      # 7 x 9
    _, _, Vt = np.linalg.svd(A)
    F1, F2 = Vt[-1].reshape(3, 3), Vt[-2].reshape(3, 3)  # sıfır uzayının iki tabanı
    kok = np.roots(kubik_katsayi(F1, F2))
    gercek = kok[np.abs(kok.imag) < 1e-8].real
    return [birim(T2.T @ (t * F1 + (1 - t) * F2) @ T1) for t in gercek]


def sampson(F, x1, x2):
    """Sampson uzaklığı (piksel). x2^T F x1 / sqrt((Fx1)1^2+(Fx1)2^2+(F^T x2)1^2+(F^T x2)2^2)."""
    a, b = hom(x1), hom(x2)
    Fx1 = a @ F.T                            # her satır F x1
    Ftx2 = b @ F                             # her satır F^T x2
    e = np.sum(b * Fx1, axis=1)
    pay = Fx1[:, 0]**2 + Fx1[:, 1]**2 + Ftx2[:, 0]**2 + Ftx2[:, 1]**2
    return np.abs(e) / np.sqrt(pay)


def epi_hata(F, x1, x2):
    """Simetrik epipolar uzaklık RMS (piksel): x2'nin Fx1 doğrusuna, x1'in F^T x2 doğrusuna uzaklığı."""
    a, b = hom(x1), hom(x2)
    Fx1, Ftx2 = a @ F.T, b @ F
    e = np.sum(b * Fx1, axis=1)
    d2 = e / np.hypot(Fx1[:, 0], Fx1[:, 1])
    d1 = e / np.hypot(Ftx2[:, 0], Ftx2[:, 1])
    return np.sqrt(np.mean((d1**2 + d2**2) / 2))


# ---------------------------------------------------------------- sentetik iki kamera
K = np.array([[800.0, 0, 640], [0, 800.0, 360], [0, 0, 1]])
GEN, YUK = 1280, 720
R = cv2.Rodrigues(np.deg2rad(np.array([3.0, -8.0, 2.0])))[0]   # X2 = R X1 + t
t = np.array([-1.0, 0.1, 0.15])
Ki = np.linalg.inv(K)
F_GT = birim(Ki.T @ capraz(t) @ R @ Ki)     # Ders 0014: F = K'^-T [t]x R K^-1


def izdusur(X, P_R, P_t):
    Xc = X @ P_R.T + P_t
    p = Xc @ K.T
    return p[:, :2] / p[:, 2:], Xc[:, 2]


def sahne(n, duzlem=None):
    """Görüntü içinde ve iki kameranın önünde n nokta. duzlem=(n, d): n^T X = d."""
    x1s, x2s = [], []
    while sum(len(a) for a in x1s) < n:
        X = rng.uniform([-4, -2.5, 5], [4, 2.5, 12], size=(4 * n, 3))
        if duzlem is not None:
            nv, d = duzlem                   # Z'yi düzlemden çöz
            X[:, 2] = (d - nv[0] * X[:, 0] - nv[1] * X[:, 1]) / nv[2]
        p1, z1 = izdusur(X, np.eye(3), np.zeros(3))
        p2, z2 = izdusur(X, R, t)
        ic = (z1 > 0) & (z2 > 0) & np.all((p1 >= 0) & (p1 < [GEN, YUK]), 1) \
            & np.all((p2 >= 0) & (p2 < [GEN, YUK]), 1)
        x1s.append(p1[ic])
        x2s.append(p2[ic])
    return np.vstack(x1s)[:n], np.vstack(x2s)[:n]


X1_TEST, X2_TEST = sahne(1000)              # F'yi ölçmek için gürültüsüz test noktaları


def hata_px(F):
    return epi_hata(F, X1_TEST, X2_TEST)


def cv_F(x1, x2, yontem, *arg):
    F, m = cv2.findFundamentalMat(x1.astype(np.float64), x2.astype(np.float64), yontem, *arg)
    return F, (None if m is None else m.ravel().astype(bool))


# ================================================================ 1. Elle örnek
print("=== 1. Elle örnek ===")
xa, xb = np.array([[2.0, 1.0]]), np.array([[3.0, -1.0]])
satir = satirlar(xa, xb)[0]
F_D = np.array([[0.0, 0, 0], [0, 0, -1], [0, 1, 0]])          # düzeltilmiş çiftin F'si
print("satır [x'x x'y x' y'x y'y y' x y 1]:", satir)
print("satır . f =", satir @ F_D.ravel(), "  x'^T F x =", (hom(xb) @ F_D @ hom(xa).T).item())
pk = np.array([[640.0, 360.0]]), np.array([[600.0, 380.0]])
sk = satirlar(*pk)[0]
print("piksel satırı:", sk, " en büyük/en küçük =", sk.max() / sk.min())
P4 = np.array([[0.0, 0], [4, 0], [4, 2], [0, 2]])
T4 = normallestirme(P4)
print("T (4 nokta):\n", T4)
print("normalleştirilmiş noktalar:\n", uygula(T4, P4), " uzaklıklar:", np.linalg.norm(uygula(T4, P4), axis=1))
Fs = np.array([[0.2, 0, 0], [0, 0, -1], [0, 1, 0]])
print("F^ tekil değerleri:", np.linalg.svd(Fs, compute_uv=False))
F2r = rank2(Fs)
print("rank 2 F:\n", F2r, "\n||F^ - F||_F =", np.linalg.norm(Fs - F2r))
print("F'nin sağ sıfır vektörü (epipol e):", np.linalg.svd(F2r)[2][-1])
F1d, F2d = np.diag([2.0, -1, 1]), np.diag([-1.0, 1, 0])
c = kubik_katsayi(F1d, F2d)
print("kübik katsayılar [a^3 a^2 a 1]:", c, " kökler:", np.sort(np.roots(c).real))
for a_ in np.sort(np.roots(c).real):
    print(f"  a = {a_:.6f}: diag = {np.diag(a_ * F1d + (1 - a_) * F2d)}")
print("Sampson d_S =", sampson(F_D, xa, xb)[0], "  epipolar uzaklık (2. görüntü) =",
      abs(satir @ F_D.ravel()) / np.hypot(*(F_D @ hom(xa)[0])[:2]))
w_, p_ = np.array([0.5, 0.7]), 0.99
for s_ in (7, 8):
    print(f"RANSAC yineleme s={s_}:", np.ceil(np.log(1 - p_) / np.log(1 - w_**s_)).astype(int), "(w = 0,5 ve 0,7)")
print("chi2_1 %95 =", chi2.ppf(0.95, 1), " karekök =", np.sqrt(chi2.ppf(0.95, 1)))
# 8 düzeltilmiş eşleşme: y' = y, x' = x - d (d derinliğe göre değişir)
x8 = np.array([[1.0, 0], [3, 1], [0, 2], [2, 3], [4, 4], [1, 5], [5, 1], [3, 6]])
d8 = np.array([1.0, 2, 1, 3, 2, 1, 4, 2])
F8 = sekiz_nokta(x8, x8 - np.c_[d8, np.zeros(8)], normalize=False)
print("8 düzeltilmiş eşleşmeden F:\n", F8, "\nF_D ile fark:", fark(F8, F_D))
print("A'nın rütbesi:", np.linalg.matrix_rank(satirlar(x8, x8 - np.c_[d8, np.zeros(8)])))

# ================================================================ 2. Gürültüsüz sahne ve koşul sayısı
print("\n=== 2. Gürültüsüz sahne, koşul sayısı ===")
print("F_gerçek (birim):\n", F_GT)
x1, x2 = sahne(50)
for ad, nm in (("normalleştirmesiz", False), ("normalleştirmeli", True)):
    F = sekiz_nokta(x1, x2, nm)
    print(f"{ad:18s} fark = {fark(F, F_GT):.2e}  max|x'^T F x| = {np.abs(np.sum(hom(x2) @ F * hom(x1), 1)).max():.2e}"
          f"  test hatası = {hata_px(F):.2e} px")
x1n = x1 + rng.normal(0, 1.0, x1.shape)
x2n = x2 + rng.normal(0, 1.0, x2.shape)
for ad, (a, b) in (("ham piksel", (x1n, x2n)),
                   ("Hartley", (uygula(normallestirme(x1n), x1n), uygula(normallestirme(x2n), x2n)))):
    A = satirlar(a, b)
    s = np.linalg.svd(A, compute_uv=False)
    kol = np.sort(np.linalg.norm(A, axis=0))
    alt = kol[-1] / np.hypot(kol[0], kol[1])
    print(f"{ad:10s} sigma1 = {s[0]:.3e} sigma8 = {s[7]:.3e} sigma9 = {s[8]:.3e} "
          f"kappa = sigma1/sigma8 = {s[0] / s[7]:.3e}  alt sınır = {alt:.3e}")
    print(f"{'':10s} sütun normları (küçükten büyüğe): {kol}")

# ================================================================ 3. Gürültü deneyi
print("\n=== 3. Gürültü deneyi (medyan test hatası, px; 200 deneme) ===")
SIG = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
NS = [8, 12, 20, 50, 100, 200]
DENEME = 200


def deney(n, sig):
    h = np.zeros((DENEME, 3))
    f64 = f32 = 0.0
    for k in range(DENEME):
        a, b = sahne(n)
        a = a + rng.normal(0, sig, a.shape)
        b = b + rng.normal(0, sig, b.shape)
        Fr, Fn = sekiz_nokta(a, b, False), sekiz_nokta(a, b, True)
        Fc, _ = cv_F(a, b, cv2.FM_8POINT)
        h[k] = hata_px(Fr), hata_px(Fn), hata_px(Fc)
        f64 = max(f64, fark(Fn, Fc))
        a32, b32 = a.astype(np.float32).astype(float), b.astype(np.float32).astype(float)
        f32 = max(f32, fark(sekiz_nokta(a32, b32), Fc))    # OpenCV noktaları float32'ye çevirir
    return np.median(h, axis=0), np.array([f64, f32])


t0 = time.perf_counter()
sig_tab, n_tab, en_fark = [], [], np.zeros(2)
print(" sigma  N  | ham       Hartley   cv2.FM_8POINT")
for sig in SIG:
    m, f_ = deney(50, sig)
    sig_tab.append(m)
    en_fark = np.maximum(en_fark, f_)
    print(f" {sig:5.2f} 50  | {m[0]:8.3f}  {m[1]:8.3f}  {m[2]:8.3f}")
for n in NS:
    m, f_ = deney(n, 1.0)
    n_tab.append(m)
    en_fark = np.maximum(en_fark, f_)
    print(f"  1.00 {n:3d} | {m[0]:8.3f}  {m[1]:8.3f}  {m[2]:8.3f}")
sig_tab, n_tab = np.array(sig_tab), np.array(n_tab)
print(f"kendi Hartley ile cv2.FM_8POINT en büyük fark: float64 girdi = {en_fark[0]:.2e}, "
      f"float32'ye yuvarlanmış girdi = {en_fark[1]:.2e} (eşik 1e-6)")
print(f"oran ham/Hartley (sigma=1, N=50) = {sig_tab[3, 0] / sig_tab[3, 1]:.1f}")
print(f"süre: {time.perf_counter() - t0:.1f} s")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for j, (ad, st) in enumerate((("ham piksel", "o-"), ("Hartley", "s-"), ("cv2.FM_8POINT", "x--"))):
    ax[0].loglog(SIG, sig_tab[:, j], st, label=ad)
    ax[1].loglog(NS, n_tab[:, j], st, label=ad)
ax[0].set_xlabel("gürültü σ (piksel)")
ax[0].set_ylabel("medyan epipolar hata (piksel)")
ax[0].set_title("N = 50 eşleşme")
ax[1].set_xlabel("eşleşme sayısı N")
ax[1].set_title("σ = 1 piksel")
for a in ax:
    a.grid(True, which="both", alpha=0.3)
    a.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0015_gurultu_hata.png", dpi=120)
plt.close(fig)

# ================================================================ 4. Yedi nokta
print("\n=== 4. Yedi nokta ===")
a7, b7 = sahne(7)
F7 = yedi_nokta(a7, b7)
print("gerçek kök sayısı:", len(F7))
for i, F in enumerate(F7):
    print(f"  çözüm {i}: det = {np.linalg.det(F):.1e}  max|x'^T F x| = "
          f"{np.abs(np.sum(hom(b7) @ F * hom(a7), 1)).max():.1e}  F_gerçek ile fark = {fark(F, F_GT):.2e}")
Fc7, _ = cv_F(a7, b7, cv2.FM_7POINT)
Fc7 = Fc7.reshape(-1, 3, 3)
print("cv2.FM_7POINT çözüm sayısı:", len(Fc7), " eşleşme farkları:",
      [f"{min(fark(F, G) for G in Fc7):.1e}" for F in F7])
say = np.zeros(4, int)
for _ in range(1000):
    say[len(yedi_nokta(*sahne(7)))] += 1
print("1000 rastgele 7'li örnekte gerçek kök sayısı dağılımı (0,1,2,3):", say)

# ================================================================ 5. RANSAC
print("\n=== 5. RANSAC + Sampson eşiği ===")
SIGMA = 1.0
ESIK = np.sqrt(chi2.ppf(0.95, 1)) * SIGMA             # Sampson eşiği (piksel)


def ransac_F(x1, x2, esik, p=0.99, maks=10000):
    """8 noktalık en küçük örnek, Sampson eşiği, uyarlamalı yineleme sayısı."""
    n = len(x1)
    en_iyi = np.zeros(n, bool)
    gerek, i = maks, 0
    while i < min(gerek, maks):
        i += 1
        o = rng.choice(n, 8, replace=False)
        F = sekiz_nokta(x1[o], x2[o])
        ic = sampson(F, x1, x2) < esik
        if ic.sum() > en_iyi.sum():
            en_iyi = ic
            w = ic.mean()
            gerek = int(np.ceil(np.log(1 - p) / np.log(1 - w**8))) if w < 1 else 1
    F = sekiz_nokta(x1[en_iyi], x2[en_iyi])           # iç değerlerle yeniden kestirim
    ic = sampson(F, x1, x2) < esik                    # son maske
    return F, ic, i


n_ic, n_dis = 200, 100
a, b = sahne(n_ic)
gercek_ic = np.r_[np.ones(n_ic, bool), np.zeros(n_dis, bool)]
x1r = np.vstack([a + rng.normal(0, SIGMA, a.shape), rng.uniform([0, 0], [GEN, YUK], (n_dis, 2))])
x2r = np.vstack([b + rng.normal(0, SIGMA, b.shape), rng.uniform([0, 0], [GEN, YUK], (n_dis, 2))])
print(f"{n_ic} iç + {n_dis} aykırı (w = {n_ic / (n_ic + n_dis):.3f}), sigma = {SIGMA}, "
      f"Sampson eşiği = {ESIK:.3f} px, epipolar eşik = {ESIK * np.sqrt(2):.3f} px")


def rapor(ad, F, m, sure):
    if m is None:
        print(f"{ad:22s} test hatası = {hata_px(F):8.3f} px  ({sure * 1e3:.1f} ms)")
        return
    tp = (m & gercek_ic).sum()
    print(f"{ad:22s} iç = {m.sum():3d}  kesinlik = {tp / max(m.sum(), 1):.3f}  duyarlılık = {tp / n_ic:.3f}"
          f"  test hatası = {hata_px(F):7.3f} px  ({sure * 1e3:.1f} ms)")


t0 = time.perf_counter()
F_hepsi = sekiz_nokta(x1r, x2r)
rapor("8 nokta (hepsi)", F_hepsi, None, time.perf_counter() - t0)
t0 = time.perf_counter()
F_r, ic_r, yin = ransac_F(x1r, x2r, ESIK)
rapor(f"kendi RANSAC ({yin} yin.)", F_r, ic_r, time.perf_counter() - t0)
for ad, yontem, arg in (("cv2.FM_RANSAC", cv2.FM_RANSAC, (ESIK * np.sqrt(2), 0.99)),
                        ("cv2.FM_LMEDS", cv2.FM_LMEDS, (ESIK * np.sqrt(2), 0.99)),
                        ("cv2.USAC_DEFAULT", cv2.USAC_DEFAULT, (ESIK * np.sqrt(2), 0.99)),
                        ("cv2.USAC_ACCURATE", cv2.USAC_ACCURATE, (ESIK * np.sqrt(2), 0.99)),
                        ("cv2.USAC_MAGSAC", cv2.USAC_MAGSAC, (ESIK * np.sqrt(2), 0.99))):
    t0 = time.perf_counter()
    F, m = cv_F(x1r, x2r, yontem, *arg)
    rapor(ad, F, m, time.perf_counter() - t0)
    if ad == "cv2.FM_RANSAC":
        print(f"{'':22s} kendi RANSAC ile F farkı = {fark(F, F_r):.2e}")
dS = sampson(F_r, x1r[gercek_ic], x2r[gercek_ic])
print(f"gerçek iç değerlerde Sampson^2/sigma^2 ortalaması = {np.mean(dS**2) / SIGMA**2:.3f} (kuram ~1), "
      f"eşiği aşan oran = {np.mean(dS > ESIK):.3f} (kuram ~0,05)")

# ================================================================ 6. Altın standart
print("\n=== 6. Altın standart (gold standard) ===")


def altin_standart(F0, x1, x2):
    """P = [I|0], P' = [M|t'], X_i: 4N yeniden projeksiyon artığını LM ile küçült.
    Hesap Hartley koordinatlarında, artık pikselde."""
    T1, T2 = normallestirme(x1), normallestirme(x2)
    T1i, T2i = np.linalg.inv(T1), np.linalg.inv(T2)
    Fn = np.linalg.inv(T2).T @ F0 @ T1i              # F^ = T'^-T F T^-1
    e2 = np.linalg.svd(Fn)[0][:, 2]                  # F^T e' = 0: sol sıfır vektörü
    P2 = np.c_[capraz(e2) @ Fn, e2]                  # P' = [[e']x F | e']
    P1 = np.c_[np.eye(3), np.zeros(3)]
    Xh = cv2.triangulatePoints(P1, P2, uygula(T1, x1).T, uygula(T2, x2).T)   # Ders 0017
    X = (Xh[:3] / Xh[3]).T

    def artik(p):
        P = p[:12].reshape(3, 4)
        Xs = p[12:].reshape(-1, 3)
        q1 = Xs @ T1i.T                              # piksel = T^-1 [I|0] X
        q2 = (np.c_[Xs, np.ones(len(Xs))] @ P.T) @ T2i.T
        return np.r_[(q1[:, :2] / q1[:, 2:] - x1).ravel(), (q2[:, :2] / q2[:, 2:] - x2).ravel()]

    p0 = np.r_[P2.ravel(), X.ravel()]
    r0 = artik(p0)
    sonuc = least_squares(artik, p0, method="lm", x_scale="jac")
    P = sonuc.x[:12].reshape(3, 4)
    F = birim(T2.T @ capraz(P[:, 3]) @ P[:, :3] @ T1)   # F = [t']x M, geri dönüşüm
    return F, r0, sonuc


xi1, xi2 = x1r[ic_r], x2r[ic_r]
t0 = time.perf_counter()
F_gs, r0, sonuc = altin_standart(F_r, xi1, xi2)
Ni = len(xi1)
print(f"iç değer sayısı N = {Ni}, parametre = 12 + 3N = {12 + 3 * Ni}, artık = 4N = {4 * Ni}")
print(f"başlangıç RMS (koordinat başına) = {np.sqrt(np.mean(r0**2)):.4f} px")
print(f"LM sonu   RMS (koordinat başına) = {np.sqrt(np.mean(sonuc.fun**2)):.4f} px "
      f"(kuram sigma*sqrt((N-7)/(4N)) = {SIGMA * np.sqrt((Ni - 7) / (4 * Ni)):.4f}); "
      f"değerlendirme = {sonuc.nfev}, süre = {time.perf_counter() - t0:.2f} s")
print(f"test hatası: 8 nokta (RANSAC iç) = {hata_px(F_r):.4f} px -> altın standart = {hata_px(F_gs):.4f} px")
print(f"altın standart F rütbesi: tekil değerler = {np.linalg.svd(F_gs, compute_uv=False)}")
iyi, top = 0, 30
gs_h, en_h, rms_h = [], [], []
for _ in range(top):                                  # tek örnek şans olmasın: 30 tekrar
    a, b = sahne(100)
    a, b = a + rng.normal(0, SIGMA, a.shape), b + rng.normal(0, SIGMA, b.shape)
    Fe = sekiz_nokta(a, b)
    Fg, _, so = altin_standart(Fe, a, b)
    rms_h.append(np.sqrt(np.mean(so.fun**2)))
    en_h.append(hata_px(Fe))
    gs_h.append(hata_px(Fg))
    iyi += hata_px(Fg) < hata_px(Fe)
print(f"30 tekrar (N=100, sigma=1): medyan test hatası 8 nokta = {np.median(en_h):.4f}, "
      f"altın standart = {np.median(gs_h):.4f}; altın standart daha iyi: {iyi}/{top}")
print(f"30 tekrarda LM sonu RMS medyanı = {np.median(rms_h):.4f} px "
      f"(kuram sqrt(93/400) = {np.sqrt(93 / 400):.4f})")

# ================================================================ 7. Dejenere: düzlem sahne
print("\n=== 7. Dejenere yapılandırma: düzlem sahne ===")
nv, dd = np.array([0.3, -0.2, 1.0]), 8.0              # düzlem: n^T X = d (kamera 1 çerçevesi)
pa, pb = sahne(50, duzlem=(nv, dd))
s = np.linalg.svd(satirlar(uygula(normallestirme(pa), pa), uygula(normallestirme(pb), pb)),
                  compute_uv=False)
print("düzlem, gürültüsüz: sigma_i/sigma_1 =", s / s[0])
print("sıfır sayılan tekil değer (< 1e-10):", int(np.sum(s / s[0] < 1e-10)))
Fp = sekiz_nokta(pa, pb)
print(f"8 nokta: düzlem noktalarında max Sampson = {sampson(Fp, pa, pb).max():.1e} px, "
      f"genel test hatası = {hata_px(Fp):.1f} px, F_gerçek ile fark = {fark(Fp, F_GT):.3f}")
H = K @ (R + np.outer(t, nv) / dd) @ Ki               # x' ~ H x (düzlem homografisi)
for k in range(3):
    v = rng.normal(size=3)
    Fv = capraz(v) @ H
    print(f"  rastgele v{k}: F = [v]x H için max|x'^T F x| / ||F|| = "
          f"{np.abs(np.sum(hom(pb) @ Fv * hom(pa), 1)).max() / np.linalg.norm(Fv):.1e}")
gl = cv2.imread(str(veri_yolu("left01.jpg")), cv2.IMREAD_GRAYSCALE)
gr = cv2.imread(str(veri_yolu("right01.jpg")), cv2.IMREAD_GRAYSCALE)
kr = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
okl, cl = cv2.findChessboardCorners(gl, (9, 6))
okr, cr = cv2.findChessboardCorners(gr, (9, 6))
cl = cv2.cornerSubPix(gl, cl, (11, 11), (-1, -1), kr).reshape(-1, 2).astype(np.float64)
cr = cv2.cornerSubPix(gr, cr, (11, 11), (-1, -1), kr).reshape(-1, 2).astype(np.float64)
s = np.linalg.svd(satirlar(uygula(normallestirme(cl), cl), uygula(normallestirme(cr), cr)),
                  compute_uv=False)
print(f"satranç tahtası left01/right01 ({len(cl)} köşe): sigma_i/sigma_1 =", s / s[0])
s_gen = np.linalg.svd(satirlar(uygula(normallestirme(x1n), x1n), uygula(normallestirme(x2n), x2n)),
                      compute_uv=False)
print("karşılaştırma, genel 3B sahne (sigma=1, N=50): sigma_i/sigma_1 =", s_gen / s_gen[0])
s_plan = s
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ss = np.linalg.svd(satirlar(uygula(normallestirme(pa), pa), uygula(normallestirme(pb), pb)), compute_uv=False)
for ad, v_, st in (("genel 3B sahne, σ=1", s_gen, "o-"), ("düzlem, gürültüsüz", ss, "s-"),
                   ("satranç tahtası (gerçek)", s_plan, "^-")):
    ax.semilogy(np.arange(1, 10), np.maximum(v_ / v_[0], 1e-17), st, label=ad)
ax.set_xlabel("tekil değer sırası i")
ax.set_ylabel(r"$\sigma_i/\sigma_1$")
ax.set_title("Normalleştirilmiş A'nın tekil değerleri")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0015_tekil_degerler.png", dpi=120)
plt.close(fig)

# ================================================================ 8. Gerçek çift: aloe
print("\n=== 8. Gerçek çift: aloeL / aloeR ===")
L = cv2.imread(str(veri_yolu("aloeL.jpg")))
Rr = cv2.imread(str(veri_yolu("aloeR.jpg")))
print("boyut:", L.shape)
sift = cv2.SIFT_create(nfeatures=3000)
kl, dl = sift.detectAndCompute(cv2.cvtColor(L, cv2.COLOR_BGR2GRAY), None)
kr_, dr = sift.detectAndCompute(cv2.cvtColor(Rr, cv2.COLOR_BGR2GRAY), None)
es = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dl, dr, k=2)
iyi_es = [m for m, n in es if m.distance < 0.75 * n.distance]      # Lowe oran testi (Ders 0009)
pl = np.array([kl[m.queryIdx].pt for m in iyi_es], np.float64)
pr = np.array([kr_[m.trainIdx].pt for m in iyi_es], np.float64)
print("SIFT anahtar nokta:", len(kl), len(kr_), " oran testinden geçen eşleşme:", len(pl))
t0 = time.perf_counter()
Fa, ica, yin = ransac_F(pl, pr, ESIK)
sure = time.perf_counter() - t0
Fm, mm = cv_F(pl, pr, cv2.USAC_MAGSAC, ESIK * np.sqrt(2), 0.999)
print(f"kendi RANSAC: iç = {ica.sum()}/{len(pl)}, yineleme = {yin}, süre = {sure * 1e3:.0f} ms")
print(f"cv2.USAC_MAGSAC: iç = {mm.sum()}/{len(pl)}, iki maskenin ortak iç sayısı = {(mm & ica).sum()}")
print("kendi F (birim):\n", Fa)
print(f"iki kestirim arası fark (kendi, MAGSAC) = {fark(Fa, Fm):.4f}")
for ad, F in (("kendi F", Fa), ("MAGSAC F", Fm), ("F_D (y' = y)", F_D)):
    d_ = sampson(F, pl, pr)
    print(f"{ad:13s} Sampson RMS (kendi iç değerler) = {np.sqrt(np.mean(d_[ica]**2)):.3f} px, "
          f"eşik altı eşleşme = {(d_ < ESIK).sum()}")
U_, _, Vt_ = np.linalg.svd(Fa)
e1, e2 = Vt_[-1], U_[:, 2]                          # F e = 0, F^T e' = 0
print(f"epipoller (piksel): e = ({e1[0] / e1[2]:.0f}, {e1[1] / e1[2]:.0f}), "
      f"e' = ({e2[0] / e2[2]:.0f}, {e2[1] / e2[2]:.0f})  görüntü genişliği = {L.shape[1]}")
dy = pr[ica, 1] - pl[ica, 1]
print("iç değerlerde y' - y yüzdelikleri (1, 5, 50, 95, 99):", np.percentile(dy, [1, 5, 50, 95, 99]))
print("iç değerlerde disparite x - x' yüzdelikleri (5, 50, 95):",
      np.percentile(pl[ica, 0] - pr[ica, 0], [5, 50, 95]))
s = np.linalg.svd(satirlar(uygula(normallestirme(pl[ica]), pl[ica]),
                           uygula(normallestirme(pr[ica]), pr[ica])), compute_uv=False)
print("normalleştirilmiş A (iç değerler): sigma_7..9 / sigma_1 =", s[6:] / s[0])

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
ax[0].imshow(cv2.cvtColor(L, cv2.COLOR_BGR2RGB))
ax[1].imshow(cv2.cvtColor(Rr, cv2.COLOR_BGR2RGB))
sec = np.flatnonzero(ica)[np.linspace(0, ica.sum() - 1, 12).astype(int)]
renk = plt.cm.tab20(np.linspace(0, 1, len(sec)))
W = L.shape[1]
for j, k in enumerate(sec):
    ax[0].plot(*pl[k], "o", color=renk[j], ms=6, mec="k")
    a_, b_, c_ = Fa @ np.r_[pl[k], 1]
    ax[1].plot([0, W - 1], [-c_ / b_, -(a_ * (W - 1) + c_) / b_], "-", color=renk[j], lw=1.2)
    ax[1].plot(*pr[k], "o", color=renk[j], ms=6, mec="k")
ax[0].set_title("aloeL: 12 iç değer")
ax[1].set_title("aloeR: epipolar doğrular l' = F x")
for a in ax:
    a.set_axis_off()
fig.tight_layout()
fig.savefig(CIKTI / "0015_aloe_epipolar.png", dpi=100)
plt.close(fig)
print("\nPNG:", "0015_gurultu_hata.png", "0015_tekil_degerler.png", "0015_aloe_epipolar.png")
```

Çıktı (bu makinede; süreler makineye özgüdür):

```
=== 1. Elle örnek ===
satır [x'x x'y x' y'x y'y y' x y 1]: [ 6.  3.  3. -2. -1. -1.  2.  1.  1.]
satır . f = 2.0   x'^T F x = 2.0
piksel satırı: [384000. 216000.    600. 243200. 136800.    380.    640.    360.      1.]  en büyük/en küçük = 384000.0
T (4 nokta):
 [[ 0.63246  0.      -1.26491]
 [ 0.       0.63246 -0.63246]
 [ 0.       0.       1.     ]]
normalleştirilmiş noktalar:
 [[-1.26491 -0.63246]
 [ 1.26491 -0.63246]
 [ 1.26491  0.63246]
 [-1.26491  0.63246]]  uzaklıklar: [1.41421 1.41421 1.41421 1.41421]
F^ tekil değerleri: [1.  1.  0.2]
rank 2 F:
 [[ 0.  0.  0.]
 [ 0.  0. -1.]
 [ 0.  1.  0.]] 
||F^ - F||_F = 0.2
F'nin sağ sıfır vektörü (epipol e): [1. 0. 0.]
kübik katsayılar [a^3 a^2 a 1]: [-6.  5. -1.  0.]  kökler: [0.      0.33333 0.5    ]
  a = 0.000000: diag = [-1.  1.  0.]
  a = 0.333333: diag = [-0.       0.33333  0.33333]
  a = 0.500000: diag = [ 0.5 -0.   0.5]
Sampson d_S = 1.414213562373095   epipolar uzaklık (2. görüntü) = 2.0
RANSAC yineleme s=7: [588  54] (w = 0,5 ve 0,7)
RANSAC yineleme s=8: [1177   78] (w = 0,5 ve 0,7)
chi2_1 %95 = 3.841458820694124  karekök = 1.9599639845400538
8 düzeltilmiş eşleşmeden F:
 [[-0.       0.      -0.     ]
 [ 0.      -0.       0.70711]
 [-0.      -0.70711 -0.     ]] 
F_D ile fark: 1.1896338747237832e-15
A'nın rütbesi: 8

=== 2. Gürültüsüz sahne, koşul sayısı ===
F_gerçek (birim):
 [[ 0.      -0.       0.00125]
 [ 0.       0.       0.00543]
 [-0.00202 -0.0068   0.99996]]
normalleştirmesiz  fark = 2.80e-16  max|x'^T F x| = 6.29e-13  test hatası = 4.44e-11 px
normalleştirmeli   fark = 2.13e-17  max|x'^T F x| = 1.78e-15  test hatası = 1.16e-13 px
ham piksel sigma1 = 3.260e+06 sigma8 = 1.566e+01 sigma9 = 6.179e-02 kappa = sigma1/sigma8 = 2.082e+05  alt sınır = 9.384e+02
           sütun normları (küçükten büyüğe): [      7.07107    2632.25637    2872.82028    3135.20029    4498.97576
 1220245.48859 1318061.74735 1642441.20907 2470144.99927]
Hartley    sigma1 = 1.888e+01 sigma8 = 4.522e-01 sigma9 = 4.088e-02 kappa = sigma1/sigma8 = 4.175e+01  alt sınır = 1.754e+00
           sütun normları (küçükten büyüğe): [ 6.51015  6.6815   7.07107  8.86366  9.04582  9.2261   9.28124 10.06699
 16.36007]

=== 3. Gürültü deneyi (medyan test hatası, px; 200 deneme) ===
 sigma  N  | ham       Hartley   cv2.FM_8POINT
  0.10 50  |    0.144     0.063     0.063
  0.25 50  |    0.346     0.153     0.153
  0.50 50  |    0.750     0.297     0.297
  1.00 50  |    1.612     0.594     0.594
  2.00 50  |    3.925     1.240     1.240
  4.00 50  |    7.936     2.516     2.516
  1.00   8 |   18.692    12.400    12.400
  1.00  12 |    5.505     2.208     2.208
  1.00  20 |    3.189     1.218     1.218
  1.00  50 |    1.649     0.627     0.627
  1.00 100 |    1.306     0.416     0.416
  1.00 200 |    1.109     0.269     0.269
kendi Hartley ile cv2.FM_8POINT en büyük fark: float64 girdi = 1.83e-04, float32'ye yuvarlanmış girdi = 6.20e-10 (eşik 1e-6)
oran ham/Hartley (sigma=1, N=50) = 2.7
süre: 2.8 s

=== 4. Yedi nokta ===
gerçek kök sayısı: 1
  çözüm 0: det = 0.0e+00  max|x'^T F x| = 1.8e-15  F_gerçek ile fark = 4.99e-16
cv2.FM_7POINT çözüm sayısı: 1  eşleşme farkları: ['6.6e-08']
1000 rastgele 7'li örnekte gerçek kök sayısı dağılımı (0,1,2,3): [  0 199   0 801]

=== 5. RANSAC + Sampson eşiği ===
200 iç + 100 aykırı (w = 0.667), sigma = 1.0, Sampson eşiği = 1.960 px, epipolar eşik = 2.772 px
8 nokta (hepsi)        test hatası =   48.653 px  (13.2 ms)
kendi RANSAC (702 yin.) iç = 187  kesinlik = 0.989  duyarlılık = 0.925  test hatası =   0.766 px  (140.7 ms)
cv2.FM_RANSAC          iç = 160  kesinlik = 0.988  duyarlılık = 0.790  test hatası =   2.040 px  (5.6 ms)
                       kendi RANSAC ile F farkı = 1.43e-03
cv2.FM_LMEDS           iç = 204  kesinlik = 0.971  duyarlılık = 0.990  test hatası =   2.504 px  (5.9 ms)
cv2.USAC_DEFAULT       iç = 203  kesinlik = 0.985  duyarlılık = 1.000  test hatası =   0.396 px  (3.4 ms)
cv2.USAC_ACCURATE      iç = 203  kesinlik = 0.985  duyarlılık = 1.000  test hatası =   0.347 px  (2.2 ms)
cv2.USAC_MAGSAC        iç = 203  kesinlik = 0.985  duyarlılık = 1.000  test hatası =   0.419 px  (1.2 ms)
gerçek iç değerlerde Sampson^2/sigma^2 ortalaması = 1.087 (kuram ~1), eşiği aşan oran = 0.075 (kuram ~0,05)

=== 6. Altın standart (gold standard) ===
iç değer sayısı N = 187, parametre = 12 + 3N = 573, artık = 4N = 748
başlangıç RMS (koordinat başına) = 0.4130 px
LM sonu   RMS (koordinat başına) = 0.3833 px (kuram sigma*sqrt((N-7)/(4N)) = 0.4906); değerlendirme = 13, süre = 0.86 s
test hatası: 8 nokta (RANSAC iç) = 0.7659 px -> altın standart = 0.5452 px
altın standart F rütbesi: tekil değerler = [1.      0.00003 0.     ]
30 tekrar (N=100, sigma=1): medyan test hatası 8 nokta = 0.4282, altın standart = 0.3451; altın standart daha iyi: 22/30
30 tekrarda LM sonu RMS medyanı = 0.4779 px (kuram sqrt(93/400) = 0.4822)

=== 7. Dejenere yapılandırma: düzlem sahne ===
düzlem, gürültüsüz: sigma_i/sigma_1 = [1.      0.6847  0.58649 0.38039 0.30924 0.15563 0.      0.      0.     ]
sıfır sayılan tekil değer (< 1e-10): 3
8 nokta: düzlem noktalarında max Sampson = 2.4e-13 px, genel test hatası = 4.7 px, F_gerçek ile fark = 0.012
  rastgele v0: F = [v]x H için max|x'^T F x| / ||F|| = 3.6e-13
  rastgele v1: F = [v]x H için max|x'^T F x| / ||F|| = 4.4e-13
  rastgele v2: F = [v]x H için max|x'^T F x| / ||F|| = 5.8e-13
satranç tahtası left01/right01 (54 köşe): sigma_i/sigma_1 = [1.      0.75913 0.66773 0.5279  0.37425 0.19182 0.00342 0.00175 0.00056]
karşılaştırma, genel 3B sahne (sigma=1, N=50): sigma_i/sigma_1 = [1.      0.7273  0.6559  0.47731 0.33455 0.22327 0.03036 0.02395 0.00217]

=== 8. Gerçek çift: aloeL / aloeR ===
boyut: (1110, 1282, 3)
SIFT anahtar nokta: 3000 3000  oran testinden geçen eşleşme: 782
kendi RANSAC: iç = 565/782, yineleme = 61, süre = 22 ms
cv2.USAC_MAGSAC: iç = 573/782, iki maskenin ortak iç sayısı = 557
kendi F (birim):
 [[ 0.      -0.00002  0.0196 ]
 [ 0.00002 -0.      -0.26086]
 [-0.01962  0.26053  0.92914]]
iki kestirim arası fark (kendi, MAGSAC) = 0.1475
kendi F       Sampson RMS (kendi iç değerler) = 0.275 px, eşik altı eşleşme = 565
MAGSAC F      Sampson RMS (kendi iç değerler) = 0.836 px, eşik altı eşleşme = 566
F_D (y' = y)  Sampson RMS (kendi iç değerler) = 2.550 px, eşik altı eşleşme = 563
epipoller (piksel): e = (13305, 998), e' = (13192, 995)  görüntü genişliği = 1282
iç değerlerde y' - y yüzdelikleri (1, 5, 50, 95, 99): [-3.30322 -0.26786  0.0181   0.28146  2.2431 ]
iç değerlerde disparite x - x' yüzdelikleri (5, 50, 95): [ 46.58425  55.19641 109.09237]
normalleştirilmiş A (iç değerler): sigma_7..9 / sigma_1 = [0.07946 0.02651 0.00037]

PNG: 0015_gurultu_hata.png 0015_tekil_degerler.png 0015_aloe_epipolar.png
```

**Sonuçlar.**

- **1. bölüm:** elle örneğin bütün sayıları birebir çıkar: satır, *T*, *σ* = (1, 1, 0,2), epipol (1, 0, 0), kübik (−6, 5, −1, 0) ve kökleri, `d_S = 1,41421`, yineleme sayıları, sekiz düzeltilmiş eşleşmede `F_D` (fark 1,2×10⁻¹⁵).
- **2. bölüm:** gürültüsüz veride iki yöntem de gerçek *F*'yi 10⁻¹⁶ farkla bulur. Gürültüde *κ*₈: ham 2,08×10⁵, Hartley 41,75. Alt sınır (938 ve 1,754) gerçek değerin altında kalır; sınır doğrudur ama gevşektir. Ham sütun normları 7,07 (birler sütunu, √(50)) ile 2,47×10⁶ arasında; Hartley'de 6,5 ile 16,4 arasında.
- **3. bölüm:** Hartley hatası *σ* ile doğrusal büyür (0,063 → 2,516 px; *σ* 40 kat, hata 40 kat). Ham çözüm her *σ*'da 2,3-3,2 kat kötü. *N* taramasında fark açılır: *N* = 200'de 1,109 ile 0,269. `cv2.FM_8POINT` medyanları bizimkiyle aynı. Tek tek karşılaştırmada float32'ye yuvarlanmış girdiyle en büyük fark 6,2×10⁻¹⁰ (eşik 10⁻⁶ geçildi). float64 girdiyle fark 1,8×10⁻⁴: OpenCV'nin float32 çevirmesi, *N* = 8'in kötü koşullu örneklerinde büyür.
- **4. bölüm:** bu örnekte tek gerçel kök; det *F* = 0, kısıt artığı 10⁻¹⁵, gerçek *F* ile fark 5×10⁻¹⁶. `FM_7POINT` da tek çözüm döndürür; fark 6,6×10⁻⁸ (float32). 1000 örnekte 801 kez üç, 199 kez bir gerçel kök; hiç 0 ya da 2 yok (Bölüm 7, adım 5).
- **5. bölüm:** aykırılarla düz sekiz nokta çöker: 48,7 px hata. Kendi RANSAC'ımız 702 yinelemede durur: en iyi örnek 160 iç değer bulmuştu, *w* = 160/300 = 0,533, ⌈ln 0,01/ln(1 − 0,533⁸)⌉ = 702. İç değerlerle yeniden kestirimden sonra 187 iç değer kalır; kesinlik 0,989, duyarlılık 0,925, hata 0,766 px. Duyarlılığın ≈ 0,95 yerine 0,925 olması beklenir: eşik gürültülü *F*'ye göre uygulanır; gerçek iç değerlerin %7,5'i eşiği aşar, `d_S^2/σ^2`'nin ortalaması 1,087 (kuram ≈ 1). `FM_RANSAC` aynı eşikte daha az iç değer (160) ve daha büyük hata (2,04 px) verir; `FM_LMEDS` 2,50 px. USAC türleri en iyisidir (0,35-0,42 px, duyarlılık 1,000): yerel eniyileme iç değer kümesini büyütür.
- **6. bölüm:** altın standart RANSAC iç değerlerinde hatayı 0,766'dan 0,545 piksele indirir; *F*'nin rütbesi 2 (*σ*₃ = 0). 30 tekrarda medyan hata 0,428 → 0,345; 22/30 denemede daha iyi. Artık denetimi: aykırısız 30 tekrarda LM sonu RMS medyanı 0,4779, kuram √(93/400) = 0,4822. RANSAC iç değerlerinde RMS 0,383, kuramın (0,491) altında: eşik, büyük gürültülü noktaları zaten atmıştır (kesik dağılım).
- **7. bölüm:** düzlem sahnede tam üç tekil değer sıfır (< 10⁻¹⁰): Bölüm 10'un teoremi. Sekiz nokta düzlem noktalarını 10⁻¹³ px artıkla açıklar, ama genel test noktalarında 4,7 px hata verir: yanlış *F*. Rastgele üç *v* için `[v]_(×) H` kısıtı 10⁻¹³ düzeyinde sağlar. Gerçek satranç tahtası çiftinde *σ*₇/*σ*₁ = 0,0034, *σ*₈/*σ*₁ = 0,0018; genel 3B sahnede bunlar 0,030 ve 0,024 (on kat büyük). Gürültü sıfırları örter ama dejenerelik tekil değerlerde açıkça görünür (Şekil 6).
- **8. bölüm:** 782 eşleşmenin 565'i iç değer; 61 yineleme yetti. MAGSAC ile 557 ortak iç değer. Epipoller *x* ≈ 13 300 pikselde: görüntü genişliğinin (1282) on katı uzakta, neredeyse sonsuzda. İç değerlerde *y*′ − *y*'nin medyanı 0,018 px, %5-%95 aralığı ±0,28 px: çift gerçekten düzeltilmiştir. Ama iç değerler arasında epipolar doğru boyunca kaymış 9 yanlış eşleşme var: |*y*′ − *y*| 4,6-49 px, disparite −518 ile 757 px arası (doğru eşleşmelerde 46-109 px). Kendi *F* bunlara uyar (Sampson RMS 0,275 px); kesin `F_D` bu kümede 2,55 px RMS verir. `F_D`'nin RMS'ini bu 9 eşleşme büyütür; atılınca `F_D` 0,26 px verir. Epipolün sonlu çıkması da bunlardan gelir: hafif eğik, yelpaze açan doğrular bu eşleşmeleri iç değer yapar. 9 eşleşme atılıp *F* yeniden kestirilince epipol *x* ≈ 46 600'e kayar (denetim ölçümü; kod çıktısında yok). Disparite 46-109 px ile dardır: sahne derinliği az değişir, *σ*₈/*σ*₁ = 0,027 küçüktür. Bu yüzden iki sağlam yöntemin *F*'leri birbirinden 0,15 farklıdır: veri *F*'yi her yönde eşit sıkı belirlemez.

![Gürültü ve eşleşme sayısına göre epipolar hata: ham piksel, Hartley ve OpenCV](gorsel/k2-sek-05.png)

*Şekil 5. Medyan epipolar test hatası, 200 deneme. Sol: *N* = 50, gürültü *σ* taraması; iki eksen log ölçek, Hartley eğrisinin eğimi 1 (hata ∝ *σ*). Sağ: *σ* = 1, *N* taraması. Hartley (turuncu) ve `cv2.FM_8POINT` (yeşil kesikli) üst üste biner. Ham piksel çözümü (mavi) her yerde kötüdür; *N* arttıkça fark açılır.*

![Normalleştirilmiş A matrisinin tekil değerleri: genel sahne, düzlem ve satranç tahtası](gorsel/k2-sek-06.png)

*Şekil 6. Normalleştirilmiş *A*'nın *σ*ᵢ/*σ*₁ değerleri. Mavi: genel 3B sahne, *σ* = 1, *N* = 50; *σ*₉ gürültüden küçük ama sıfır değil, *σ*₈ ondan açıkça büyük. Turuncu: gürültüsüz düzlem; *σ*₇ = *σ*₈ = *σ*₉ = 0 (çizimde 10⁻¹⁶). Yeşil: gerçek satranç tahtası çifti (left01/right01); köşe gürültüsü sıfırları 10⁻³'e çıkarır, ama *σ*₇, *σ*₈ genel sahnedekinden on kat küçüktür: dejenerelik.*

![aloeL ve aloeR çiftinde 12 iç değer ve sağ görüntüdeki epipolar doğruları](gorsel/k2-sek-07.png)

*Şekil 7. Gerçek çift aloeL/aloeR (OpenCV örneği, düzeltilmiş stereo çift). Solda 12 iç değer, sağda aynı renkte epipolar doğruları *l*′ = *Fx* ve eşleri. Her eş kendi doğrusunun üstündedir. Doğrular neredeyse yataydır; epipol görüntünün çok sağında (*x* ≈ 13 200) olduğundan hafifçe yelpaze açarlar. Epipolün sonlu çıkması iç değerlere karışan 9 yanlış eşleşmeden gelir (Kod, sonuçlar, 8. bölüm).*

### Sık yapılan hatalar

**Hata 1: Nokta sırasını ters vermek.** Belirti: epipolar doğrular eşlerin yanından geçer; `computeCorrespondEpilines` saçma doğrular çizer. Neden: `findFundamentalMat(p1, p2)` *p*₂ᵀ*Fp*₁ = 0 sağlayan *F*'yi verir. Sırayı değiştirirsen *F*ᵀ bulursun. *F* ve *F*ᵀ genelde farklıdır. Düzeltme: birinci görüntünün noktaları hep ilk argüman olsun; ikinci görüntüdeki doğru *l*′ = *Fx*, birincideki *l* = *F*ᵀ*x*′.

**Hata 2: Geri dönüşümü yanlış yazmak.** Belirti: normalleştirmeli sonuç normalleştirmesizden kötü çıkar ya da kısıt hiç sağlanmaz. Neden: *F* = *T*ᵀ*F̂T*′, *F* = *T*′⁻¹*F̂T* gibi yanlış biçimler. Düzeltme: türetmeyi tekrarla: *x̂*′ᵀ*F̂x̂* = *x*′ᵀ*T*′ᵀ*F̂Tx*. İkinci görüntünün *T*′'si solda ve devrik, birincinin *T*'si sağda. Gürültüsüz veride max |*x*′ᵀ*Fx*|'i denetle: 10⁻¹² civarı olmalı.

**Hata 3: Rank 2'yi atlamak ya da f'yi yanlış biçimlendirmek.** Belirti: epipol bulunamaz; `np.linalg.svd(F)`'nin son tekil değeri sıfır değil; Ders 0016'da *E* ayrıştırması kararsız. Neden: SVD çözümü gürültüde rütbe 3'tür. Ayrıca `Vt[:, -1]` (sütun) ya da `reshape(3, 3, order="F")` yazmak, satır sırasıyla kurulan *A* ile uyuşmaz. Düzeltme: `Vt[-1].reshape(3, 3)`; sonra `rank2`. Rank 2 adımını normalleştirilmiş *F̂*'de yap.

**Hata 4: Eşiği yanlış ölçüde vermek.** Belirti: RANSAC iç değerlerin yarısını atar ya da aykırıları alır. Neden: Sampson uzaklığı, tek görüntü epipolar uzaklığı ve bunların kareleri karıştırılır. `d_S < 1,96σ` ile `d_S^2 < 3,84σ^2` aynıdır; `d_S < 3,84σ` değildir. `FM_RANSAC` eşiği epipolar uzaklıktır (`≈ √2 d_S`). Normalleştirilmiş koordinatta piksel eşiği anlamsızdır. Düzeltme: eşiği hep pikselde, hangi uzaklık olduğunu yazarak ver; *σ*'yı iç değerlerin artık dağılımından ölç.

**Hata 5: Düzlem sahneden F kestirmek.** Belirti: RANSAC çok iç değer bulur, artık çok küçüktür; ama sahnenin başka yerinde epipolar doğrular tutmaz, Ders 0016'da poz saçma çıkar. Neden: düzlem noktaları 3 boyutlu bir *F* ailesini sağlar (Bölüm 10). Satranç tahtası ile kalibrasyon yapılır; *F* kestirilmez. Düzeltme: normalleştirilmiş *A*'nın *σ*₇/*σ*₁ ve *σ*₈/*σ*₁ değerlerine bak; homografi modeli de aynı iyi uyuyorsa *F*'ye güvenme; derinliği değişen sahne kullan.

**Hata 6: FM\_7POINT çıktısını tek matris sanmak.** Belirti: `F.shape` (9, 3); `F @ x` boyut hatası verir ya da yanlış sonuç döner. Neden: yedi nokta 1 ya da 3 çözüm verir; OpenCV hepsini alt alta yığar. Düzeltme: `F.reshape(-1, 3, 3)` ile ayır; doğru olanı ek eşleşmelerle seç.

**Hata 7: OpenCV ile bit düzeyinde eşitlik beklemek.** Belirti: kendi sekiz nokta kodun `FM_8POINT` ile 10⁻⁴ farklı çıkar; "hata var" sanılır. Neden: OpenCV noktaları float32'ye çevirir; *N* = 8 gibi kötü koşullu örneklerde bu yuvarlama büyür. Düzeltme: karşılaştırmadan önce girdiyi float32'ye yuvarla (kod, bölüm 3: fark 6,2×10⁻¹⁰); ya da medyan hata gibi istatistikleri karşılaştır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *x* = (1, 2), *x*′ = (3, 4). *f* = (*F*₁₁, *F*₁₂, …, *F*₃₃) sırasıyla *A*'nın satırı hangisidir?

a) (3, 4, 1, 6, 8, 2, 3, 4, 1)

b) (3, 8, 1, 6, 4, 2, 1, 2, 1)

c) (3, 6, 3, 4, 8, 4, 1, 2, 1)

d) (3, 6, 1, 4, 8, 2, 3, 4, 1)

**Soru 2.** Noktalar *x̂* = *Tx*, *x̂*′ = *T*′*x*′ ile normalleştirildi ve *F̂* bulundu. Piksel koordinatındaki *F* nedir?

a) *T*′ᵀ*F̂* *T*

b) *T*ᵀ*F̂* *T*′

c) *T*′⁻¹*F̂* *T*

d) *T*′⁻ᵀ*F̂* *T*⁻¹

**Soru 3.** *F̂*'nin tekil değerleri (5; 2; 0,3). Rütbesi en çok 2 olan matrisler içinde *F̂*'ye Frobenius normunda en yakın olanın uzaklığı nedir?

a) 0,09

b) 0,3

c) 2,3

d) √(4,09) ≈ 2,02

**Soru 4.** Genel konumdaki 7 gürültüsüz eşleşmeyle yedi nokta algoritması kaç aday *F* verebilir?

a) Her zaman tam 1

b) 0, 1, 2 ya da 3

c) Her zaman tam 3

d) 1 ya da 3

**Soru 5.** Öznitelik konum gürültüsü *σ* = 0,5 piksel. İç değerlerin yaklaşık %95'ini tutan Sampson eşiği nedir?

a) 0,98 piksel

b) 1,92 piksel

c) 1,39 piksel

d) 0,5 piksel

### Kendin yap

1. **Yedi nokta kübiği elle.** *F*₁ = diag(1, 1, 1), *F*₂ = diag(−1, 0, 2). *p*(*α*) = det(*αF*₁ + (1 − *α*)*F*₂)'nın katsayılarını önce açarak, sonra *α* ∈ {0, 1, −1, 2} değerlerinden bul. Kökleri ve aday matrisleri yaz. `kubik_katsayi` ile denetle.

**Cevap:**

Köşegen: *α* − (1 − *α*) = 2*α* − 1; *α* + 0 = *α*; *α* + 2(1 − *α*) = 2 − *α*. *p*(*α*) = (2*α* − 1) *α* (2 − *α*). Aç: (2*α* − 1)(2*α* − *α*²) = 4*α*² − 2*α*³ − 2*α* + *α*² = −2*α*³ + 5*α*² − 2*α*. Katsayılar (−2, 5, −2, 0).

Dört nokta: *p*(0) = 0; *p*(1) = 1·1·1 = 1; *p*(−1) = (−3)(−1)(3) = 9; *p*(2) = 3·2·0 = 0. Denetim: −2 + 5 − 2 = 1 ✓; 2 + 5 + 2 = 9 ✓; −16 + 20 − 4 = 0 ✓.

Kökler 0, 1/2, 2. Adaylar: *α* = 0: diag(−1, 0, 2); *α* = 1/2: diag(0; 0,5; 1,5); *α* = 2: diag(3, 2, 0). Her birinde bir sıfır: rütbe 2.

```
c = kubik_katsayi(np.diag([1.0, 1, 1]), np.diag([-1.0, 0, 2]))
print(c, np.sort(np.roots(c).real))   # [-2. 5. -2. 0.] [0. 0.5 2.]
```

1. **En basit dejenere durum: *x*′ = *x*.** *H* = *I* olsun (örneğin saf ötelemede çok uzak noktalar: görüntüde kıpırdamazlar; *x*′ = *x*). `F = [v]_(×)` biçimindeki her matrisin bütün eşleşmeleri sağladığını göster. 20 rastgele nokta için *x*′ = *x* kur; normalleştirilmiş *A*'nın kaç tekil değeri sıfırdır? Neden 3?

**Cevap:**

`x^T[v]_(×) x = x·(v×x) = 0`: *v*×*x*, *x*'e diktir (Bölüm 10, adım 2, *H* = *I*). `v ↦ [v]_(×)` birebir ve doğrusaldır; çözüm uzayı en az 3 boyutludur. Satırlara bak: *x*′ = *x* iken *a* = (*x*², *xy*, *x*, *xy*, *y*², *y*, *x*, *y*, 1). İkinci ve dördüncü sütun, üçüncü ve yedinci sütun, altıncı ve sekizinci sütun eşittir. Üç bağımsız fark vektörü *e*₂ − *e*₄, *e*₃ − *e*₇, *e*₆ − *e*₈ sıfır uzayındadır; bunlar tam olarak `[v]_(×)`'in üç tabanıdır (çarpık simetrik matrisin üç bağımsız elemanı). Kalan altı sütun (*x*², *xy*, *x*, *y*², *y*, 1) genel noktalarda bağımsızdır; rütbe 6.

```
p = rng.uniform(0, 100, (20, 2))
q = uygula(normallestirme(p), p)
print(np.linalg.svd(satirlar(q, q), compute_uv=False))   # son üçü ~1e-16
```

1. **Yedi noktalı RANSAC.** `ransac_F`'yi en küçük örnek 7 olacak biçimde değiştir: her örnekte `yedi_nokta`'nın bütün adaylarını say, en çok iç değerli adayı tut, yineleme formülünde *s* = 7 kullan. Bölüm 5'in verisinde yineleme sayısını ve son hatayı karşılaştır.

**Cevap:**

```
def ransac_F7(x1, x2, esik, p=0.99, maks=10000):
    n = len(x1)
    en_iyi = np.zeros(n, bool)
    gerek, i = maks, 0
    while i < min(gerek, maks):
        i += 1
        o = rng.choice(n, 7, replace=False)
        for F in yedi_nokta(x1[o], x2[o]):          # 1 ya da 3 aday
            ic = sampson(F, x1, x2) < esik
            if ic.sum() > en_iyi.sum():
                en_iyi = ic
                w = ic.mean()
                gerek = int(np.ceil(np.log(1 - p) / np.log(1 - w**7))) if w < 1 else 1
    F = sekiz_nokta(x1[en_iyi], x2[en_iyi])
    return F, sampson(F, x1, x2) < esik, i
```

Beklenen: gerçek oran *w* = 2/3 için *s* = 7 77, *s* = 8 116 yineleme ister (⌈ln 0,01/ln(1 − *w*ˢ)⌉). Döngü *w*'yi önce küçük kestirir; bu yüzden ikisi de bu sayıların üstünde durur (Bölüm 5'te sekiz noktalı döngü 702'de durdu). Gerçek yineleme sayısı rastgele örneklere ve *w* kestiriminin gidişine bağlıdır. Son *F* bütün iç değerlerle yeniden kestirildiği için hata iki yöntemde benzer çıkar. Bir örnek en çok üç aday ürettiği için yineleme başına iş biraz artar; toplamda yine kazanç vardır.

**Medium yazısı fikri.** Başlık: "Sekiz eşleşme, bir SVD: iki fotoğraftan epipolar geometri". Üç şekil: (1) Şekil 2'deki Hartley normalleştirmesi ve "10⁶ ile 1 yan yana" satırı; (2) Şekil 5'teki ham ve normalleştirilmiş hata eğrileri; (3) Şekil 6'daki tekil değerler: düzlem sahnede üç sıfır ve satranç tahtasının neden *F* için kötü bir hedef olduğu.

## Konu 3: Esas matris ve göreli poz

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0014).** Kalibre iki kamerada epipolar kısıt `x̂′^T[t]_(×) R x̂ = 0` hangi geometrik gerçekten gelir?

**Soru 2.** Soru 2 (Ders 0015 ve [Aşama 1, Ders 0002](../../asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html)): Gürültülü bir *F̂*'den rank 2 matris nasıl elde edilir? Neden "en yakın" matristir?

**Soru 3.** Soru 3 ([Ders 0011](0011-ransac-ve-saglam-kestirim.html)): İç değer oranı *w*, örnek boyu *s*, istenen başarı olasılığı *p*. Gereken RANSAC yineleme sayısı nedir? *s* büyüyünce ne olur?

### Neden gerekli

Temel matris *F* iki görüntüyü bağlar ama kameranın hareketini doğrudan vermez. *F* 7 serbestliklidir ve iç parametrelerle hareketi karıştırır. Kameranın iç parametreleri *K* biliniyorsa (Ders 0013'te kalibre ettik) daha güçlü bir nesne elde ederiz: esas matris *E*. *E*'den kameranın dönmesi *R* ve ötelemenin yönü *t* çıkar. Buna göreli poz (relative pose) denir.

- **Görsel odometri.** Tek kameralı bir robot, araç ya da dron ardışık karelerden kendi hareketini kestirir. Her adımın çekirdeği bir *E* kestirimidir.
- **Hareketten yapı (SfM).** COLMAP gibi sistemler iki görüntüyle başlar. Kalibre çiftte *E*'yi ayrıştırır, noktaları üçgenler ve üçgenleme açısına bakar (COLMAP §4.1). Ders 0017 üçgenlemeyi, Ders 0023 bütün hattı anlatır.
- **Sağlamlık.** *E* yalnız 5 serbestliklidir. 5 eşleşme yeter. RANSAC'ta bu, 8 noktaya göre *w* = 0,5'te 8 kat, *w* = 0,3'te 37 kat daha az deneme demektir (Bölüm 10).
- **Tuzaklar.** *E*'den dört farklı (*R*, *t*) çıkar; yalnız biri fizikseldir. Ötelemenin büyüklüğü hiçbir zaman çıkmaz. Kamera az ötelenirse öteleme hatası sessizce dönme hatasına dönüşür. Eşik yanlış birimde verilirse bütün aykırı değerler kabul edilir.

Bu derste kamera videosu yerine bilinen gerçek değerli bir sentetik yörünge ve OpenCV örnek görüntüleri (`left01..14.jpg`, `left_intrinsics.yml`) kullanılır. OpenCV'nin örnek videosu `vtest.avi` sabit kamerayla çekilmiştir: *t* = 0, *E* tanımsızdır; bu yüzden kullanılmaz (kod 7. bölüm bunu ölçer).

### Sezgi

İki fotoğraf düşün. Kamera birinci fotoğraftan ikinciye biraz dönmüş ve biraz kaymış. Her eşleşen nokta çifti bize bir şey söyler: iki ışın uzayda kesişmelidir. Kesişme koşulu, iki ışın ile kameralar arasındaki doğrunun aynı düzlemde durmasıdır (Şekil 1). Bu koşul hareketin bütün bilgisini taşır. Ama bir bilgi eksiktir: sahneyi ve kameralar arası uzaklığı aynı oranda büyütürsen fotoğraflar değişmez. Oyuncak bir şehir maketi ile gerçek şehir, uygun uzaklıktan aynı görünür. Bu yüzden ötelemenin yalnız yönünü buluruz.

![İki kamera, epipolar düzlem, taban çizgisi t ve dönme R](gorsel/k3-sek-01.png)

*Şekil 1. İki kamera ve epipolar düzlem. Kamera 2 kamera 1'e göre *R* kadar dönmüştür; merkezi kamera 1 koordinatlarında *c*′ = −*R*ᵀ*t*'dedir. *t* ise *C*'nin kamera 2 koordinatlarındaki konumudur, yani *C*′'den *C*'ye doğrudur. İki ışın ve taban çizgisi aynı düzlemdedir. Bu koşul *E*'yi tanımlar. Işın boyları *d*, *d*′ derinliklerdir; ikisi de pozitifse nokta iki kameranın da önündedir.*

*E*'yi SVD ile ayrıştırınca dört aday hareket çıkar. Hepsi aynı epipolar kısıtı sağlar. Fark, noktaların nerede kesiştiğindedir. Şekil 2 dört durumu kuşbakışı gösterir. Yalnız birinde nokta iki kameranın da önündedir. Bu denetime kiralite denir.

![Esas matrisin dört çözümü ve kiralite](gorsel/k3-sek-02.png)

*Şekil 2. Dört aday, kuşbakışı. Ok ucu (üçgen) kameranın baktığı yönü gösterir. Kesikli çizgi, ışının kameranın arkasına uzatıldığını gösterir. (B) *t*'nin işareti ters: kesişim iki kameranın arkasına düşer. (C) ve (D) "burgulu çift" (twisted pair): ikinci kamera taban çizgisi çevresinde 180° dönmüştür; nokta bir kameranın önünde, ötekinin arkasındadır. (*HR*, *t*) ile (*HR*, −*t*)'den biri (C)'yi, öteki (D)'yi verir; hangisinin hangisi olduğu 2*αd* + ‖*t*‖'nin işaretine bağlıdır, yani noktaya göre değişir. Bölüm 9 bu işaret desenini ispatlar.*

Son bir sezgi: kamera çok az ötelenirse ne olur? Sola kaymak ile sola dönmek görüntüde hemen hemen aynı akışı üretir: bütün noktalar yana kayar (Şekil 3). Fark yalnız iki yerde görünür. Ötelemede yakın nokta uzak noktadan çok kayar. Dönmede görüntünün kenarı ortasından biraz çok kayar. İkisi de gürültünün altında kalırsa algoritma ötelemeyi dönmeyle açıklar. Bölüm 13 bunu türetir; kodun 6. bölümü ölçer.

![Yana öteleme ve dönmenin ürettiği akış alanı](gorsel/k3-sek-03.png)

*Şekil 3. Normalleştirilmiş görüntüde yatay akış Δ*x*. Solda kamera merkezi sağa kayıyor (*t*ₓ < 0); yakın nokta çok, uzak nokta az kayar. Ortada kamera y ekseni çevresinde dönüyor; akış derinlikten bağımsızdır. İkisi aynı yöne kayar. Sağda kalan fark (şematik) küçüktür. Taban çizgisi küçükse ya da görüş alanı darsa fark gürültüde kaybolur. Formüller Bölüm 13'tedir.*

### Matematik: adım adım

#### 1. Gösterim ve varsayımlar

*X* ∈ ℝ³: bir noktanın kamera 1 koordinatları. *X*′: aynı noktanın kamera 2 koordinatları. Katı cisim hareketi *X*′ = *RX* + *t*, *R* ∈ *SO*(3) (*R*ᵀ*R* = *I*, det *R* = +1). *R*, *t* kamera 1'den kamera 2'ye koordinat değişimidir; kamera 2'nin merkezi kamera 1 koordinatlarında *c*′ = −*R*ᵀ*t*'dir. *x*, *x*′: homojen piksel koordinatları. *x̂* = *K*⁻¹*x*, *x̂*′ = *K*′⁻¹*x*′: normalleştirilmiş homojen koordinatlar (son bileşen 1). *d*, *d*′: derinlikler; *X* = *d* *x̂*, *X*′ = *d*′ *x̂*′. `[a]_(×)`: çapraz çarpım matrisi, `[a]_(×) v = a×v` (SZ (2.32)):

![Formül: [a]_\times = \begin{pmatrix} 0 & -a_3 & a_2 \\ a_3 & 0 & -a_1 \\ -a_2 & a_1 & 0 \end{pmatrix}, \qquad W = \begin{pmatrix} 0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{pmatrix}.](gorsel/k3-form-01.png)

*W*, *z* ekseni çevresinde +90° dönmedir. SZ bu matrise `R_(90°)` der (SZ (7.21)). SZ kameraları 0 ve 1 diye numaralar: SZ'deki *x̂*₀, *x̂*₁ bizim *x̂*, *x̂*′'dir; SZ (7.7) *p*₁ = *Rp*₀ + *t* bizim *X*′ = *RX* + *t*'dir. Varsayımlar: *K*, *K*′ biliniyor; lens bozulması önceden giderilmiş (Ders 0002); sahne katı; *t* ≠ 0. Metinde ondalık ayırıcı virgüldür; kod çıktısında noktadır.

#### 2. Esas matrisin türetmesi: `E = [t]_(×) R`

![Türetme kartı: 2. Esas matrisin türetmesi: E = [t]_(×) R](gorsel/k3-tur-01.png)

*Türetme kartı: Esas matrisin türetmesi: E = [t]\_(×) R (adımlar numaralı).*

Aynı sonuç eş düzlemlilikten de çıkar: *t*, *Rx̂* ve *x̂*′'nin karışık çarpımı `x̂′·(t×Rx̂) = x̂′^T[t]_(×) Rx̂`'tir (SZ (7.12)). *Ex̂* ikinci görüntüdeki epipolar doğrudur; *E*ᵀ*x̂*′ birinci görüntüdekidir (SZ s. 348-349).

#### 3. Temel matrisle bağ: *E* = *K*′ᵀ*FK*

![Türetme kartı: 3. Temel matrisle bağ: E = K′ᵀFK](gorsel/k3-tur-02.png)

*Türetme kartı: Temel matrisle bağ: E = K′ᵀFK (adımlar numaralı).*

Sonuç: kalibre kamerada *F* bilinirse *E* de bilinir. Ama gürültülü *F*'den gelen *E* Bölüm 4'teki yapıyı tam taşımaz. O yüzden pratikte *E* doğrudan normalleştirilmiş koordinatlardan kestirilir ve en yakın esas matrise izdüşürülür.

#### 4. Teorem: *E*'nin tekil değerleri (‖*t*‖, ‖*t*‖, 0)'dır

**Yardımcı özdeşlik.** Her *v* için `[t]_(×)[t]_(×)^T v = ‖t‖^2 v − t (t^T v)`.

![Türetme kartı: 4. Teorem: E'nin tekil değerleri (‖t‖, ‖t‖, 0)'dır](gorsel/k3-tur-03.png)

*Türetme kartı: Teorem: E'nin tekil değerleri (‖t‖, ‖t‖, 0)'dır (adımlar numaralı).*

**İspat.**

![Türetme kartı: 4. Teorem: E'nin tekil değerleri (‖t‖, ‖t‖, 0)'dır](gorsel/k3-tur-04.png)

*Türetme kartı: Teorem: E'nin tekil değerleri (‖t‖, ‖t‖, 0)'dır (adımlar numaralı).*

**Sonuçlar.** (a) det *E* = 0: rank 2'dir; *F* gibi. (b) Sol sıfır vektörü *t*'dir: `t^T E = (t^T[t]_(×))R = −(t×t)^T R = 0`. SZ (7.18) bunu "*t̂*, *U*'nun son sütunu" diye yazar. (c) Kübik kısıt: 2*EE*ᵀ*E* − iz(*EE*ᵀ)*E* = 0. İspat: *E* = *U* diag(*σ*, *σ*, 0)*V*ᵀ ise *EE*ᵀ*E* = *U* diag(*σ*³, *σ*³, 0)*V*ᵀ = *σ*²*E* ve iz(*EE*ᵀ) = 2*σ*². Fark 2*σ*²*E* − 2*σ*²*E* = 0. Bu 9 denklem beş nokta algoritmasının temelidir (Bölüm 10). Kod 2. bölümde üç rastgele (*R*, *t*) için tekil değerler ‖*t*‖, ‖*t*‖, 0 çıkar; kübik kısıtın en büyük artığı 1,3·10⁻¹⁵'tir.

**Karşıt yön.** Tekil değerleri (*σ*, *σ*, 0) olan her matris bir `[t]_(×) R` biçiminde yazılır. Bunu Bölüm 7'de açıkça kurarak gösteriyoruz.

#### 5. Beş serbestlik

**Yol 1: parametre sayımı.** *R*: 3 serbestlik. *t*: 3. *E* yalnız ölçeğe kadar bellidir (*x̂*′ᵀ*Ex̂* = 0 denklemi *E*'yi bir katsayıyla çarpınca değişmez); bu, ‖*t*‖'yi yok eder. Toplam 3 + 3 − 1 = 5.

**Yol 2: kısıt sayımı.** 3×3 matrisin 9 elemanı var; ölçek 1 düşer: 8. Rank 2 (det = 0) 1 düşer: 7. Bu *F*'nin serbestliğidir (Ders 0014). *σ*₁ = *σ*₂ koşulu 2 daha düşer. Neden 2? Rank 2 bir matrisi *U* diag(*σ*₁, *σ*₂, 0)*V*ᵀ diye yaz. *U* ve *V* 3'er serbestlik; *σ*₁: *σ*₂ oranı 1: toplam 7. Eşitlik koşulu oranı sabitler: 1 düşer. Ayrıca *σ*₁ = *σ*₂ olunca *U* ve *V*'yi aynı *z*-dönmesi *Q* ile çarpmak matrisi değiştirmez: (*UQ*) diag(1, 1, 0)(*VQ*)ᵀ = *U* diag(1, 1, 0)*V*ᵀ, çünkü *Q* diag(1,1,0) ile yer değiştirir. Bir serbestlik daha düşer. 7 − 2 = 5. İki yol aynı sayıyı verir.

#### 6. Ölçek belirsizliği: *t*'nin yalnız yönü

![Türetme kartı: 6. Ölçek belirsizliği: t'nin yalnız yönü](gorsel/k3-tur-05.png)

*Türetme kartı: Ölçek belirsizliği: t'nin yalnız yönü (adımlar numaralı).*

SZ s. 350 bunu açıkça söyler: kameralar arası mutlak uzaklık yalnız görüntüden hiçbir zaman bulunamaz; ölçek için yer kontrol noktası gibi dış bilgi gerekir. Ayrıca *E* ve −*E* aynı kısıtı verir: *t*'nin işareti de baştan belirsizdir. İşareti kiralite çözer (Bölüm 9); büyüklüğü hiçbir şey çözmez.

#### 7. Dört çözümün türetmesi

**Kurulum.** *E*'yi ölçekle *σ* = 1 yap ve SVD al: *E* = *U* diag(1, 1, 0)*V*ᵀ, *U*, *V* dikgen. Şimdilik det *U* = det *V* = +1 varsay (Bölüm 8 bunu sağlar). *u*₃: *U*'nun üçüncü sütunu. *e*₃ = (0, 0, 1)ᵀ.

**Üç yardımcı.**

![Türetme kartı: 7. Dört çözümün türetmesi](gorsel/k3-tur-06.png)

*Türetme kartı: Dört çözümün türetmesi (adımlar numaralı).*

**Varlık.**

![Türetme kartı: 7. Dört çözümün türetmesi](gorsel/k3-tur-07.png)

*Türetme kartı: Dört çözümün türetmesi (adımlar numaralı).*

Bu, Bölüm 4'ün karşıt yönünü de kanıtlar: diag(1, 1, 0) yapılı her matris `[t]_(×) R` biçiminde yazılır.

**Teklik.** Başka çözüm yoktur.

![Türetme kartı: 7. Dört çözümün türetmesi](gorsel/k3-tur-08.png)

*Türetme kartı: Dört çözümün türetmesi (adımlar numaralı).*

**Burgulu çift.** İki dönmenin farkı: (*UWV*ᵀ)(*UW*ᵀ*V*ᵀ)ᵀ = *UW* *V*ᵀ*V* *WU*ᵀ = *UW*²*U*ᵀ = *U* diag(−1, −1, 1)*U*ᵀ. Bu, *u*₃ (yani taban çizgisi) çevresinde 180° dönmedir. SZ (7.21)-(7.25) aynı sonucu `R = ±UR_(±90°)^T V^T` diye yazar ve bu çifte "twisted pair" der (SZ s. 351).

#### 8. det *R* = +1 düzeltmesi

SVD yalnız dikgen *U*, *V* garanti eder; determinantları ±1 olabilir. det *U* = −1 ise det(*UWV*ᵀ) = det *U*·det *W*·det *V* = −det *V* ve *R* bir yansıma olabilir.

![Türetme kartı: 8. det R = +1 düzeltmesi](gorsel/k3-tur-09.png)

*Türetme kartı: det R = +1 düzeltmesi (adımlar numaralı).*

Eşdeğer yol: det *R* = −1 çıkarsa *R* → −*R* (SZ s. 351: dört matristen |*R*| = 1 olan ikisi tutulur). Kod 3. bölümde *u*₃ çevrilince SVD hâlâ geçerlidir (artık 3,3·10⁻¹⁶) ama det(*UWV*ᵀ) = −1 olur; `esas_ayristir` bunu düzeltir.

#### 9. Kiralite denetimi

Kiralite (cheirality; SZ'de chirality) koşulu: nokta iki kameranın da önündedir, *d* > 0 ve *d*′ > 0 (SZ s. 351; Hartley 1998). Önce derinlikleri bulalım.

![Türetme kartı: 9. Kiralite denetimi](gorsel/k3-tur-10.png)

*Türetme kartı: Kiralite denetimi (adımlar numaralı).*

**Teorem (işaret deseni).** Doğru çözüm (*R*, *t*)'de *d*, *d*′ > 0 olsun. Taban çizgisi üzerinde olmayan bir nokta için: (*R*, −*t*)'de ikisi de negatiftir; burgulu çiftte (*HR*, ±*t*) işaretler zıttır. (*H*: *t* çevresinde 180° dönme.)

![Türetme kartı: 9. Kiralite denetimi](gorsel/k3-tur-11.png)

*Türetme kartı: Kiralite denetimi (adımlar numaralı).*

Sonuç: gürültüsüz durumda tek nokta dört adaydan birini seçer (SZ s. 351, dipnot 4). Gürültüde bütün iç değerler sayılır; en çok "iki kameranın önünde" nokta bırakan aday seçilir. Sonsuza yakın noktalarda işaret kolay bozulur (SZ dipnot 5). Elle örnekte (Bölüm "Elle örnek") formül *d̃* = −5/7, *d̃*′ = 4/7 verir; kod aynı sayıları basar.

#### 10. Beş nokta algoritmasının fikri ve RANSAC'a etkisi

![Türetme kartı: 10. Beş nokta algoritmasının fikri ve RANSAC'a etkisi](gorsel/k3-tur-12.png)

*Türetme kartı: Beş nokta algoritmasının fikri ve RANSAC'a etkisi (adımlar numaralı).*

Daha az nokta neden önemli? RANSAC yineleme sayısı *N* = ln(1 − *p*)/ln(1 − *w*ˢ)'dir (SZ (6.30); Ders 0011). *p* = 0,99, *w* = 0,5 için:

- *s* = 5: *w*⁵ = 1/32 = 0,03125; ln(1 − 0,03125) = −0,03175; *N* = 4,605/0,03175 = 145,0 ⇒ 146.
- *s* = 7 (SZ (7.19), (7.20): rank kısıtıyla 7 nokta): *w*⁷ = 0,0078125; *N* = 4,605/0,007843 = 587,2 ⇒ 588.
- *s* = 8: *w*⁸ = 0,00390625; *N* = 4,605/0,003914 = 1176,6 ⇒ 1177.

Beş nokta, sekiz noktaya göre 8 kat az örnek ister. *w* = 0,3'te fark 37 katı aşar (1893'e karşı 70188). Her örnek 10'a kadar aday ürettiği için örnek başına puanlama biraz pahalıdır; yine de toplamda kazanç büyüktür (SZ s. 352: az noktalı yöntemler RANSAC'ta aykırı değere daha az duyarlıdır).

#### 11. OpenCV hattı: `findEssentialMat` + `recoverPose`

![Türetme kartı: 11. OpenCV hattı: findEssentialMat + recoverPose](gorsel/k3-tur-13.png)

*Türetme kartı: OpenCV hattı: findEssentialMat + recoverPose (adımlar numaralı).*

Klasik RANSAC'ın döndürdüğü *E*, en iyi en küçük örnekten (5 nokta) gelen modeldir. Bütün iç değerlerle iyileştirme yapılmaz. USAC ailesi (ör. `USAC_MAGSAC`) yerel eniyileme ve son iyileştirme içerir (Ders 0011). Kod 4. bölümde aynı veride RANSAC 1,367°, MAGSAC 0,026° dönme hatası verir.

#### 12. Normalleştirilmiş koordinatta eşik

![Türetme kartı: 12. Normalleştirilmiş koordinatta eşik](gorsel/k3-tur-14.png)

*Türetme kartı: Normalleştirilmiş koordinatta eşik (adımlar numaralı).*

Tuzak: noktaları kendin normalleştirip `K = np.eye(3)` verirsen OpenCV *f* = 1 sanır; eşik doğrudan normalleştirilmiş birimde okunur. `threshold=1.0` bu birimde görüntünün yarı genişliğinden (320/535,9 = 0,60) bile büyüktür. Kod 5. bölümde 300 noktanın 300'ü (90 aykırı değer dahil) iç değer sayılır, öteleme hatası 110° olur. Doğrusu 1/*f* = 0,001866'dır; sonuç piksel eşiğiyle birebir aynıdır (iç değer 183, hata 1,367°).

#### 13. Küçük taban çizgisi: dönme-öteleme karışması

Küçük hareket için hareket alanını (motion field) birinci dereceden türetelim.

![Türetme kartı: 13. Küçük taban çizgisi: dönme-öteleme karışması](gorsel/k3-tur-15.png)

*Türetme kartı: Küçük taban çizgisi: dönme-öteleme karışması (adımlar numaralı).*

Neden 90°? *t*'nin x bileşeni dönmeye kaçınca geriye kalan birim *t* gerçek yöne (x) dik bir yöne oturur. SZ s. 353 saf dönmeyi dejenere durum olarak verir ve önce dönme kestirip artığa bakmayı önerir. Pratik kural: öteleme kaynaklı akış *f* *b*/*Z* gürültünün birkaç katı olmalıdır. Kodda geçiş *b* ≈ 0,056'dadır: 536·0,056/6 ≈ 5 px. Görsel odometri bu yüzden ana kare (keyframe) seçer: yeterli paralaks birikene kadar bekler. COLMAP de başlangıç çiftini üçgenleme açısıyla seçer (COLMAP §4.1).

#### 14. Tek kameralı videoda ardışık kareler

![Türetme kartı: 14. Tek kameralı videoda ardışık kareler](gorsel/k3-tur-16.png)

*Türetme kartı: Tek kameralı videoda ardışık kareler (adımlar numaralı).*

### Elle örnek

Küçük sayılarla bütün zinciri yürütüyoruz. Kod 1. bölüm her ara sonucu basar.

![Türetme kartı: ](gorsel/k3-tur-17.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod: ayrıştırma, kiralite ve göreli poz hattı

Dosya: `asama-4/kod/0016_esas_matris_poz.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0016_esas_matris_poz.py`. Bu makinede 8-27 saniye (makinedeki öteki yüke bağlı), yalnız CPU. Tohumlar sabit (`default_rng(0..4)`); `cv2.setRNGSeed(0)` yalnız güvence içindir: klasik RANSAC ve LMEDS OpenCV'de zaten belirlenimcidir (tohum 0-4 aynı *E*'yi verir). İki çalıştırmanın çıktısı bayt bayt aynıdır. Ortam: Python 3.12.10, NumPy 2.5.5, OpenCV contrib 5.1.0. Girdi: sentetik veri ve `asama-4/veri/opencv/left01..14.jpg`, `left_intrinsics.yml`, `vtest.avi`; dosya yoksa kod indirme adresini yazar. Bu derste kamera videosu yerine sentetik yörünge (7. bölüm) ve OpenCV örnek kare dizisi (8. bölüm) kullanılır. OpenCV'nin örnek videosu `vtest.avi` sabit kamerayla çekilmiştir: *t* = 0, *E* tanımsız (Bölüm 13); 7. bölüm bunu ölçer.

**Yardımcı fonksiyonlar.**

- `capraz(t)`: SZ (2.32)'nin `[t]_(×)` matrisi. `rodrigues(w)`: eksen-açıdan dönme (SZ (2.34)), `cv2.Rodrigues` ile.
- `aci_R(Ra, Rb)`: `R_a R_b^T`'nin dönme açısı, arccos((iz − 1)/2). `aci_t(a, b)`: iki yön arası açı.
- `esas_ayristir(E)`: Bölüm 7-8. SVD; det *U* < 0 ise `U[:, 2] *= -1`, det *V* < 0 ise `Vt[2, :] *= -1`; *R*ₐ = *UWV*ᵀ, `R_b = UW^T V^T`, *t* = ±*u*₃; dört aday listesi.
- `derinlikler(R, t, x1, x2)`: Bölüm 9'un iki formülü, bütün noktalar için vektörel. `np.cross` satır satır çapraz çarpım; `np.sum(a * b, 1)` satır satır iç çarpım.
- `kiralite_sec(E, x1, x2)`: her aday için *d* > 0 ve *d*′ > 0 olan nokta sayısı; en büyüğün indisi.
- `goreli_poz(a1, a2, K, esik, yontem, uzak)`: Bölüm 11'in hattı. `findEssentialMat` (varsayılan `USAC_MAGSAC`, güven 0,999, eşik piksel), sonra `recoverPose`'un `distanceThresh` biçimi (varsayılan 50, kısa biçimle aynı). R, birim t, iç değer maskesi ve kiralite sayımı döner.
- `yineleme_sayisi(p, w, s)`: SZ (6.30), yukarı yuvarlama.
- `sahne`: kamera 1 önünde *x* ∈ [−2, 2], *y* ∈ [−1,5; 1,5], *Z* ∈ [4, 8] düzgün dağılımlı noktalar. `izdus`: *KX*'i bölerek piksel.
- `K`: `left_intrinsics.yml`'deki değerler (*f* = 535,9, 640×480).

**Bölümler.**

1. Elle örnek: `[t]_(×)`, *E*, *EE*ᵀ, tekil değerler, elle *U*, *V*, `R_a, R_b`, nokta, dört adayın derinlikleri, *F* ve *K*′ᵀ*FK*.
2. Özellikler: üç rastgele (*R*, *t*) için tekil değerler, det *E*, kübik kısıtın artığı; sahne ve öteleme *s* = 1, 2, 10 ile büyütülünce aynı görüntü.
3. Ayrıştırma: gürültüsüz 100 nokta; SVD'de *u*₃ çevrilince det(*UWV*ᵀ) = −1; dört adayın determinantı, hatası ve önde sayımı; `decomposeEssentialMat` ve `recoverPose` ile karşılaştırma; `distanceThresh` deneyi; saf dönmede *E* = 0.
4. Beş nokta: 5 noktadan dönen aday sayısı ve her adayın öteki 95 noktadaki artığı; *N* tablosu; 300 nokta, 0,5 px gürültü, %30 aykırı değerle RANSAC, LMEDS, USAC\_MAGSAC.
5. Eşik: piksel (K ile) ve normalleştirilmiş (I ile) eşik; yanlış birim; 3 px ve 0,1 px.
6. Küçük taban çizgisi: x yönünde *b* = 0,0032…1, y çevresinde 2° dönme, iki görüş alanı (*f* = 1600 ve 536), her *b* için 40 deneme; medyan hata ve `δω_y` ile −𝔼[1/*Z*] *δt*ₓ karşılaştırması; `uzak=50` ile sayım.
7. Video: 20 karelik sentetik yörünge, kare başına 3° sağa dönme, değişken adım (0,1-0,6); her ardışık çiftte %10 yanlış eşleşme; göreli poz hatası; gerçek ölçekli ve birim ölçekli zincir. Sonra `vtest.avi`'de kare 0 ile kare 10, 100, 300, 700 arasında ORB eşleşmelerinin piksel kayması.
8. Gerçek dizi: `left01..14`'te satranç tahtası köşeleri, `undistortPoints`, normalleştirilmiş koordinatta *E* (eşik 1/*f*); `solvePnP` pozlarından gerçek göreli poz; homografi iç değer sayısı.

```
"""Ders 0016 — Esas matris ve göreli poz.

Bölümler:
  1. Elle örnek: E = [t]x R, tekil değerler, E'nin SVD'si, W ile dört (R, t), kiralite; E = K'^T F K
  2. Özellikler: (|t|, |t|, 0) tekil değerleri, kübik kısıt, ölçek belirsizliği
  3. NumPy ile E ayrıştırması: det düzeltmesi, dört çözüm, kiralite ile seçim; OpenCV ile karşılaştırma
  4. Beş nokta ve RANSAC: aday sayısı, yineleme sayısı, findEssentialMat + recoverPose (gürültü + aykırı değer)
  5. Eşik: piksel eşiği ve normalleştirilmiş koordinatlarda eşik (1/f)
  6. Küçük taban çizgisi: dönme-öteleme karışması (iki görüş alanı)
  7. Tek kameralı video (sentetik yörünge): ardışık karelerden poz, ölçek belirsizliği;
     vtest.avi denetimi (sabit kamera: t = 0, E tanımsız)
  8. Gerçek kare dizisi (left01..14): düzlem sahne uyarısı
Bu derste kamera videosu yerine sentetik yörünge ve OpenCV örnek görüntüleri kullanılır.
OpenCV örnek videosu vtest.avi sabit kamerayla çekilmiştir; 7. bölüm bunu ölçer.
Yalnız CPU, yaklaşık 20 saniye. Tohum sabit.
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf
KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri" / "opencv"
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
cv2.setRNGSeed(0)                          # güvence için; klasik RANSAC ve LMEDS zaten belirlenimci
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
W = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])   # z çevresinde +90 derece dönme


def baslik(metin):
    print(f"\n=== {metin} ===")


def veri_yolu(ad):
    """Örnek dosyanın yolunu döndürür; yoksa indirme adresini yazar ve çıkar."""
    yol = VERI / ad
    if not yol.exists():
        print(f"{yol} yok. İndir: {ADRES}{ad}")
        sys.exit(1)
    return str(yol)


# ---------------------------------------------------------------- temel araçlar
def capraz(t):
    """[t]x: capraz(t) @ v = t x v (SZ (2.32))."""
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def rodrigues(w):
    """Eksen-açı vektöründen dönme matrisi (SZ (2.34))."""
    return cv2.Rodrigues(np.asarray(w, float).reshape(3, 1))[0]


def aci_R(Ra, Rb):
    """İki dönme arasındaki açı (derece): Ra Rb^T'nin dönme açısı."""
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def aci_t(a, b):
    """İki yön arasındaki açı (derece)."""
    c = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def homojen(x):
    """N x 2 -> N x 3 (son bileşen 1)."""
    return np.c_[x, np.ones(len(x))]


def esas_ayristir(E):
    """E -> dört (R, t) adayı. det(U) ve det(V) +1 yapılır; t = ±u3 (birim)."""
    U, s, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:               # üçüncü sütunu çevir: E değişmez (s3 = 0)
        U[:, 2] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[2, :] *= -1
    Ra, Rb = U @ W @ Vt, U @ W.T @ Vt
    u3 = U[:, 2]
    return [(Ra, u3), (Ra, -u3), (Rb, u3), (Rb, -u3)]


def derinlikler(R, t, x1, x2):
    """d2 x2 = d1 R x1 + t eşitliğinden iki derinlik (x1, x2 homojen, N x 3).
    x2 ile çapraz çarpım d2'yi, R x1 ile çapraz çarpım d1'i yok eder."""
    Rx1 = x1 @ R.T
    a = np.cross(x2, Rx1)                  # d1 (x2 x R x1) = -(x2 x t)
    b = np.cross(x2, t)
    d1 = -np.sum(a * b, 1) / np.sum(a * a, 1)
    c = np.cross(Rx1, x2)                  # d2 (R x1 x x2) = R x1 x t
    e = np.cross(Rx1, t)
    d2 = np.sum(c * e, 1) / np.sum(c * c, 1)
    return d1, d2


def kiralite_sec(E, x1, x2):
    """Dört adaydan iki kameranın önünde en çok nokta bırakanı seçer."""
    adaylar = esas_ayristir(E)
    sayim = []
    for R, t in adaylar:
        d1, d2 = derinlikler(R, t, x1, x2)
        sayim.append(int(np.sum((d1 > 0) & (d2 > 0))))
    k = int(np.argmax(sayim))
    return adaylar[k][0], adaylar[k][1], sayim, k


def goreli_poz(a1, a2, Kx, esik=1.0, yontem=cv2.USAC_MAGSAC, uzak=50.0):
    """findEssentialMat -> recoverPose. a1, a2: piksel (N x 2); esik piksel cinsinden.
    uzak: recoverPose'un distanceThresh'i (|t| = 1 biriminde; varsayılanı 50).
    Dönüş: R, birim t, RANSAC iç değer maskesi, kiraliteyi geçen nokta sayısı."""
    E, mk = cv2.findEssentialMat(a1, a2, Kx, yontem, 0.999, esik)
    E = E[:3]                              # tam 5 noktada çözücünün bütün kökleri alt alta döner; yalnız ilki alınır
    n, R, t, _, _ = cv2.recoverPose(E, a1, a2, Kx, distanceThresh=uzak, mask=mk.copy())
    return R, t.ravel(), mk.ravel().astype(bool), n


def yineleme_sayisi(p, w, s):
    """N = ln(1-p) / ln(1-w^s), yukarı yuvarlanır (Ders 0011; SZ (6.30))."""
    return int(np.ceil(np.log(1 - p) / np.log(1 - w ** s)))


def sahne(rng, n, zmin=4.0, zmax=8.0, gx=2.0, gy=1.5):
    """Kamera 1 koordinatlarında rastgele 3B noktalar."""
    return np.c_[rng.uniform(-gx, gx, n), rng.uniform(-gy, gy, n), rng.uniform(zmin, zmax, n)]


def izdus(K, X):
    """3B noktaları piksele izdüşür (N x 2)."""
    x = X @ K.T
    return x[:, :2] / x[:, 2:]


# K: OpenCV örneği left_intrinsics.yml (640 x 480) ile aynı değerler
K = np.array([[535.9157, 0, 342.2832], [0, 535.9157, 235.5708], [0, 0, 1]])

# =====================================================================
baslik("1. Elle örnek")
c, s = 0.8, 0.6
R0 = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])    # y çevresinde dönme, cos = 0,8
t0 = np.array([1.0, 0, 0])
E0 = capraz(t0) @ R0
print("[t]x =\n", capraz(t0) + 0.0)       # + 0.0: "-0." yazımını önler
print("E = [t]x R =\n", E0)
print("E E^T =\n", E0 @ E0.T)
print("tekil değerler:", np.linalg.svd(E0, compute_uv=False))
U0 = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]])   # [e2 e3 e1]
r2, r3 = E0[1], E0[2]                                # E'nin 2. ve 3. satırı
V0 = np.c_[r2, r3, np.cross(r2, r3)]                 # v3 = r2 x r3
print("elle U =\n", U0, "\nelle V =\n", V0 + 0.0, "\ndet U =", np.linalg.det(U0), " det V =", np.linalg.det(V0))
print("U diag(1,1,0) V^T - E = ", np.abs(U0 @ np.diag([1, 1, 0]) @ V0.T - E0).max())
Ra0, Rb0 = U0 @ W @ V0.T, U0 @ W.T @ V0.T
print("R_a = U W V^T =\n", Ra0, "\nR_b = U W^T V^T =\n", Rb0)
X0 = np.array([0.0, 0, 5])
x1_0 = X0 / X0[2]
X0b = R0 @ X0 + t0
x2_0 = X0b / X0b[2]
print("X =", X0, " x =", x1_0, " X' = R X + t =", X0b, " x' =", x2_0)
print("x'^T E x =", x2_0 @ E0 @ x1_0)
for ad, (R, t) in zip(["(R_a, +u3)", "(R_a, -u3)", "(R_b, +u3)", "(R_b, -u3)"],
                      [(Ra0, U0[:, 2]), (Ra0, -U0[:, 2]), (Rb0, U0[:, 2]), (Rb0, -U0[:, 2])]):
    d1, d2 = derinlikler(R, t, x1_0[None], x2_0[None])
    print(f"  {ad}: d = {d1[0]: .4f}, d' = {d2[0]: .4f}")
Kk = np.array([[2.0, 0, 1], [0, 2, 1], [0, 0, 1]])
F0 = np.linalg.inv(Kk).T @ E0 @ np.linalg.inv(Kk)
p1, p2 = Kk @ x1_0, Kk @ x2_0
print("K =\n", Kk, "\nF = K'^-T E K^-1 =\n", F0)
print("piksel: x =", p1, " x' =", p2, " x'^T F x =", p2 @ F0 @ p1)
print("K'^T F K - E =", np.abs(Kk.T @ F0 @ Kk - E0).max())

# =====================================================================
baslik("2. Özellikler: tekil değerler, kübik kısıt, ölçek")
rng = np.random.default_rng(0)
for i in range(3):
    R = rodrigues(rng.normal(size=3))
    t = rng.normal(size=3) * rng.uniform(0.5, 3)
    E = capraz(t) @ R
    sv = np.linalg.svd(E, compute_uv=False)
    kub = 2 * E @ E.T @ E - np.trace(E @ E.T) * E
    print(f"|t| = {np.linalg.norm(t):.4f}  tekil = {sv}  det E = {np.linalg.det(E):.1e}  "
          f"max|2EE^TE - iz(EE^T)E| = {np.abs(kub).max():.1e}")
X = sahne(rng, 8)
R = rodrigues([0.05, -0.2, 0.03])
t = np.array([-1.0, 0.1, 0.2])
for k in [1.0, 2.0, 10.0]:                 # sahne ve öteleme aynı oranda büyür
    Xk, tk = k * X, k * t
    x1 = Xk[:, :2] / Xk[:, 2:]
    X2 = Xk @ R.T + tk
    x2 = X2[:, :2] / X2[:, 2:]
    print(f"ölçek {k:4.1f}: x1[0] = {x1[0]}, x2[0] = {x2[0]}")
print("sonuç: görüntüler ölçekten bağımsız; t yalnız yönüyle bulunur (5 serbestlik = 3 + 3 - 1)")

# =====================================================================
baslik("3. NumPy ile ayrıştırma ve kiralite (sentetik, 100 nokta, gürültüsüz)")
rng = np.random.default_rng(1)
Xg = sahne(rng, 100)
Rg = rodrigues([0.1, -0.25, 0.05])
cg = np.array([1.2, -0.2, 0.4])            # kamera 2 merkezi (kamera 1 koordinatında)
tg = -Rg @ cg                              # X2 = R X1 + t
x1 = homojen(Xg[:, :2] / Xg[:, 2:])
X2 = Xg @ Rg.T + tg
x2 = homojen(X2[:, :2] / X2[:, 2:])
Eg = capraz(tg / np.linalg.norm(tg)) @ Rg
print("gerçek t yönü:", tg / np.linalg.norm(tg))
print("max |x2^T E x1| =", np.abs(np.sum(x2 * (x1 @ Eg.T), 1)).max())
# det düzeltmesi: u3 -> -u3 ile SVD hâlâ geçerli, ama U W V^T yansıma olur
U, s, Vt = np.linalg.svd(-Eg)
U2 = U.copy()
U2[:, 2] *= -1
print(f"SVD(-E): det U = {np.linalg.det(U):+.0f}, det V = {np.linalg.det(Vt):+.0f}; u3 çevrilince "
      f"det U = {np.linalg.det(U2):+.0f}, max|U diag(s) V^T + E| = {np.abs(U2 @ np.diag(s) @ Vt + Eg).max():.1e}, "
      f"det(U W V^T) = {np.linalg.det(U2 @ W @ Vt):+.0f}")
Rs, ts, sayim, k = kiralite_sec(-Eg, x1, x2)
for j, (R, t) in enumerate(esas_ayristir(-Eg)):
    print(f"  aday {j}: det R = {np.linalg.det(R):+.4f}, t = {t}, R hatası = {aci_R(R, Rg):7.2f} der, "
          f"t hatası = {aci_t(t, tg):6.2f} der, önde = {sayim[j]}/100")
print(f"seçilen aday {k}: R hatası {aci_R(Rs, Rg):.2e} der, t hatası {aci_t(ts, tg):.2e} der")
R1c, R2c, tc = cv2.decomposeEssentialMat(-Eg)
print("cv2.decomposeEssentialMat R1, R2 bizim adaylarla aynı mı:",
      min(aci_R(R1c, Rs), aci_R(R2c, Rs)) < 1e-6, "| t =", tc.ravel())
n_cv, Rcv, tcv, _ = cv2.recoverPose(-Eg, x1[:, :2], x2[:, :2], np.eye(3))
print(f"cv2.recoverPose: önde {n_cv}, R farkı {aci_R(Rcv, Rs):.2e} der, t = {tcv.ravel()}")
# recoverPose'un uzaklık sınırı: küçük taban çizgisinde bütün noktalar "uzak" sayılır
tk_ = np.array([-0.01, 0, 0])                         # taban çizgisi 0,01; derinlik 4-8
x2k = homojen((Xg + tk_)[:, :2] / (Xg + tk_)[:, 2:])
Ek = capraz(tk_ / 0.01)
for d in [50.0, 1e3]:
    n_k, _, t_k, _, _ = cv2.recoverPose(Ek, x1[:, :2], x2k[:, :2], np.eye(3), distanceThresh=d)
    print(f"taban 0.01, distanceThresh = {d:6.0f}: önde sayılan {n_k:3d}/100, t = {t_k.ravel()}")
# Saf dönme: t = 0 iken E = 0
print("saf dönme (t = 0): E = [0]x R, max|E| =", np.abs(capraz(np.zeros(3)) @ Rg).max())

# =====================================================================
baslik("4. Beş nokta ve RANSAC")
xb1, xb2 = x1[:5, :2], x2[:5, :2]
Ec, _ = cv2.findEssentialMat(xb1, xb2, np.eye(3), cv2.RANSAC, 0.999, 1e-3)
adaylar = Ec.reshape(-1, 3, 3)
print(f"5 noktadan {len(adaylar)} aday E (en çok 10)")
for j, Ea in enumerate(adaylar):
    r = np.abs(np.sum(x2 * (x1 @ Ea.T), 1))
    Ra, ta, sy, _ = kiralite_sec(Ea, x1, x2)
    print(f"  aday {j}: 5 noktada max|x2^T E x1| = {r[:5].max():.1e}, öteki 95 noktada medyan = "
          f"{np.median(r[5:]):.1e}, R hatası = {aci_R(Ra, Rg):6.2f} der")
for w in [0.9, 0.7, 0.5, 0.3]:
    print(f"p = 0.99, w = {w}: N(s=5) = {yineleme_sayisi(0.99, w, 5):6d}, "
          f"N(s=7) = {yineleme_sayisi(0.99, w, 7):6d}, N(s=8) = {yineleme_sayisi(0.99, w, 8):7d}")
# Piksel uzayında gürültü + aykırı değer
rng = np.random.default_rng(2)
Xs = sahne(rng, 300)
u1 = izdus(K, Xs) + rng.normal(0, 0.5, (300, 2))
u2 = izdus(K, Xs @ Rg.T + tg) + rng.normal(0, 0.5, (300, 2))
aykiri = rng.choice(300, 90, replace=False)            # %30 aykırı değer
u2[aykiri] = rng.uniform([0, 0], [640, 480], (90, 2))
iyi = np.ones(300, bool)
iyi[aykiri] = False                        # gerçek iç değerler: 210
for ad, yontem in [("RANSAC", cv2.RANSAC), ("LMEDS", cv2.LMEDS), ("USAC_MAGSAC", cv2.USAC_MAGSAC)]:
    cv2.setRNGSeed(0)
    R, t, mk, n_cv = goreli_poz(u1, u2, K, yontem=yontem)
    print(f"{ad:11s}: iç değer {mk.sum()}/300, yanlış kabul {np.sum(mk & ~iyi)}, yanlış ret {np.sum(~mk & iyi)}, "
          f"kiralite {n_cv}, R hatası {aci_R(R, Rg):.3f} der, t hatası {aci_t(t, tg):.3f} der")

# =====================================================================
baslik("5. Eşik: piksel ve normalleştirilmiş koordinat")
f = (K[0, 0] + K[1, 1]) / 2
n1 = cv2.undistortPoints(u1.reshape(-1, 1, 2), K, None).reshape(-1, 2)   # K^-1 x
n2 = cv2.undistortPoints(u2.reshape(-1, 1, 2), K, None).reshape(-1, 2)
print(f"f = {f:.4f}; 1 px -> {1 / f:.6f} normalleştirilmiş birim")
for ad, a1, a2, KK, esik in [("piksel, K ile, 1 px", u1, u2, K, 1.0),
                             ("normal., I ile, 1/f", n1, n2, np.eye(3), 1 / f),
                             ("normal., I ile, 1.0 (YANLIŞ)", n1, n2, np.eye(3), 1.0),
                             ("piksel, K ile, 3 px", u1, u2, K, 3.0),
                             ("piksel, K ile, 0.1 px", u1, u2, K, 0.1)]:
    cv2.setRNGSeed(0)
    R2, t2, mk, _ = goreli_poz(a1, a2, KK, esik=esik, yontem=cv2.RANSAC)
    print(f"{ad:30s}: iç değer {mk.sum():3d}, yanlış kabul {np.sum(mk & ~iyi):3d}, "
          f"R hatası {aci_R(R2, Rg):7.3f} der, t hatası {aci_t(t2, tg):7.3f} der")
print(f"ki-kare (1 sd) %95: eşik = 1.96 sigma = {1.96 * 0.5:.2f} px (sigma = 0.5 px)")

# =====================================================================
baslik("6. Küçük taban çizgisi: dönme-öteleme karışması")
tabanlar = np.logspace(-2.5, 0, 11)        # 0,0032 ... 1 (sahne derinliği 4-8)
Ry = rodrigues([0, np.radians(2.0), 0])
ters_z = np.log(2) / 4                     # Z ~ U(4, 8) için E[1/Z] = ln 2 / 4
sonuc = {}
for f_ad, fx in [("dar (f=1600)", 1600.0), ("geniş (f=536)", 535.9157)]:
    Kf = K.copy()
    Kf[0, 0] = Kf[1, 1] = fx
    satir = []
    for b in tabanlar:
        rng = np.random.default_rng(3)
        tb = -Ry @ np.array([b, 0, 0])     # kamera 2 merkezi x yönünde b kadar: t_x ~ -b
        eR, et, dw, dtx, sayi = [], [], [], [], []
        for _ in range(40):
            Xs = sahne(rng, 200)
            if fx > 1000:                  # dar görüş alanı: x, y'yi 536/1600 ~ 1/3 oranında daralt
                Xs[:, :2] *= 0.33
            a1 = izdus(Kf, Xs) + rng.normal(0, 0.5, (200, 2))
            a2 = izdus(Kf, Xs @ Ry.T + tb) + rng.normal(0, 0.5, (200, 2))
            R, t, _, n_cv = goreli_poz(a1, a2, Kf, uzak=1e4)     # uzak sınırını kaldır (Bölüm 3)
            sayi.append(goreli_poz(a1, a2, Kf)[3])                # varsayılan 50 ile sayım
            eR.append(aci_R(R, Ry))
            et.append(aci_t(t, tb))
            dw.append(cv2.Rodrigues(R @ Ry.T)[0].ravel()[1])          # y çevresinde dönme hatası (rad)
            dtx.append((t * np.linalg.norm(tb) - tb)[0])             # x ötelemesi hatası
        satir.append((b, np.median(eR), np.median(et)))
        print(f"{f_ad:14s} b = {b:.4f}: R hatası {np.median(eR):6.3f}, t hatası "
              f"{np.median(et):6.2f}, medyan dw_y {np.degrees(np.median(dw)):+.3f}, "
              f"-E[1/Z] medyan dt_x {np.degrees(-ters_z * np.median(dtx)):+.3f} (der), "
              f"uzak=50 ile kiralite sayımı {np.median(sayi):5.1f}/200")
    sonuc[f_ad] = satir

sek, eks = plt.subplots(1, 2, figsize=(11, 4.2))
for f_ad, renk in [("dar (f=1600)", "C1"), ("geniş (f=536)", "C0")]:
    v = sonuc[f_ad]
    eks[0].semilogx([q[0] for q in v], [q[2] for q in v], "o-", color=renk, label=f_ad)
    eks[1].loglog([q[0] for q in v], [q[1] for q in v], "s-", color=renk, label=f_ad)
eks[0].set_xlabel("taban çizgisi b (sahne derinliği 4-8)")
eks[0].set_ylabel("medyan t yön hatası (derece)")
eks[0].set_title("Küçük b: t yönü kaybolur (~90 derece)")
eks[0].legend(fontsize=8)
eks[0].grid(True, which="both", alpha=0.3)
eks[1].loglog(tabanlar, np.degrees(tabanlar * ters_z), "k--", label="kuram: b E[1/Z] (öteleme dönmeye kaçar)")
eks[1].set_xlabel("taban çizgisi b")
eks[1].set_ylabel("medyan R hatası (derece)")
eks[1].set_title("Kaybolan öteleme dönme hatasına dönüşür")
eks[1].legend(fontsize=8)
eks[1].grid(True, which="both", alpha=0.3)
sek.tight_layout()
sek.savefig(CIKTI / "0016_kucuk_taban.png", dpi=110)
plt.close(sek)

# =====================================================================
baslik("7. Tek kameralı video (sentetik yörünge, 20 kare)")
rng = np.random.default_rng(4)
# Dünya: geniş bir alana dağılmış noktalar ve zemin; kamera z yönünde ilerler, sağa döner.
nd = 4000
Xw = np.c_[rng.uniform(-10, 14, nd), rng.uniform(-2.0, 1.5, nd), rng.uniform(2, 22, nd)]
zemin = np.c_[rng.uniform(-10, 14, 1000), np.full(1000, 1.5), rng.uniform(2, 22, 1000)]
Xw = np.r_[Xw, zemin]
adim = 0.1 + 0.5 * (np.sin(np.arange(19) * 0.7) + 1) / 2     # 0,1-0,6 birim, değişken
sapma = np.radians(3.0)                                       # kare başına sağa dönme
Rk, tk, merkez = [np.eye(3)], [np.zeros(3)], [np.zeros(3)]
yon = 0.0
for i in range(19):
    yon += sapma
    c_yeni = merkez[-1] + adim[i] * np.array([np.sin(yon), 0, np.cos(yon)])
    R_yeni = rodrigues([0, -yon, 0])                         # dünya -> kamera
    merkez.append(c_yeni)
    Rk.append(R_yeni)
    tk.append(-R_yeni @ c_yeni)
eR, et, n_ic, n_gor = [], [], [], []
R_b, t_b = np.eye(3), np.zeros(3)                            # zincir: gerçek ölçekli
R_u, t_u = np.eye(3), np.zeros(3)                            # zincir: birim ölçekli
yol_b, yol_u = [np.zeros(3)], [np.zeros(3)]
for i in range(19):
    Xa = Xw @ Rk[i].T + tk[i]
    Xb = Xw @ Rk[i + 1].T + tk[i + 1]
    a1, a2 = izdus(K, Xa), izdus(K, Xb)
    gor = (Xa[:, 2] > 0.5) & (Xb[:, 2] > 0.5) & np.all((a1 > 0) & (a1 < [640, 480]), 1) \
        & np.all((a2 > 0) & (a2 < [640, 480]), 1)
    a1 = a1[gor] + rng.normal(0, 0.5, (gor.sum(), 2))
    a2 = a2[gor] + rng.normal(0, 0.5, (gor.sum(), 2))
    ay = rng.random(len(a2)) < 0.1                           # %10 yanlış eşleşme
    a2[ay] = rng.uniform([0, 0], [640, 480], (ay.sum(), 2))
    R, t, mk, n_cv = goreli_poz(a1, a2, K)
    Rg_i = Rk[i + 1] @ Rk[i].T                               # gerçek göreli poz
    tg_i = tk[i + 1] - Rg_i @ tk[i]
    eR.append(aci_R(R, Rg_i))
    et.append(aci_t(t, tg_i))
    n_ic.append(n_cv)
    n_gor.append(int(gor.sum()))
    R_b, t_b = R @ R_b, R @ t_b + np.linalg.norm(tg_i) * t
    R_u, t_u = R @ R_u, R @ t_u + t
    yol_b.append(-R_b.T @ t_b)
    yol_u.append(-R_u.T @ t_u)
print(f"kare çifti başına görünen nokta (medyan) {int(np.median(n_gor))}, kiraliteyi geçen (medyan) {int(np.median(n_ic))}")
print(f"kare çifti başına R hatası: medyan {np.median(eR):.3f} der, en çok {np.max(eR):.3f} der")
print(f"kare çifti başına t yön hatası: medyan {np.median(et):.3f} der, en çok {np.max(et):.3f} der")
merkez = np.array(merkez)
yol_b, yol_u = np.array(yol_b), np.array(yol_u)
print(f"gerçek adımlar {adim.min():.3f}-{adim.max():.3f}, yol uzunluğu {np.sum(adim):.3f}; birim zincirde her adım 1")
print(f"son konum hatası: gerçek ölçekli zincir {np.linalg.norm(yol_b[-1] - merkez[-1]):.4f}, "
      f"birim ölçekli zincir {np.linalg.norm(yol_u[-1] - merkez[-1]):.4f}")
s_tek = np.sum(merkez[-1] * yol_u[-1]) / np.sum(yol_u[-1] ** 2)
print(f"birim zinciri tek ölçekle büyütünce (s = {s_tek:.4f}) son konum hatası "
      f"{np.linalg.norm(s_tek * yol_u[-1] - merkez[-1]):.4f}")

sek, eks = plt.subplots(1, 2, figsize=(11, 4.2))
eks[0].plot(merkez[:, 0], merkez[:, 2], "k-o", ms=3, label="gerçek")
eks[0].plot(yol_b[:, 0], yol_b[:, 2], "C0--s", ms=3, label="E + recoverPose, gerçek |t| ile")
eks[0].plot(s_tek * yol_u[:, 0], s_tek * yol_u[:, 2], "C1:^", ms=3, label=f"birim |t|, tek ölçek s = {s_tek:.2f}")
eks[0].set_xlabel("x")
eks[0].set_ylabel("z (ileri)")
eks[0].set_title("Kamera yörüngesi (kuşbakışı)")
eks[0].axis("equal")
eks[0].legend(fontsize=8)
eks[0].grid(True, alpha=0.3)
eks[1].plot(range(1, 20), eR, "C0-o", ms=3, label="R hatası")
eks[1].plot(range(1, 20), et, "C1-s", ms=3, label="t yön hatası")
eks[1].set_xticks(range(1, 20, 2))         # kare çifti indisi tam sayı
eks[1].set_xlabel("kare çifti (i, i+1)")
eks[1].set_ylabel("derece")
eks[1].set_title("Ardışık karelerde göreli poz hatası")
eks[1].legend(fontsize=8)
eks[1].grid(True, alpha=0.3)
sek.tight_layout()
sek.savefig(CIKTI / "0016_video_yorunge.png", dpi=110)
plt.close(sek)

# OpenCV örnek videosu vtest.avi: kamera sabit mi? ORB eşleşmelerinin piksel kayması.
video = cv2.VideoCapture(veri_yolu("vtest.avi"))
kareler = {}
for i in range(701):
    ok, kare = video.read()
    if not ok:
        break
    if i in (0, 10, 100, 300, 700):
        kareler[i] = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
video.release()
orb = cv2.ORB_create(2000)
k0, d0 = orb.detectAndCompute(kareler[0], None)
eslestir = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
for i in (10, 100, 300, 700):
    k1, d1 = orb.detectAndCompute(kareler[i], None)
    es = eslestir.match(d0, d1)
    kayma = np.linalg.norm(np.float32([k1[m.trainIdx].pt for m in es])
                           - np.float32([k0[m.queryIdx].pt for m in es]), axis=1)
    print(f"vtest.avi kare 0 -> {i:3d}: {len(es)} ORB eşleşmesi, medyan kayma {np.median(kayma):.2f} px, "
          f"kayma < 1 px oranı {np.mean(kayma < 1.0):.2f}")

# =====================================================================
baslik("8. Gerçek kare dizisi left01..14 (satranç tahtası: düzlem sahne)")
fs = cv2.FileStorage(veri_yolu("left_intrinsics.yml"), cv2.FILE_STORAGE_READ)
Kr = fs.getNode("camera_matrix").mat()
Dr = fs.getNode("distortion_coefficients").mat()
fs.release()
nesne = np.zeros((54, 3), np.float32)
nesne[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 0.025
adlar = [f"left{i:02d}.jpg" for i in [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]]
koseler, pozlar = [], []
for ad in adlar:
    g = cv2.imread(veri_yolu(ad), cv2.IMREAD_GRAYSCALE)
    ok, kc = cv2.findChessboardCorners(g, (9, 6))
    kc = cv2.cornerSubPix(g, kc, (11, 11), (-1, -1),
                          (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
    _, rv, tv = cv2.solvePnP(nesne, kc, Kr, Dr)               # referans poz (tahta -> kamera)
    koseler.append(cv2.undistortPoints(kc, Kr, Dr).reshape(-1, 2))   # bozulmasız, normalleştirilmiş
    pozlar.append((rodrigues(rv.ravel()), tv.ravel()))
fr = (Kr[0, 0] + Kr[1, 1]) / 2
dogru_say = 0
for i in range(len(adlar) - 1):
    (R1, t1), (R2, t2) = pozlar[i], pozlar[i + 1]
    Rgr = R2 @ R1.T
    tgr = t2 - Rgr @ t1
    q1, q2 = koseler[i], koseler[i + 1]
    cv2.setRNGSeed(0)
    R, t, mk, n_cv = goreli_poz(q1, q2, np.eye(3), esik=1.0 / fr)   # normalleştirilmiş: K = I, eşik 1/f
    H, mh = cv2.findHomography(q1, q2, cv2.RANSAC, 1.0 / fr)
    eRr, etr = aci_R(R, Rgr), aci_t(t, tgr)
    dogru_say += eRr < 5
    print(f"{adlar[i]} -> {adlar[i + 1]}: iç değer {int(mk.sum())}/54, "
          f"H iç değer {int(mh.sum())}/54, kiralite {n_cv:2d}, R hatası {eRr:6.2f} der, t hatası {etr:6.2f} der")
print(f"R hatası 5 derecenin altında: {dogru_say}/{len(adlar) - 1} çift")
print("PNG: cikti/0016_kucuk_taban.png, cikti/0016_video_yorunge.png")
```

**Çıktı** (birebir):

```
=== 1. Elle örnek ===
[t]x =
 [[ 0.  0.  0.]
 [ 0.  0. -1.]
 [ 0.  1.  0.]]
E = [t]x R =
 [[ 0.   0.   0. ]
 [ 0.6  0.  -0.8]
 [ 0.   1.   0. ]]
E E^T =
 [[0. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
tekil değerler: [1. 1. 0.]
elle U =
 [[0. 0. 1.]
 [1. 0. 0.]
 [0. 1. 0.]] 
elle V =
 [[ 0.6  0.   0.8]
 [ 0.   1.   0. ]
 [-0.8  0.   0.6]] 
det U = 1.0  det V = 1.0
U diag(1,1,0) V^T - E =  0.0
R_a = U W V^T =
 [[ 0.8  0.   0.6]
 [ 0.  -1.   0. ]
 [ 0.6  0.  -0.8]] 
R_b = U W^T V^T =
 [[ 0.8  0.   0.6]
 [ 0.   1.   0. ]
 [-0.6  0.   0.8]]
X = [0. 0. 5.]  x = [0. 0. 1.]  X' = R X + t = [4. 0. 4.]  x' = [1. 0. 1.]
x'^T E x = 0.0
  (R_a, +u3): d = -0.7143, d' =  0.5714
  (R_a, -u3): d =  0.7143, d' = -0.5714
  (R_b, +u3): d =  5.0000, d' =  4.0000
  (R_b, -u3): d = -5.0000, d' = -4.0000
K =
 [[2. 0. 1.]
 [0. 2. 1.]
 [0. 0. 1.]] 
F = K'^-T E K^-1 =
 [[ 0.    0.    0.  ]
 [ 0.15  0.   -0.55]
 [-0.15  0.5   0.05]]
piksel: x = [1. 1. 1.]  x' = [3. 1. 1.]  x'^T F x = 0.0
K'^T F K - E = 0.0

=== 2. Özellikler: tekil değerler, kübik kısıt, ölçek ===
|t| = 1.3204  tekil = [1.3204 1.3204 0.    ]  det E = -5.2e-17  max|2EE^TE - iz(EE^T)E| = 4.4e-16
|t| = 1.4059  tekil = [1.4059 1.4059 0.    ]  det E = 0.0e+00  max|2EE^TE - iz(EE^T)E| = 1.3e-15
|t| = 0.6648  tekil = [0.6648 0.6648 0.    ]  det E = -5.8e-18  max|2EE^TE - iz(EE^T)E| = 5.6e-17
ölçek  1.0: x1[0] = [-0.1988  0.0597], x2[0] = [-0.5442  0.0158]
ölçek  2.0: x1[0] = [-0.1988  0.0597], x2[0] = [-0.5442  0.0158]
ölçek 10.0: x1[0] = [-0.1988  0.0597], x2[0] = [-0.5442  0.0158]
sonuç: görüntüler ölçekten bağımsız; t yalnız yönüyle bulunur (5 serbestlik = 3 + 3 - 1)

=== 3. NumPy ile ayrıştırma ve kiralite (sentetik, 100 nokta, gürültüsüz) ===
gerçek t yönü: [-0.8401  0.1534 -0.5203]
max |x2^T E x1| = 1.1102230246251565e-16
SVD(-E): det U = +1, det V = +1; u3 çevrilince det U = -1, max|U diag(s) V^T + E| = 3.3e-16, det(U W V^T) = -1
  aday 0: det R = +1.0000, t = [-0.8401  0.1534 -0.5203], R hatası =    0.00 der, t hatası =   0.00 der, önde = 100/100
  aday 1: det R = +1.0000, t = [ 0.8401 -0.1534  0.5203], R hatası =    0.00 der, t hatası = 180.00 der, önde = 0/100
  aday 2: det R = +1.0000, t = [-0.8401  0.1534 -0.5203], R hatası =  180.00 der, t hatası =   0.00 der, önde = 0/100
  aday 3: det R = +1.0000, t = [ 0.8401 -0.1534  0.5203], R hatası =  180.00 der, t hatası = 180.00 der, önde = 0/100
seçilen aday 0: R hatası 0.00e+00 der, t hatası 0.00e+00 der
cv2.decomposeEssentialMat R1, R2 bizim adaylarla aynı mı: True | t = [ 0.8401 -0.1534  0.5203]
cv2.recoverPose: önde 100, R farkı 0.00e+00 der, t = [-0.8401  0.1534 -0.5203]
taban 0.01, distanceThresh =     50: önde sayılan   0/100, t = [1. 0. 0.]
taban 0.01, distanceThresh =   1000: önde sayılan 100/100, t = [-1.  0.  0.]
saf dönme (t = 0): E = [0]x R, max|E| = 0.0

=== 4. Beş nokta ve RANSAC ===
5 noktadan 6 aday E (en çok 10)
  aday 0: 5 noktada max|x2^T E x1| = 1.2e-16, öteki 95 noktada medyan = 3.7e-16, R hatası =   0.00 der
  aday 1: 5 noktada max|x2^T E x1| = 1.5e-16, öteki 95 noktada medyan = 1.6e-02, R hatası =  35.41 der
  aday 2: 5 noktada max|x2^T E x1| = 7.2e-18, öteki 95 noktada medyan = 3.2e-03, R hatası =  11.80 der
  aday 3: 5 noktada max|x2^T E x1| = 9.0e-17, öteki 95 noktada medyan = 5.7e-02, R hatası = 137.48 der
  aday 4: 5 noktada max|x2^T E x1| = 2.8e-17, öteki 95 noktada medyan = 2.3e-03, R hatası =   9.29 der
  aday 5: 5 noktada max|x2^T E x1| = 1.1e-16, öteki 95 noktada medyan = 5.8e-03, R hatası =  17.53 der
p = 0.99, w = 0.9: N(s=5) =      6, N(s=7) =      8, N(s=8) =       9
p = 0.99, w = 0.7: N(s=5) =     26, N(s=7) =     54, N(s=8) =      78
p = 0.99, w = 0.5: N(s=5) =    146, N(s=7) =    588, N(s=8) =    1177
p = 0.99, w = 0.3: N(s=5) =   1893, N(s=7) =  21055, N(s=8) =   70188
RANSAC     : iç değer 183/300, yanlış kabul 0, yanlış ret 27, kiralite 183, R hatası 1.367 der, t hatası 0.494 der
LMEDS      : iç değer 211/300, yanlış kabul 1, yanlış ret 0, kiralite 210, R hatası 1.367 der, t hatası 0.494 der
USAC_MAGSAC: iç değer 207/300, yanlış kabul 1, yanlış ret 4, kiralite 206, R hatası 0.026 der, t hatası 0.098 der

=== 5. Eşik: piksel ve normalleştirilmiş koordinat ===
f = 535.9157; 1 px -> 0.001866 normalleştirilmiş birim
piksel, K ile, 1 px           : iç değer 183, yanlış kabul   0, R hatası   1.367 der, t hatası   0.494 der
normal., I ile, 1/f           : iç değer 183, yanlış kabul   0, R hatası   1.367 der, t hatası   0.494 der
normal., I ile, 1.0 (YANLIŞ)  : iç değer 300, yanlış kabul  90, R hatası  14.044 der, t hatası 109.998 der
piksel, K ile, 3 px           : iç değer 212, yanlış kabul   2, R hatası   1.367 der, t hatası   0.494 der
piksel, K ile, 0.1 px         : iç değer  38, yanlış kabul   0, R hatası   1.891 der, t hatası   2.735 der
ki-kare (1 sd) %95: eşik = 1.96 sigma = 0.98 px (sigma = 0.5 px)

=== 6. Küçük taban çizgisi: dönme-öteleme karışması ===
dar (f=1600)   b = 0.0032: R hatası  0.046, t hatası  91.41, medyan dw_y -0.031, -E[1/Z] medyan dt_x -0.033 (der), uzak=50 ile kiralite sayımı   4.0/200
dar (f=1600)   b = 0.0056: R hatası  0.065, t hatası  91.82, medyan dw_y -0.057, -E[1/Z] medyan dt_x -0.057 (der), uzak=50 ile kiralite sayımı   4.0/200
dar (f=1600)   b = 0.0100: R hatası  0.106, t hatası  89.71, medyan dw_y -0.099, -E[1/Z] medyan dt_x -0.098 (der), uzak=50 ile kiralite sayımı   3.0/200
dar (f=1600)   b = 0.0178: R hatası  0.222, t hatası 114.37, medyan dw_y -0.184, -E[1/Z] medyan dt_x -0.244 (der), uzak=50 ile kiralite sayımı   0.0/200
dar (f=1600)   b = 0.0316: R hatası  0.341, t hatası  78.85, medyan dw_y -0.308, -E[1/Z] medyan dt_x -0.257 (der), uzak=50 ile kiralite sayımı   0.0/200
dar (f=1600)   b = 0.0562: R hatası  0.466, t hatası   6.01, medyan dw_y -0.189, -E[1/Z] medyan dt_x -0.005 (der), uzak=50 ile kiralite sayımı   0.0/200
dar (f=1600)   b = 0.1000: R hatası  0.506, t hatası   2.22, medyan dw_y -0.224, -E[1/Z] medyan dt_x -0.001 (der), uzak=50 ile kiralite sayımı  12.0/200
dar (f=1600)   b = 0.1778: R hatası  0.400, t hatası   1.03, medyan dw_y -0.069, -E[1/Z] medyan dt_x -0.001 (der), uzak=50 ile kiralite sayımı 185.0/200
dar (f=1600)   b = 0.3162: R hatası  0.313, t hatası   0.59, medyan dw_y -0.035, -E[1/Z] medyan dt_x -0.001 (der), uzak=50 ile kiralite sayımı 191.0/200
dar (f=1600)   b = 0.5623: R hatası  0.317, t hatası   0.32, medyan dw_y -0.049, -E[1/Z] medyan dt_x -0.001 (der), uzak=50 ile kiralite sayımı 191.5/200
dar (f=1600)   b = 1.0000: R hatası  0.386, t hatası   0.19, medyan dw_y -0.046, -E[1/Z] medyan dt_x -0.000 (der), uzak=50 ile kiralite sayımı 192.0/200
geniş (f=536)  b = 0.0032: R hatası  0.045, t hatası  87.63, medyan dw_y -0.032, -E[1/Z] medyan dt_x -0.030 (der), uzak=50 ile kiralite sayımı   4.0/200
geniş (f=536)  b = 0.0056: R hatası  0.066, t hatası  89.77, medyan dw_y -0.056, -E[1/Z] medyan dt_x -0.056 (der), uzak=50 ile kiralite sayımı   3.5/200
geniş (f=536)  b = 0.0100: R hatası  0.106, t hatası  95.10, medyan dw_y -0.099, -E[1/Z] medyan dt_x -0.110 (der), uzak=50 ile kiralite sayımı   4.0/200
geniş (f=536)  b = 0.0178: R hatası  0.180, t hatası  93.47, medyan dw_y -0.175, -E[1/Z] medyan dt_x -0.185 (der), uzak=50 ile kiralite sayımı   5.5/200
geniş (f=536)  b = 0.0316: R hatası  0.304, t hatası  77.05, medyan dw_y -0.298, -E[1/Z] medyan dt_x -0.248 (der), uzak=50 ile kiralite sayımı   0.5/200
geniş (f=536)  b = 0.0562: R hatası  0.191, t hatası   6.27, medyan dw_y -0.045, -E[1/Z] medyan dt_x -0.004 (der), uzak=50 ile kiralite sayımı   0.0/200
geniş (f=536)  b = 0.1000: R hatası  0.121, t hatası   2.80, medyan dw_y -0.020, -E[1/Z] medyan dt_x -0.001 (der), uzak=50 ile kiralite sayımı  47.5/200
geniş (f=536)  b = 0.1778: R hatası  0.114, t hatası   1.48, medyan dw_y -0.013, -E[1/Z] medyan dt_x -0.001 (der), uzak=50 ile kiralite sayımı 190.0/200
geniş (f=536)  b = 0.3162: R hatası  0.119, t hatası   0.78, medyan dw_y -0.018, -E[1/Z] medyan dt_x -0.001 (der), uzak=50 ile kiralite sayımı 191.0/200
geniş (f=536)  b = 0.5623: R hatası  0.115, t hatası   0.43, medyan dw_y -0.017, -E[1/Z] medyan dt_x -0.001 (der), uzak=50 ile kiralite sayımı 192.0/200
geniş (f=536)  b = 1.0000: R hatası  0.112, t hatası   0.24, medyan dw_y -0.020, -E[1/Z] medyan dt_x -0.001 (der), uzak=50 ile kiralite sayımı 191.5/200

=== 7. Tek kameralı video (sentetik yörünge, 20 kare) ===
kare çifti başına görünen nokta (medyan) 2039, kiraliteyi geçen (medyan) 1228
kare çifti başına R hatası: medyan 0.038 der, en çok 0.197 der
kare çifti başına t yön hatası: medyan 1.618 der, en çok 15.146 der
gerçek adımlar 0.104-0.597, yol uzunluğu 6.654; birim zincirde her adım 1
son konum hatası: gerçek ölçekli zincir 0.0424, birim ölçekli zincir 11.8985
birim zinciri tek ölçekle büyütünce (s = 0.3494) son konum hatası 0.1751
vtest.avi kare 0 ->  10: 1332 ORB eşleşmesi, medyan kayma 0.00 px, kayma < 1 px oranı 0.83
vtest.avi kare 0 -> 100: 1029 ORB eşleşmesi, medyan kayma 0.00 px, kayma < 1 px oranı 0.73
vtest.avi kare 0 -> 300: 1108 ORB eşleşmesi, medyan kayma 0.00 px, kayma < 1 px oranı 0.77
vtest.avi kare 0 -> 700: 986 ORB eşleşmesi, medyan kayma 0.00 px, kayma < 1 px oranı 0.71

=== 8. Gerçek kare dizisi left01..14 (satranç tahtası: düzlem sahne) ===
left01.jpg -> left02.jpg: iç değer 53/54, H iç değer 48/54, kiralite 53, R hatası   1.63 der, t hatası   2.30 der
left02.jpg -> left03.jpg: iç değer 52/54, H iç değer 48/54, kiralite 25, R hatası  40.85 der, t hatası 129.29 der
left03.jpg -> left04.jpg: iç değer 54/54, H iç değer 54/54, kiralite 47, R hatası  11.88 der, t hatası  62.08 der
left04.jpg -> left05.jpg: iç değer 54/54, H iç değer 54/54, kiralite 48, R hatası  14.85 der, t hatası  61.45 der
left05.jpg -> left06.jpg: iç değer 54/54, H iç değer 54/54, kiralite 54, R hatası  35.74 der, t hatası  37.04 der
left06.jpg -> left07.jpg: iç değer 54/54, H iç değer 53/54, kiralite 45, R hatası  20.58 der, t hatası  86.02 der
left07.jpg -> left08.jpg: iç değer 54/54, H iç değer 53/54, kiralite 54, R hatası   0.23 der, t hatası   0.50 der
left08.jpg -> left09.jpg: iç değer 54/54, H iç değer 52/54, kiralite 54, R hatası   0.13 der, t hatası   0.16 der
left09.jpg -> left11.jpg: iç değer 54/54, H iç değer 52/54, kiralite 54, R hatası   0.29 der, t hatası   0.38 der
left11.jpg -> left12.jpg: iç değer 54/54, H iç değer 54/54, kiralite 35, R hatası  53.32 der, t hatası 119.69 der
left12.jpg -> left13.jpg: iç değer 54/54, H iç değer 52/54, kiralite 54, R hatası   0.32 der, t hatası   0.09 der
left13.jpg -> left14.jpg: iç değer 53/54, H iç değer 49/54, kiralite 53, R hatası   0.68 der, t hatası   0.68 der
R hatası 5 derecenin altında: 6/12 çift
PNG: cikti/0016_kucuk_taban.png, cikti/0016_video_yorunge.png
```

#### Çıktıyı okuma

- **1. bölüm:** elle bulunan her sayı tutar: tekil değerler [1 1 0]; `R_b = R`; `(R_b, +u_3)` için *d* = 5, *d*′ = 4; burgulu çiftte −0,7143 ve 0,5714 (∓5/7, ±4/7); *x*′ᵀ*Fx* = 0; *K*′ᵀ*FK* − *E* = 0.
- **2. bölüm:** tekil değerler her seferinde (‖*t*‖, ‖*t*‖, 0); |det *E*| en çok 5,2·10⁻¹⁷; kübik kısıt artığı en çok 1,3·10⁻¹⁵ (eşik: makine duyarlığı düzeyi, 10⁻¹² altı). Ölçek 1, 2, 10'da pikseller aynı.
- **3. bölüm:** dört adayın hepsi det *R* = +1. Yalnız aday 0 noktaların 100/100'ünü önde bırakır; öteki üçü 0/100. Seçilen adayın hatası 0. OpenCV aynı iki dönmeyi ve aynı seçimi verir. `decomposeEssentialMat`'ın *t*'si bizimkinin tersidir; işaret serbesttir, iki işaret de denenir. Uzaklık sınırı 50 iken sayım 0/100 ve *t* yanlış işaretli (1, 0, 0); 1000 iken 100/100 ve doğru (−1, 0, 0).
- **4. bölüm:** 5 noktadan 6 aday. Hepsi 5 noktayı sağlar (artık ≤ 1,5·10⁻¹⁶); yalnız aday 0 öteki 95 noktada da sağlar (medyan 3,7·10⁻¹⁶). *N* tablosu Bölüm 10'daki elle hesapla aynı: 146, 588, 1177. Gürültü + aykırı değerde RANSAC 183 iç değer bulur, hiç aykırı değer kabul etmez ama 27 iç değeri reddeder: en küçük örnekten gelen model artıkları büyütür. Dönme hatası 1,367°. USAC\_MAGSAC 207 iç değer, 0,026° dönme ve 0,098° öteleme hatası verir.
- **5. bölüm:** 1 px (K ile) ve 1/*f* = 0,001866 (I ile) aynı sonuç: 183 iç değer, aynı hata. Normalleştirilmiş koordinatta 1,0 eşiği 90 aykırı değerin hepsini kabul eder; öteleme hatası 110,0°. 0,1 px çok sıkıdır: 38 iç değer, hata büyür.
- **6. bölüm:** *b* ≲ 0,03'te (*b* ≤ 0,0316) *t* hatası 77-114° (yön kayıp). Dönme hatası *b* 𝔼[1/*Z*] ile büyür: *b* = 0,01'de 0,106° (kuram 0,099°). Ölçülen `δω_y` ile −𝔼[1/*Z*] *δt*ₓ aynı: ör. geniş görüş alanında *b* = 0,0178'de −0,175° ve −0,185°. Bu, Bölüm 13'ün karışma bağıntısının sayısal doğrulamasıdır. *b* ≥ 0,056'da *t* bulunur (6,0-6,3°, sonra hızla düşer). Büyük *b*'de dar görüş alanının dönme hatası (0,31-0,51°) geniş görüş alanınınkinin (0,11-0,19°) 2,4-4,2 katıdır (yaklaşık 3 katı): *x*² terimi küçük. Varsayılan uzaklık sınırıyla (50) küçük *b*'de 200 noktadan yalnız 0-6'sı sayılır.
- **7. bölüm:** 19 ardışık çiftte medyan dönme hatası 0,038°, en çok 0,197°; öteleme yönü medyan 1,618°, en çok 15,1° (en kısa adımlarda). Gerçek |*t*| ile zincirin son konum hatası 0,042 (yol uzunluğu 6,654). Birim adımlı zincir 11,9 sapar; tek bir en iyi ölçekle (*s* = 0,349, gerçek son konumdan hesaplandı: gerçekte bilinmez) bile 0,175 kalır. Değişken adımı tek ölçek düzeltemez. `vtest.avi`'de kare 0'dan kare 700'e kadar ORB eşleşmelerinin medyan kayması 0,00 px; eşleşmelerin %71-83'ü 1 px'ten az kayar. Kayanlar yürüyen insanlardır. Kamera sabittir: *t* = 0, *E* tanımsızdır (Bölüm 13). Bu yüzden ders gerçek video yerine sentetik yörünge kullanır.
- **8. bölüm:** 12 çiftin 6'sında dönme hatası 5°'nin altında (0,13-1,63°); 6'sında 11-53°. Homografi iç değeri *E* iç değeriyle hemen hemen aynı (48-54/54): sahne düzlemdir. Düzlem sahnede birden çok (*R*, *t*) aynı eşleşmeleri açıklar; kiralite her zaman ayıramaz (ör. `left05→06`: 54/54 önde ama 35,7° hata). Sık yapılan hatalar 5'e bak.

![Taban çizgisine göre öteleme yön hatası ve dönme hatası, iki görüş alanı](gorsel/k3-sek-04.png)

*Şekil 4. Solda: *b* ≲ 0,03'te öteleme yönü kaybolur (≈ 90°); *b* ≈ 0,056'da bulunur. Sağda: öteleme kaybolurken dönme hatası kuramsal *b* 𝔼[1/*Z*] doğrusunu izler; öteleme kaçınca dönmeye geçer. Büyük *b*'de dar görüş alanı (turuncu) geniş görüş alanından (mavi) kötüdür.*

![Sentetik videoda kamera yörüngesi ve kare başına göreli poz hatası](gorsel/k3-sek-05.png)

*Şekil 5. Solda kuşbakışı yörünge. Gerçek adım uzunluğuyla zincirlenen poz (mavi) gerçeğin üstündedir. Birim adımlı zincir tek bir ölçekle büyütülse bile (turuncu) gerçek yörüngeden belirgin sapar (son konum hatası 0,175). Sağda her ardışık çiftin dönme ve öteleme yön hatası; öteleme yönü kısa adımlarda kötüleşir.*

### Sık yapılan hatalar

**Hata 1: Normalleştirilmiş noktalarla piksel eşiği.** Belirti: bütün eşleşmeler iç değer çıkar; poz rastgele. Neden: `K = np.eye(3)` ile OpenCV *f* = 1 sanar; `threshold=1.0` normalleştirilmiş birimde dev bir eşiktir (kod 5. bölüm: 300/300 iç değer, 110° hata). Düzeltme: `threshold = esik_px / ((fx + fy) / 2)`; ya da piksel noktaları ve gerçek *K*'yı ver.

**Hata 2: recoverPose'un uzaklık sınırını unutmak.** Belirti: kamera az hareket edince `recoverPose` 0 ya da birkaç nokta sayar; *t*'nin işareti ya da *R* kareden kareye zıplar. Neden: kısa biçim ‖*t*‖ = 1 biriminde 50'den uzak noktaları saymaz; derinlik/taban oranı 50'yi aşınca hepsi elenir (kod 3. bölüm: 0/100). Düzeltme: `cv2.recoverPose(E, p1, p2, K, distanceThresh=...)` ile sınırı büyüt; dönen sayıyı her zaman denetle; düşükse kareyi atla ya da ana kare bekle.

**Hata 3: t'yi metre sanmak.** Belirti: odometri yolu gerçeğinden çok kısa ya da çok uzun; ardışık adımlar hep aynı boyda. Neden: *E*'den gelen *t* birim vektördür (Bölüm 6). Düzeltme: ölçeği dışarıdan getir (bilinen uzunluk, IMU, tekerlek) ya da üçgenlenmiş noktaları sonraki karelerde ortak kullanarak göreli ölçeği taşı (Ders 0017, 0023).

**Hata 4: Lens bozulmasını gidermeden E kestirmek.** Belirti: geniş açılı kamerada RANSAC iç değer oranı düşük, kenardaki noktalar hep aykırı; poz hatası birkaç derece. Neden: epipolar kısıt delikli kamera modelinde geçerlidir; bozulma (ör. `left_intrinsics.yml`'de *k*₁ = −0,27) noktaları kaydırır. Düzeltme: önce `cv2.undistortPoints(p, K, D)`; sonra `K = I` ve eşik 1/*f* (kod 8. bölüm).

**Hata 5: Düzlem sahnede E'ye güvenmek.** Belirti: duvar, zemin ya da satranç tahtası görüntüsünde poz bazı karelerde onlarca derece yanlış; iç değer ve kiralite sayısı yine de yüksek. Neden: düzlem sahnede birden çok hareket aynı eşleşmeleri açıklar (kod 8. bölüm: 12 çiftin 6'sı yanlış, homografi iç değeri ≈ *E* iç değeri). Düzeltme: `N_H/N_E` oranına bak (COLMAP §4.1'deki model seçimi fikri); düzlemse homografi ayrıştırması (Ders 0012) ve ek görüntüyle çözüm; sahnede derinlik çeşitliliği ara.

**Hata 6: Yansıma matrisini dönme sanmak.** Belirti: kendi ayrıştırman bazı verilerde det *R* = −1 verir; üçgenlenen nokta bulutu ayna görüntüsü gibi. Neden: SVD'nin *U*, *V*'si yalnız dikgendir (Bölüm 8). Düzeltme: det *U* < 0 ise *u*₃'ü, det *V* < 0 ise *v*₃'ü çevir; ya da det *R* < 0 ise *R* → −*R*. Her adayda `assert abs(np.linalg.det(R) - 1) < 1e-9`.

**Hata 7: R, t'nin yönünü karıştırmak.** Belirti: yörünge ters yöne gider ya da dönme ters işaretli. Neden: `recoverPose`'un *R*, *t*'si kamera 1'den kamera 2'ye koordinat değişimidir (*X*′ = *RX* + *t*); kamera 2'nin merkezi *t* değil, −*R*ᵀ*t*'dir. Nokta sırası (`p1`, `p2`) değişirse sonuç (*R*ᵀ, −*R*ᵀ*t*) olur. Düzeltme: gösterimi bir kez yaz ve bir sentetik testle doğrula (kod 3. bölüm gibi).

**Hata 8: Ham RANSAC modelini son sonuç sanmak.** Belirti: aykırı değer yok ama dönme hatası 1° düzeyinde; eşiği değiştirince iç değer sayısı değişir, hata değişmez. Neden: klasik RANSAC en iyi 5 noktalı modeli döndürür; bütün iç değerlerle iyileştirmez (kod 4. ve 5. bölüm: 1,367° hep aynı). Düzeltme: `USAC_MAGSAC` ya da `USAC_ACCURATE` kullan; ya da iç değerlerle doğrusal olmayan iyileştirme (Ders 0013'teki LM, Ders 0022'deki demet ayarı).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *t* = (0, 3, 4) ve herhangi bir *R* için `E = [t]_(×) R`'nin tekil değerleri nedir?

a) (5, 4, 3)

b) (25, 25, 0)

c) (5, 5, 0)

d) (1, 1, 0)

**Soru 2.** Bir aday (*R*, *t*) için bir noktanın derinlikleri *d* = 3,2, *d*′ = −1,1 çıkıyor. Bu aday hakkında ne söylenir?

a) Doğru çözümdür; negatif derinlik gürültüdendir

b) Burgulu çiftin bir üyesidir: ikinci kamera taban çizgisi çevresinde 180° dönmüş

c) *t*'nin işareti terstir; −*t* doğru çözümdür

d) det *R* = −1 olmalıdır

**Soru 3.** İç değer oranı *w* = 0,5, başarı olasılığı *p* = 0,99. Beş nokta yerine sekiz nokta algoritması kullanılırsa gereken RANSAC yineleme sayısı yaklaşık kaç katına çıkar?

a) 1,6

b) 2

c) 4

d) 8

**Soru 4.** Noktaları `undistortPoints` ile normalleştirdin ve `findEssentialMat(q1, q2, np.eye(3), cv2.RANSAC, 0.999, eşik)` çağıracaksın. *f*ₓ = 800, `f_y = 820`, piksel gürültüsü *σ* = 0,5. Eşik ne olmalı?

a) Yaklaşık 0,0012

b) Yaklaşık 0,98

c) Yaklaşık 1,0

d) Yaklaşık 0,0006

**Soru 5.** Kamera 2° yana dönerken çok az yana kayıyor (taban, sahne derinliğinin binde birinden az). `findEssentialMat` + `recoverPose` ne verir?

a) Dönme de öteleme de hatalı; dönme hatası onlarca derece

b) Dönme küçük hatayla doğru; öteleme yönü kayıp ve yana kayma dönmeye eklenmiş

c) Öteleme doğru; dönme sıfır çıkar

d) İkisi de doğru; yalnız ölçek bilinmez

### Kendin yap

1. **İleri hareketin dört çözümü.** *R* = *I*, *t* = (0, 0, 1) (kamera ileri gidiyor). (a) *E*'yi yaz. (b) *U*, *V*'yi elle bul (det = +1). (c) Dört adayı yaz. (d) *X* = (1, 0, 4) noktasıyla kiraliteyi uygula. Kodla doğrula.

**Cevap:**

(a) *E* = [*e*₃]× = `[[0, −1, 0], [1, 0, 0], [0, 0, 0]]`. (b) Bölüm 7'nin 2. yardımcısı: `[e_3]_(×) = W diag(1, 1, 0)`. O hâlde *U* = *W*, *V* = *I* geçerli bir SVD'dir; det *W* = det *I* = +1. (c) *UWV*ᵀ = *W*² = diag(−1, −1, 1); *UW*ᵀ*V*ᵀ = *WW*ᵀ = *I*; *u*₃ = *We*₃ = *e*₃. Adaylar: (*I*, ±*e*₃), (diag(−1, −1, 1), ±*e*₃). İkinci dönme optik eksen çevresinde 180°'dir: taban çizgisi bu kez optik eksendir. (d) *x̂* = (0,25; 0; 1), *X*′ = (1, 0, 5), *x̂*′ = (0,2; 0; 1). (*I*, *e*₃) için *d*′*x̂*′ = *dx̂* + *e*₃: x bileşeni 0,2*d*′ = 0,25*d*, z bileşeni *d*′ = *d* + 1 ⇒ 0,2*d* + 0,2 = 0,25*d* ⇒ *d* = 4, *d*′ = 5. Doğru aday. (*I*, −*e*₃): *d* = −4, *d*′ = −5. Burgulu çift için Bölüm 9 formülü: *a* = *x̂* = (0,25; 0; 1), *α* = *t̂*·*a* = 1, *d̃* = −1·4/(2·4 + 1) = −4/9, *d̃*′ = 5/9. Kod:

```
E = capraz(np.array([0.0, 0, 1]))
x1 = np.array([[0.25, 0, 1]]); x2 = np.array([[0.2, 0, 1]])
for R, t in esas_ayristir(E):
    print(np.round(np.diag(R), 3), t, derinlikler(R, t, x1, x2))
```

`np.linalg.svd` başka bir (işaretleri farklı) *U*, *V* seçebilir; aday listesinin sırası değişir, kümesi değişmez. Kiraliteyi geçen tek aday *R* = *I*, *t* = (0, 0, 1), *d* = 4, *d*′ = 5 olmalıdır.

1. **Saf dönmeyi yakala.** 3. bölümün sahnesini kullan ama *t* = 0 al: *R* = eksen-açı (0,02; 0,1; −0,01), 200 nokta, 0,5 px gürültü, tohum 5. `goreli_poz(a1, a2, K, uzak=1e4)` ne verir? Bunu *E*'ye bakmadan nasıl anlarsın?

**Cevap:**

Kuram: *t* = 0 ise `E = [0]_(×) R = 0` (kod 3. bölüm). Gürültülü veride kestirici yine birim normlu bir *E* bulur; *t* yalnız gürültüye uyar. Bu makinede çalıştırınca: 196 iç değer, kiralite 193, dönme hatası 0,193°, *t* = (−0,723; −0,690; 0,036). Dönme kullanılabilir; *t* anlamsızdır. Saf dönmede iki görüntü bir homografiyle bağlıdır (*H* = *KRK*⁻¹; Ders 0012). Test: `H, mh = cv2.findHomography(a1, a2, cv2.RANSAC, 2.0)`; iç değer oranı `N_H/N_E` 1'e yakınsa (burada 195/196 = 0,995) ve *K*⁻¹*HK*'nın tekil değerleri 1'e yakınsa (burada 1,0023; 1,0004; 0,9973, determinantla ölçeklendikten sonra) hareket dönmedir. Homografi eşiği neden 2 px? Aktarım hatası tek görüntüde ölçülür ama iki görüntünün gürültüsünü taşır: standart sapma √2 *σ*; 1 px eşikte bu örnekte yalnız 114 iç değer kaldı. COLMAP aynı ayrımı `N_H/N_F` oranı ve üçgenleme açısıyla yapar (COLMAP §4.1).

```
rng = np.random.default_rng(5)
Rg = rodrigues([0.02, 0.1, -0.01])
X = sahne(rng, 200)
a1 = izdus(K, X) + rng.normal(0, 0.5, (200, 2))
a2 = izdus(K, X @ Rg.T) + rng.normal(0, 0.5, (200, 2))   # t = 0
cv2.setRNGSeed(0)
R, t, mk, n = goreli_poz(a1, a2, K, uzak=1e4)
H, mh = cv2.findHomography(a1, a2, cv2.RANSAC, 2.0)
M = np.linalg.inv(K) @ H @ K
print(aci_R(R, Rg), t, mh.sum() / mk.sum(),
      np.linalg.svd(M / np.cbrt(np.linalg.det(M)), compute_uv=False))
```

1. **Eşik ve gürültü.** 4. bölümdeki veriyi gürültü *σ* = 1,5 px ile yeniden üret. (a) Bölüm 12'ye göre eşik kaç piksel olmalı? Normalleştirilmiş birimde kaç? (b) `RANSAC` ile eşik 1 px ve önerdiğin eşikte iç değer ve yanlış ret sayısını karşılaştır. (c) `USAC_MAGSAC`'ta eşik neden daha az önemlidir?

**Cevap:**

(a) 1,96·1,5 = 2,94 px; *f* = 535,9 ⇒ 2,94/535,9 = 0,00549. (b) 1 px eşik gerçek iç değerlerin büyük bölümünü reddeder (artık standart sapması eşikten büyük): 98 iç değer, 0 yanlış kabul, 112 yanlış ret, R hatası 3,50°. 2,94 px'te iç değer artar ama 210'a ulaşmaz: 183 iç değer, 2 yanlış kabul, 29 yanlış ret, R hatası 2,56°. Neden: iyileştirmesiz RANSAC'ta model en küçük örnekten gelir (Hata 8). Sayıları kendi çalıştırmanda karşılaştır; `iyi` maskesini 4. bölümdeki gibi kur. (c) MAGSAC tek bir eşik yerine gürültü ölçeği *σ* üzerinde marjinalleştirir; verilen eşik yalnız üst sınır gibi davranır (Ders 0011). Yine de birim yanlışsa (Hata 1) o da işe yaramaz.

```
for esik in [1.0, 2.94]:
    cv2.setRNGSeed(0)
    R, t, mk, _ = goreli_poz(u1, u2, K, esik=esik, yontem=cv2.RANSAC)
    print(esik, mk.sum(), np.sum(mk & ~iyi), np.sum(~mk & iyi), aci_R(R, Rg))
```

**Medium yazısı fikri.** Başlık: "Kamera nereye gitti? Esas matristen dört cevap, tek doğru". Üç şekil: (1) Şekil 2'deki dört aday ve kiralite; (2) Şekil 4'teki "öteleme dönmeye kaçar" grafiği ve `Δx ≈ ω_y + t_x/Z` türetmesi; (3) Şekil 5'teki birim ölçekli zincirin bozulması ve "tek kamera metre bilmez" sonucu.

## Konu 4: Üçgenleme ile 3B nokta kestirimi

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 4.1, Konu 1](0001-delikli-kamera-ic-ve-dis-parametreler.html)): *P* = *K*[*R*| *t*] kamerasında (*u*, *v*) pikselinin geri izdüşüm ışını nedir?

**Soru 2.** Soru 2 ([Aşama 1, Ders 0002](../../asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html)): ‖*x*‖ = 1 koşulunda ‖*Ax*‖'i en küçükleyen *x* nedir? En küçük değer nedir?

**Soru 3.** Soru 3 ([Konu 3](0016-esas-matris-ve-goreli-poz.html)): *E*'nin ayrıştırması dört (*R*, *t*) çözümü verir. Doğrusu nasıl seçilir?

### Neden gerekli

Bir kamera bir noktanın yalnız yönünü verir (Ders 4.1, Konu 1: derinlik kaybı). İki kamera aynı noktayı görürse iki ışın elde edilir. Işınların kesiştiği yer noktanın 3B konumudur. Bu işin adı üçgenlemedir (triangulation; SZ §7.1). Şu sistemlerin hepsi üçgenlemeye dayanır:

- İki IP kameralı bir mağazada bir kişinin başının yerden yüksekliği ve zemindeki konumu.
- Stereo derinlik: düzeltilmiş çiftte *Z* = *fB*/*d* (Konu 5), üçgenlemenin özel bir durumudur.
- Hareketten yapı (SfM) ve SLAM: her yeni noktanın ilk konumu üçgenlemeyle bulunur; demet ayarı (Ders 4.5) bu konumdan başlar.
- Göreli poz (Konu 3): dört çözümden doğrusu, üçgenlenen noktaların kameraların önünde olmasıyla seçilir.

Kâğıt üstünde iş kolaydır: iki doğrunun kesişimi. Gerçekte piksel konumları gürültülüdür. Işınlar kesişmez. Hangi noktanın "en iyi" olduğu bir tanım sorusudur. Bu ders dört tanımı karşılaştırır: 3B uzaklık (orta nokta), cebirsel hata (DLT), yeniden izdüşüm hatası (optimal, Hartley-Sturm) ve doğrusal olmayan en küçük kareler. Sonra hatanın geometriye, özellikle üçgenleme açısına nasıl bağlı olduğunu türetir.

### Sezgi

İki kamera bir noktaya bakıyor. Her piksel kamera merkezinden çıkan bir ışın verir. Gürültüsüz dünyada iki ışın noktada kesişir. Piksel bir parça kayarsa ışın da döner. Uzayda iki doğru genelde kesişmez: biri diğerinin üstünden geçer. Bu tür doğrulara aykırı doğru (skew lines) denir. Aykırı iki doğru arasında tek bir en kısa doğru parçası vardır. Bu parçanın orta noktası, en basit kestirimdir (Şekil 1).

![İki kameranın ışınları gürültü yüzünden kesişmez; en kısa parça ve orta noktası](gorsel/k4-sek-01.png)

*Şekil 1. Gürültüde iki ışın (mavi ve turuncu) aykırı doğrulardır. Solda kamera merkezleri c₀, c₁ ve aralarındaki üçgenleme açısı θ. Sağda kesişme bölgesinin büyütülmüş, perspektif çizimi: turuncu ışın mavinin arkasından geçer (boşluk). İki ışına da dik olan en kısa parça q₀q₁'dir; orta noktası p, orta nokta yönteminin kestirimidir. Ölçekler temsilidir.*

İkinci sezgi açıyla ilgilidir. Her ışının çevresinde bir belirsizlik kaması vardır: piksel ±1 kayarsa ışın küçük bir açıyla döner. İki kamanın kesişimi bir eşkenar dörtgendir. İki ışın arasındaki açı (üçgenleme açısı) küçükse dörtgen derinlik yönünde çok uzar. Açı büyükse dörtgen toplu kalır (Şekil 2). Bu yüzden birbirine çok yakın iki kamera derinliği kötü ölçer. Matematik bölümünde bu uzamanın oranını, 1/sin(*θ*/2)'yi, türeteceğiz.

![Küçük ve büyük üçgenleme açısında belirsizlik dörtgeni](gorsel/k4-sek-02.png)

*Şekil 2. Her kamera ışını, pikselin ±δ kaymasıyla bir kama çizer (ince çizgiler). İki kamanın kesişimi noktanın olası yeridir. Solda taban çizgisi B küçük, üçgenleme açısı küçük: dörtgen (turuncu) derinlik yönünde genişliğinin yaklaşık 7 katıdır. Sağda B büyük, açı büyük: dörtgen (yeşil) toplu. Yanal genişlik iki durumda da benzerdir.*

Üçüncü sezgi: gürültü ışınları ıraksatabilir. Nokta çok uzaksa iki ışın neredeyse paraleldir. Küçük bir gürültü onları birbirinden uzaklaştırır. Iraksayan ışınların "kesişimi" kameraların arkasında kalır (Şekil 3). Bu fiziksel olarak olanaksızdır. Doğru yorum: nokta çok uzaktadır, sonsuzdaki noktaya yakındır. Homojen koordinat bu durumu *W* = 0 ile yazabilir.

![Iraksayan ışınların kesişimi kameraların arkasında kalır](gorsel/k4-sek-03.png)

*Şekil 3. Uzak bir noktanın iki ışını gürültüyle ıraksar (mavi ve turuncu). Geriye uzatılınca (kesikli) kameraların arkasında kesişirler. DLT bu noktayı verir; kiralite denetimi onu yakalar. SZ §7.1'in önerisi: böyle noktaları sonsuzdaki düzleme koy, *W* = 0 yap; yani yalnız yönü tut (yeşil ok).*

### Matematik: adım adım

Gösterim. *j*. kamera *P*ⱼ = *K*ⱼ[*R*ⱼ| *t*ⱼ], merkezi *c*ⱼ = −*R*ⱼᵀ*t*ⱼ (SZ (2.55)-(2.56)). 3B nokta *p* = (*X*, *Y*, *Z*), homojen biçimi *X̃* = (*X*, *Y*, *Z*, *W*); *W* = 1 sıradan noktadır. Ölçülen piksel *x*ⱼ = (*x*ⱼ, *y*ⱼ), homojen *x̃*ⱼ = (*x*ⱼ, *y*ⱼ, 1). *P*ⱼ'nin satırları *p*ⱼ¹ᵀ, *p*ⱼ²ᵀ, *p*ⱼ³ᵀ. "∼" ölçeğe kadar eşitliktir. Kaynak: Szeliski (SZ) §7.1, 2010 taslağı, s. 345-347; denklem numaraları SZ'nindir.

#### 1. Problem ve gürültüde ışınların kesişmemesi

**Problem** (SZ §7.1). Kameralar {*P*ⱼ} biliniyor. Aynı 3B noktanın görüntüleri {*x*ⱼ} ölçülmüş. *p*'yi bul. Bu, poz kestiriminin (SZ §6.2) tersidir: orada noktalar bilinir, kamera aranır.

**İddia.** Ölçümler gürültülüyse iki ışın neredeyse hiç kesişmez.

![Türetme kartı: 1. Problem ve gürültüde ışınların kesişmemesi](gorsel/k4-tur-01.png)

*Türetme kartı: Problem ve gürültüde ışınların kesişmemesi (adımlar numaralı).*

Sonuç: "kesişim" yoktur; bir ölçüt seçip onu en küçükleyen noktayı aramak gerekir. Kod (2. bölüm): *σ* = 0,5 piksel gürültüde iki ışın arası uzaklığın medyanı 3,68 mm, *σ* = 2'de 15,5 mm.

**Önemli bir istisna.** Gürültünün epipolar doğru boyunca olan bileşeni koşulu bozmaz. Bu bileşen ışınları aynı düzlemde tutar; ışınlar yine kesişir ama yanlış derinlikte. Bu hata hiçbir üçgenleme yöntemiyle fark edilemez (Alıştırma 1).

#### 2. Orta nokta yöntemi

SZ §7.1'in ilk yöntemi: bütün ışınlara en yakın 3B noktayı bul.

![Türetme kartı: 2. Orta nokta yöntemi](gorsel/k4-tur-02.png)

*Türetme kartı: Orta nokta yöntemi (adımlar numaralı).*

**İki ışında orta nokta teoremi.** İki ışın için (7.4)'ün çözümü, ortak dik parçanın orta noktasıdır. İspat: en küçük noktada *q*₀, *q*₁, *p*'nin ışınlar üstündeki dik izdüşümleridir; yani *p* − *q*₀ ⊥ *v̂*₀ ve *p* − *q*₁ ⊥ *v̂*₁. 6. adımdaki gradyan koşulu *M*₀(*p* − *c*₀) + *M*₁(*p* − *c*₁) = 0, yani (*p* − *q*₀) + (*p* − *q*₁) = 0'dır. Buradan *p* = (*q*₀ + *q*₁)/2. Ayrıca *q*₀ − *q*₁ = 2(*q*₀ − *p*), *v̂*₀'a diktir; *q*₀ − *q*₁ = 2(*p* − *q*₁), *v̂*₁'e diktir. Demek ki *q*₀*q*₁ iki ışına da diktir: ortak dik parçadır. ∎

**İki ışın için kapalı biçim.** Hesap kolaylığı için yönler birim olmak zorunda değildir. *w*₀ = *c*₀ − *c*₁ olsun. *g*(*s*, *u*) = ‖*w*₀ + *sv*₀ − *uv*₁‖²'yi en küçükle. Kısaltmalar: *a* = *v*₀·*v*₀, *b* = *v*₀·*v*₁, *c* = *v*₁·*v*₁, *d* = *v*₀·*w*₀, *e* = *v*₁·*w*₀.

- ∂*g*/∂*s* = 2*v*₀·(*w*₀ + *sv*₀ − *uv*₁) = 0 ⇒ *as* − *bu* = −*d*.
- ∂*g*/∂*u* = −2*v*₁·(*w*₀ + *sv*₀ − *uv*₁) = 0 ⇒ *bs* − *cu* = −*e*.
- Cramer kuralı (determinant *b*² − *ac*): *s* = (*be* − *cd*)/(*ac* − *b*²), *u* = (*ae* − *bd*)/(*ac* − *b*²). *ac* − *b*² = ‖*v*₀‖²‖*v*₁‖² − (*v*₀·*v*₁)² = ‖*v*₀×*v*₁‖² (Lagrange özdeşliği); ışınlar paralel değilse sıfırdan büyüktür.
- *q*₀ = *c*₀ + *sv*₀, *q*₁ = *c*₁ + *uv*₁, *p* = (*q*₀ + *q*₁)/2.

**Zayıf yanı.** Orta nokta 3B uzaklığı en küçükler. Uzak bir kameranın açısal hatası noktada büyük bir 3B sapma üretir. Yöntem bu sapmayı yakın kameranın küçük sapmasıyla aynı ağırlıkta tartar. SZ §7.1: kameralardan bazıları noktaya ötekilerden çok yakınsa ölçüm denklemlerinin artığını en küçüklemek "önemli ölçüde daha iyi" sonuç verebilir. Kod (6. bölüm): 2 m ve 20 m uzaklıktaki iki kamerada orta nokta RMSE 23,39 mm, doğrusal olmayan yöntem 21,21 mm.

> **Sonuç: orta nokta.** *p* = (Σⱼ *M*ⱼ)⁻¹ Σⱼ *M*ⱼ*c*ⱼ, *M*ⱼ = *I* − *v̂*ⱼ*v̂*ⱼᵀ (SZ (7.4)). İki ışında ortak dik parçanın orta noktasıdır. Kalibre (*K* bilinen) kamera ister; 3B uzaklığı en küçükler, yeniden izdüşüm hatasını değil.

#### 3. Doğrusal DLT üçgenlemesi: *x̃*×*PX̃* = 0

SZ (7.5)-(7.6) ölçüm denklemleridir (Sutherland 1974):

![Formül: x_j = \frac{p_j^{1\top}\tilde X}{p_j^{3\top}\tilde X}, \qquad y_j = \frac{p_j^{2\top}\tilde X}{p_j^{3\top}\tilde X}.](gorsel/k4-form-01.png)

Bunlar *X̃*'te doğrusal değildir (bölme var). DLT (doğrudan doğrusal dönüşüm; Ders 4.3'teki homografi DLT'si ile aynı fikir) paydaları çarparak doğrusal denklem elde eder.

![Türetme kartı: 3. Doğrusal DLT üçgenlemesi: x̃×PX̃ = 0](gorsel/k4-tur-03.png)

*Türetme kartı: Doğrusal DLT üçgenlemesi: x̃×PX̃ = 0 (adımlar numaralı).*

**DLT ne en küçükler?** 4. adımdaki satırın artığına bak. *x̂* = *a*₁/*a*₃ noktanın izdüşümüdür. Artık *x* *a*₃ − *a*₁ = *a*₃(*x* − *x̂*). Yani her satırın artığı, piksel hatasının *a*₃ ile çarpımıdır. *P* = *K*[*R*| *t*] ve *W* = 1 için *a*₃, noktanın o kameradaki derinliğidir (Ders 4.1, Konu 1: payda `Z_c`'dir). Sonuç: DLT, derinlikle ağırlıklandırılmış bir yeniden izdüşüm hatası en küçükler; üstelik ‖*X̃*‖ = 1 ölçeği de bu ağırlığı değiştirir. Buna cebirsel hata (algebraic error) denir. Geometrik anlamı zayıftır ama çözümü kapalı ve hızlıdır.

**Normalleştirme.** Piksel koordinatları yüzlerce, *p*³'ün elemanları 1 düzeyindedir. *A*'nın sütunları çok farklı ölçekte olabilir. Ders 4.3 ve Konu 2'deki Hartley normalleştirmesi burada da kullanılabilir. Basit bir yol: *K*⁻¹ uygulanmış (normalleştirilmiş) koordinatlarla ve *P* = [*R*| *t*] ile çalışmak. Kodda (3. bölüm) iki biçim aynı ortalama hatayı verdi (37,614 mm); bu sahnede koşul yeterince iyidir.

> **Sonuç: DLT üçgenlemesi.** Her görüntü iki satır: *x* *p*³ᵀ − *p*¹ᵀ, *y* *p*³ᵀ − *p*²ᵀ. *AX̃* = 0, ‖*X̃*‖ = 1; çözüm *V*'nin son sütunu. En küçüklenen şey cebirsel hatadır: derinlikle ağırlıklı piksel hatası.

#### 4. Homojen ve homojen olmayan çözüm

SZ §7.1 iki yolu karşılaştırır.

- **Homojen.** *X̃* = (*X*, *Y*, *Z*, *W*) dört bilinmeyen; ‖*X̃*‖ = 1; SVD (3. bölüm).
- **Homojen olmayan.** *W* = 1 koy. *A* = [*A*₃| *a*₄] diye böl (*A*₃: ilk üç sütun). Denklem *A*₃*p* + *a*₄ = 0 olur: 4 denklem, 3 bilinmeyen. Sıradan doğrusal en küçük kareler: minₚ ‖*A*₃*p* + *a*₄‖². Gradyan sıfır: *A*₃ᵀ*A*₃ *p* = −*A*₃ᵀ*a*₄ (normal denklemler).

İki yöntem farklı fonksiyonu en küçükler. Homojen olmayanda *W* = 1 sabittir; homojende ölçek ‖*X̃*‖ = 1 ile bağlanır. Gürültüde iki çözüm biraz farklıdır (elle örnek: 4,987531 ile 4,999406).

**Uzak noktada ne olur?** Nokta yön *d* boyunca uzaklaşsın: *p* = *c* + *D* *d*, *D* → ∞. Homojen biçim (*c* + *Dd*, 1) ∼ (*c*/*D* + *d*, 1/*D*) → (*d*, 0). Sınır, sonsuzdaki noktadır (Ders 4.1, Konu 1). Gürültüsüz veride *A*(*d*, 0)ᵀ = 0, yani *A*₃*d* = 0: *A*₃'ün sıfır uzayı vardır, *A*₃ tekildir. Sonlu ama çok uzak noktada *A*₃ tekilliğe yaklaşır; koşul sayısı uzaklıkla büyür. SZ §7.1: "*W* = 1 koyarsak ... sistem tekil ya da kötü koşullu olabilir, örneğin bütün ışınlar paralelse". Homojen çözümde böyle bir sorun yoktur: (*d*, 0) da birim vektördür ve SVD onu doğrudan verir.

Kod (4. bölüm, gürültüsüz): *A*₃'ün koşul sayısı 10 m'de 1,01×10¹, 10⁷ m'de 1,01×10⁷; sonsuzdaki noktada 1,39×10¹⁶ (sayısal tekil). Sonsuzdaki noktada *W* = 1 çözümü anlamsız bir nokta verdi (‖*p*‖ = 2,08, yön hatası 0,207°). Homojen çözüm *W*/‖*X̃*‖ = 8,6×10⁻¹⁷ ve sıfır yön hatası verdi.

> **Sonuç: homojen tercih edilir.** Uzaklığı çok değişen noktalarda homojen gösterim kullan (SZ §7.1). *W* = 1, sonsuzdaki noktayı gösteremez ve uzak noktada kötü koşulludur. İki yöntem de cebirsel hata en küçükler; doğrusal olmayan en küçükleme her ikisinden de iyidir (SZ §7.1).

#### 5. Optimal üçgenleme: Hartley-Sturm

**Hangi hata doğru hatadır?** Gürültü modeli: her piksel ölçümü gerçek izdüşüme bağımsız, eşit varyanslı Gauss gürültüsü eklenerek oluşur: *x*ⱼ = *x̂*ⱼ + *n*ⱼ, *n*ⱼ ∼ Normal(0, *σ*²*I*). Olabilirlik ∏ⱼ exp(−‖*x*ⱼ − *x̂*ⱼ‖²/(2*σ*²)). Logaritması alınıp işaret çevrilince en çok olabilirlik (ML) kestirimi şunu en küçükler:

![Formül: \min_{p}\ \sum_j \|x_j - \pi(P_j, p)\|^2,](gorsel/k4-form-02.png)

*π* izdüşüm fonksiyonudur (SZ (7.5)-(7.6)). Buna yeniden izdüşüm hatası (reprojection error) denir. SZ §7.1: iki görüntüde bu hatayı tam en küçükleyen nokta, altıncı derece bir denklemin çözümüyle bulunur (Hartley ve Sturm 1997). Aşağıdaki türetme bu fikri adım adım kurar.

![Türetme kartı: 5. Optimal üçgenleme: Hartley-Sturm](gorsel/k4-tur-04.png)

*Türetme kartı: Optimal üçgenleme: Hartley-Sturm (adımlar numaralı).*

**Doğrulama.** OpenCV bu yöntemi `cv2.correctMatches(F, x0, x1)` adıyla sunar (belgesi "Optimal Triangulation Method" der ve Hartley-Zisserman kitabına gönderir). Kod (3. bölüm): 1000 noktada kendi uygulamamız ile `correctMatches` arasındaki en büyük fark 6,26×10⁻¹⁰ piksel. Düzeltilmiş çiftlerin epipolar uzaklığı en çok 1,74×10⁻¹³ piksel. Aynı noktalar LM ile (SZ (7.5)-(7.6)'nın doğrusal olmayan en küçüklemesi) bulunan noktadan en çok 1,6×10⁻⁵ mm farklı. Optimal maliyet 1000 noktanın hepsinde DLT maliyetinden küçük ya da ona eşit.

**İkiden çok görüntüde** böyle kapalı bir çözüm yoktur. Yeniden izdüşüm hatası doğrusal olmayan en küçük kareler ile (Gauss-Newton ya da Levenberg-Marquardt; SZ §6.1.3 (6.14), (6.23); Ders 4.3) en küçüklenir; başlangıç DLT'dir. SZ §7.1: hangi gösterim seçilirse seçilsin, (7.5)-(7.6)'nın doğrusal olmayan en küçüklemesi doğrusal yöntemden iyidir.

> **Sonuç: optimal üçgenleme.** Gauss gürültüsünde ML kestirimi yeniden izdüşüm hatasını en küçükler. İki görüntüde problem, epipolar doğru demetinin tek parametresi *t*'ye iner; *s*′(*t*) = 0 altıncı derece *g*(*t*) polinomudur. Gerçek kökler ve *t* = ∞ denenir; en iyi *t*'nin doğrularında en yakın noktalar düzeltilmiş çifttir.

#### 6. Üçgenleme açısı ve derinlik belirsizliği

**Kurulum.** İki kamera noktadan aynı *R* uzaklığındadır ve ikisi de noktaya bakar (nokta iki görüntünün de ana noktasındadır). İki ışın arasındaki açı *θ*'dır. Noktadan geçen, iki kameraya eşit uzaklıktaki doğrultu açıortaydır; derinlik bu doğrultudadır. Her pikselde bağımsız, *σ* standart sapmalı gürültü vardır. Odak uzaklığı *f* pikseldir.

![Türetme kartı: 6. Üçgenleme açısı ve derinlik belirsizliği](gorsel/k4-tur-05.png)

*Türetme kartı: Üçgenleme açısı ve derinlik belirsizliği (adımlar numaralı).*

**Taban çizgisi/derinlik oranı.** Kurulumda taban çizgisi *B* = 2*R* sin(*θ*/2), noktanın taban çizgisine uzaklığı *Z* = *R* cos(*θ*/2). Oran *B*/*Z* = 2 tan(*θ*/2). Küçük açıda *θ* ≈ *B*/*Z*, *R* ≈ *Z* ve

![Formül: \sigma_z \approx \frac{\sqrt2\,Z\,\sigma}{f\,\theta} \approx \frac{\sqrt2\,Z^2\sigma}{fB}.](gorsel/k4-form-03.png)

Derinlik hatası uzaklığın karesiyle büyür, taban çizgisiyle küçülür. Bu ilişki Konu 5'te düzeltilmiş stereo için Δ*Z* ≈ *Z*²Δ*d*/(*fB*) biçiminde ayrıca türetilecek; √2, iki pikselin bağımsız gürültüsünden gelir (Δ*d*'nin standart sapması √2 *σ*).

**Kötü koşullu durum.** *θ* → 0'da iki ışın aynı doğruya yaklaşır. *A*'nın iki kameradan gelen satırları neredeyse aynı düzlemi tanımlar; *A*'nın sıfır uzayı iki boyutlu olmaya yaklaşır. Bunun ölçüsü, *A*'nın sondan bir önceki tekil değerinin en büyüğe oranıdır, *σ*₃/*σ*₁. Kodda (5. bölüm, satırları birim boya ölçeklenmiş normalleştirilmiş *A*) bu oran *θ* ≤ 90°'de dört basamağa kadar sin(*θ*/2)'ye eşit çıktı: 1°'de 0,0087, 90°'de 0,7071. Oran sıfıra gittikçe gürültü *X̃*'i sıfır uzayına yakın iki boyutlu düzlemde serbestçe kaydırır: derinlik belirlenemez.

Kod (5. bölüm, *R* = 10 m, *f* = 1000 px, *σ* = 0,5 px, 4000 deneme): *θ* ≥ 5°'de ölçülen `σ_z` formülden en çok %1,7 sapar. *θ* = 1°'de DLT'nin ölçülen `σ_z`'si 586,8 mm, formül 405,2 mm'dir. Aynı gürültüde orta nokta 410,0 mm verir; formüle eşittir.

**1°'de DLT neden sapar?** Formül epipolar düzlem içindeki gürültüyü ele alır (görüntü *x*'i). Küçük açıda *A* neredeyse iki boyutlu sıfır uzayına sahiptir. DLT'nin cebirsel hatası, epipolar düzleme dik gürültüde (görüntü *y*'si) çözümü bu uzay boyunca, derinlik yönünde kaydırır. Kod bunu gürültüyü yönüne göre ayırarak gösterir (5. bölüm, ayrı üreteç, 4000 deneme):

- Yalnız *x* gürültüsü: DLT 410,5 mm, orta nokta 410,5 mm. İkisi formüle eşittir.
- Yalnız *y* gürültüsü: formüle göre derinlik hatası olmamalı. Orta nokta 23,6 mm verir. DLT'nin standart sapması 352,3 mm, sağlam ölçüsü (MAD) 11,8 mm'dir: çoğu kestirim iyidir, seyrek kestirimler derinlik yönünde çok uzağa kayar.
- Tam gürültü: orta nokta 409-412 mm, formüle eşittir. DLT'nin standart sapması tohuma göre çok değişir: 1273,4; 560,3; 554,8 mm. Bu yüzden 586,8 mm kararlı bir sayı değildir.

Sonuç: 1°'deki fazlalık formülün değil, DLT'nin cebirsel hatasının sonucudur. Orta nokta ve yalnız *x* gürültüsü formülü verir.

> **Sonuç: açı ve derinlik.** `σ_z = Rσ/(f√2 sin(θ/2))`, *σ*ₓ = *Rσ*/(*f*√2 cos(*θ*/2)). Küçük açıda `σ_z ≈ √2Z^2 σ/(fB)`. Açı birkaç dereceden küçükse üçgenleme kötü koşulludur; derinlik hatası büyür. DLT'de ayrıca epipolar düzleme dik gürültü seyrek büyük derinlik kaymaları üretir; DLT kestiriminin dağılımı Gauss olmaktan çıkar.

#### 7. Çok görüntülü üçgenleme

*N* kamera aynı noktayı görür. Üç yöntem de doğrudan genişler:

- **Orta nokta.** SZ (7.4) zaten *N* ışın içindir.
- **DLT.** *A* 2*N*×4 olur; çözüm yine *V*'nin son sütunu. *N* ≥ 2 görüntüde sistem fazla belirlidir.
- **Doğrusal olmayan EKK.** Σⱼ₌₁ᴺ ‖*x*ⱼ − *π*(*P*ⱼ, *p*)‖², 3 bilinmeyenli Levenberg-Marquardt. DLT ile başlatılır.

**Görüntü sayısı ile hata.** *N* bağımsız ölçümün ortalaması, varyansı kabaca 1/*N* ile küçültür; RMSE 1/√*N* ile düşer. Ama bu derste kameralar aynı 80° yayın üstüne dizildi: *N* arttıkça yeni kameralar arayı doldurur; geometri iyileşmez. Kod (6. bölüm, 6 m, *σ* = 1 px): RMSE *N* = 2'de 9,66 mm, *N* = 20'de 3,96 mm; düşüş 1/√(10) = 0,32 değil 0,41 oranında. Kameralar eşit uzaklıkta ve noktaya bakarken üç yöntem neredeyse aynı sonucu verdi. Uzaklıklar çok farklıysa (2 m ve 20 m) doğrusal olmayan yöntem açıkça öndedir (21,21 mm; orta nokta 23,39 mm; DLT 23,40 mm).

Büyük ölçekte (SfM) bütün noktalar ve kameralar birlikte iyileştirilir: demet ayarı (Ders 4.5). Üçgenleme orada başlangıç değerini verir.

#### 8. Kiralite denetimi ve sonsuzdaki noktalar

Kiralite (cheirality): noktanın kameraların önünde olması (SZ §7.1; Hartley 1998). Üçgenleme cebiri bunu zorlamaz; ışınlar doğrudur, yarı doğru değil.

![Türetme kartı: 8. Kiralite denetimi ve sonsuzdaki noktalar](gorsel/k4-tur-06.png)

*Türetme kartı: Kiralite denetimi ve sonsuzdaki noktalar (adımlar numaralı).*

Kod (7. bölüm): 2 m taban çizgisi, 2000 m uzaktaki nokta, *σ* = 1 px. 2000 denemenin 476'sında DLT kestirimi iki kameranın da arkasında kaldı; bu noktaların yönü gerçek yönün tam tersiydi (medyan 180,0°). *W* = 0 kuralıyla yön hatası medyanı 0,0468°'ye indi. SVD işareti testi: *X̃* ve −*X̃* için test aynı sonucu (+1) verdi.

> **Sonuç: kiralite.** Önde olma testi: (*PX̃*)₃ *W* det *M* > 0; SVD işaretinden bağımsızdır. İki kameranın da arkasında kalan nokta, ıraksayan ışınların işaretidir; *W* = 0 ile sonsuzdaki yön olarak tutulabilir.

#### 9. `cv2.triangulatePoints`

İmza: `points4D = cv2.triangulatePoints(projMatr1, projMatr2, projPoints1, projPoints2)` (OCV calib3d).

- **Kameralar.** İki 3×4 izdüşüm matrisi. Piksel koordinatı veriliyorsa *P* = *K*[*R*| *t*]. `undistortPoints` çıktısı (normalleştirilmiş koordinat) veriliyorsa *P* = [*R*| *t*]. İkisi aynı noktayı verir (kodda fark 4,5×10⁻¹⁴ m).
- **Noktalar.** Python'da 2×*N* dizi, kayan noktalı tür. *N*×2 verilirse hata vermez: OpenCV 5.1.0'da 5×2'lik girdi 4×2 çıktı verdi; sonuç anlamsızdır.
- **Çıktı.** 4×*N* homojen noktalar. Öklid nokta için ilk üç satır dördüncü satıra bölünür: `X = (P4[:3] / P4[3]).T`.
- **Yöntem.** Homojen DLT; kendi DLT'mizle farkı 4,49×10⁻¹⁴ m. Optimal değildir. İki görüntüde optimal sonuç için önce `cv2.correctMatches` uygulanır.
- **Bozulma.** İşlev lens bozulmasını bilmez. Önce `cv2.undistortPoints` (Ders 4.1, Konu 2) uygulanır.
- **Tür.** `float32` girdi, 10⁻⁶ m düzeyinde fark getirdi (kodda 2,55×10⁻⁶ m). `float64` kullan.
- **Stereo düzeltme.** Belgeye göre `stereoRectify`'ın *P*₁, *P*₂ matrisleri verilirse sonuç, birinci kameranın düzeltilmiş koordinat sistemindedir (Konu 5).

### Elle örnek: iki kamera, bir piksellik hata

Bu derste kamera karesi yerine sentetik sahne kullanılır; gerçek nokta bilindiği için her yöntemin hatası ölçülür. Sayılar küçük tutuldu: *f* = 100 piksel, ana nokta orijinde.

#### Adım 1: kameralar ve gerçek görüntüler

- *K* = diag(100, 100, 1). Kamera 0: *R* = *I*, *t* = 0, merkez *c*₀ = (0, 0, 0). Kamera 1: *R* = *I*, merkez *c*₁ = (1, 0, 0), *t* = −*Rc*₁ = (−1, 0, 0). Taban çizgisi 1 birim, *x* yönünde.
- *P*₀ = `[[100, 0, 0, 0], [0, 100, 0, 0], [0, 0, 1, 0]]`, *P*₁ = `[[100, 0, 0, −100], [0, 100, 0, 0], [0, 0, 1, 0]]`.
- Gerçek nokta *p* = (0,5; 0,25; 5). *P*₀*X̃* = (50; 25; 5) ⇒ *x*₀ = (10, 5). *P*₁*X̃* = (50 − 100; 25; 5) = (−50; 25; 5) ⇒ *x*₁ = (−10, 5).
- Ölçüm: *x*₀ = (10, 5), *x*₁ = (−10, 6). İkinci görüntüde *y*'de 1 piksel hata var.

#### Adım 2: ışınlar kesişmiyor

- Yönler: *v*₀ = *K*⁻¹*x̃*₀ = (0,1; 0,05; 1), *v*₁ = *K*⁻¹*x̃*₁ = (−0,1; 0,06; 1).
- Epipolar denetim: bu kurulumda epipolar doğrular yataydır (kameralar yalnız *x*'te ayrık). Kesişme için *y*₀ = *y*₁ gerekir; 5 ≠ 6. Işınlar aykırıdır.

#### Adım 3: orta nokta

- *w*₀ = *c*₀ − *c*₁ = (−1, 0, 0).
- *a* = *v*₀·*v*₀ = 0,01 + 0,0025 + 1 = 1,0125. *b* = *v*₀·*v*₁ = −0,01 + 0,003 + 1 = 0,993. *c* = *v*₁·*v*₁ = 0,01 + 0,0036 + 1 = 1,0136.
- *d* = *v*₀·*w*₀ = −0,1. *e* = *v*₁·*w*₀ = 0,1.
- *ac* − *b*² = 1,026270 − 0,986049 = 0,040221.
- *s* = (*be* − *cd*)/(*ac* − *b*²) = (0,0993 + 0,10136)/0,040221 = 0,20066/0,040221 = 4,988936.
- *u* = (*ae* − *bd*)/(*ac* − *b*²) = (0,10125 + 0,0993)/0,040221 = 0,20055/0,040221 = 4,986201.
- *q*₀ = *sv*₀ = (0,498894; 0,249447; 4,988936). *q*₁ = *c*₁ + *uv*₁ = (1 − 0,498620; 0,299172; 4,986201) = (0,501380; 0,299172; 4,986201).
- Işınlar arası uzaklık ‖*q*₀ − *q*₁‖ = √(0,002486² + 0,049725² + 0,002735²) = 0,049862.
- *p* = (*q*₀ + *q*₁)/2 = (0,500137; 0,274309; 4,987569). Kod, SZ (7.4) ile aynı noktayı 2,1×10⁻¹⁴ farkla verdi.

#### Adım 4: DLT matrisi

Satırlar *x* *p*³ᵀ − *p*¹ᵀ ve *y* *p*³ᵀ − *p*²ᵀ. *p*³ = (0, 0, 1, 0) iki kamerada da.

- Kamera 0, *x*₀ = 10: 10(0, 0, 1, 0) − (100, 0, 0, 0) = (−100, 0, 10, 0).
- Kamera 0, *y*₀ = 5: 5(0, 0, 1, 0) − (0, 100, 0, 0) = (0, −100, 5, 0).
- Kamera 1, *x*₁ = −10: −10(0, 0, 1, 0) − (100, 0, 0, −100) = (−100, 0, −10, 100).
- Kamera 1, *y*₁ = 6: 6(0, 0, 1, 0) − (0, 100, 0, 0) = (0, −100, 6, 0).

![Formül: A = \begin{pmatrix} -100 & 0 & 10 & 0 \\ 0 & -100 & 5 & 0 \\ -100 & 0 & -10 & 100 \\ 0 & -100 & 6 & 0 \end{pmatrix}.](gorsel/k4-form-04.png)

#### Adım 5: homojen olmayan çözüm (*W* = 1)

- *A*₃ ilk üç sütun, −*a*₄ = (0, 0, −100, 0).
- *A*₃ᵀ*A*₃: (1, 1) = 100² + 100² = 20000. (2, 2) = 20000. (3, 3) = 10² + 5² + 10² + 6² = 261. (1, 3) = −100·10 + (−100)(−10) = 0. (2, 3) = −100·5 − 100·6 = −1100. (1, 2) = 0.
- −*A*₃ᵀ*a*₄: 1. sütun (−100)(−100) = 10000; 2. sütun 0; 3. sütun (−10)(−100) = 1000.
- Normal denklemler: 20000*X* = 10000; 20000*Y* − 1100*Z* = 0; −1100*Y* + 261*Z* = 1000.
- *X* = 0,5. İkinciden *Y* = 0,055*Z*. Üçüncüye koy: −60,5*Z* + 261*Z* = 200,5*Z* = 1000 ⇒ *Z* = 4,987531. *Y* = 0,055·4,987531 = 0,274314.
- Sonuç *p* = (0,5; 0,274314; 4,987531).

#### Adım 6: homojen çözüm (SVD)

- *A*ᵀ*A* = `[[20000, 0, 0, −10000], [0, 20000, −1100, 0], [0, −1100, 261, −1000], [−10000, 0, −1000, 10000]]`. Örnek eleman: (3, 4) = 10·0 + 5·0 + (−10)·100 + 6·0 = −1000.
- 4×4 SVD'yi elle yapmayız. Kod: tekil değerler (161,836626; 141,637244; 63,311316; 0,689072). *V*'nin son sütunu *X̃* = (0,097463; 0,053598; 0,974492; 0,194921).
- Böl (kodun tam duyarlıklı bölümü; gösterilen 6 basamaklı sayılarla son basamak farklı çıkabilir): *X* = 0,097463/0,194921 = 0,500012; *Y* = 0,053598/0,194921 = 0,274974; *Z* = 0,974492/0,194921 = 4,999406.
- Artık ‖*AX̃*‖ = 0,689072, en küçük tekil değerdir. En küçük ile sondan bir önceki tekil değer arasında yaklaşık 92 kat fark var: çözüm iyi belirlidir.

#### Adım 7: optimal çözüm (Hartley-Sturm, elle)

- `E = [t]_(×) R`, *t* = (−1, 0, 0): [*t*]× = `[[0, 0, 0], [0, 0, 1], [0, −1, 0]]`. `F = K^(−T) EK^(−1) ∝ [t]_(×)`. Denetim: *x̃*₁ᵀ*Fx̃*₀ = *y*₁ − *y*₀. Kısıt *y*₀ = *y*₁ demektir.
- Öteleme: *T*₀⁻¹ = `[[1, 0, 10], [0, 1, 5], [0, 0, 1]]`, *T*₁⁻ᵀ = `[[1, 0, 0], [0, 1, 0], [−10, 6, 1]]`.
- *FT*₀⁻¹: 1. satır 0; 2. satır *F*'nin 2. satırı (0, 0, 1) çarpı *T*₀⁻¹ = (0, 0, 1); 3. satır −(0, 1, 5) = (0, −1, −5).
- *F*′ = *T*₁⁻ᵀ(*FT*₀⁻¹): 1. ve 2. satır aynı kalır; 3. satır = −10·0 + 6·(0, 0, 1) + (0, −1, −5) = (0, −1, 1). *F*′ = `[[0, 0, 0], [0, 0, 1], [0, −1, 1]]`.
- Epipol: *F*′(1, 0, 0)ᵀ = 0 ve (1, 0, 0)*F*′ = 0. Epipoller zaten *x* ekseninde, sonsuzda: dönme gerekmez, *f*₀ = *f*₁ = 0. Biçimle karşılaştır: *a* = 0, *b* = 1, *c* = −1, *d* = 1.
- Maliyet: *s*(*t*) = *t*² + ((1 − *t*)²)/1. Polinom: *ad* − *bc* = 0 − (1)(−1) = 1; *g*(*t*) = *t*·(1)² − 1·1·1·(1 − *t*) = 2*t* − 1. Kök *t* = 0,5. *f*₀ = 0 olduğundan *s*(∞) = ∞. Bu özel durumda altıncı derece polinom birinci dereceye iner.
- Doğrular: *l*₀ = (0, 1, −0,5), yani ötelenmiş koordinatta *y* = 0,5; *l*₁ = (0, 1, 0,5), yani *y* = −0,5. Geri ötele: *ŷ*₀ = 5 + 0,5 = 5,5, *ŷ*₁ = 6 − 0,5 = 5,5. *x* değişmez.
- Yorum: düzeltilmiş çiftte iki *y* ortalamaya çekilir: *x̂*₀ = (10; 5,5), *x̂*₁ = (−10; 5,5). Kod ve `cv2.correctMatches` aynı çifti verdi.
- Kesişim: disparite 10 − (−10) = 20, *Z* = *fB*/20 = 100/20 = 5; *X* = 10·5/100 = 0,5; *Y* = 5,5·5/100 = 0,275. *p* = (0,5; 0,275; 5). LM aynı noktaya yakınsadı.

#### Adım 8: dört yöntemin karşılaştırması

![Tablo](gorsel/k4-tab-01.png)

Optimal yöntemin artıkları (0; 0,5) ve (0; −0,5)'tir; kare toplamı 0,25 + 0,25 = 0,5. Hiçbir nokta 0,5'ten küçük maliyet veremez: iki *y* ölçümünü aynı *ŷ*'ye çekmenin en ucuz yolu ortalamadır. Gerçek noktaya en yakın olan homojen DLT'dir (0,024981). Bu bir rastlantıdır: tek ölçümde gerçek noktaya uzaklık gürültüye bağlıdır. ML, beklenen hatayı en küçükler; her tek ölçümde değil.

### Kod: dört üçgenleme yöntemi, açı deneyi ve OpenCV

Dosya: `asama-4/kod/0017_ucgenleme.py`. Ortam: Python 3.12, NumPy 2.5.5, SciPy 1.18.1, OpenCV (contrib) 5.1.0, Matplotlib; yalnız CPU, bu makinede yaklaşık yarım dakika ile bir dakika arası (makine yüküne bağlı). Tohum sabit. Bu derste kamera karesi yerine sentetik sahne ve OpenCV örnek görüntüsü (`left01..14.jpg`, `right01..14.jpg`; satranç tahtası stereo çifti) kullanılır. Temel işlevler:

- `bakis(C, hedef, yukari)`: kameranın bir noktaya bakması. *z* ekseni hedefe, *x* = *z*×yukarı, *y* = *z*×*x*; satırlar *R*'yi kurar, *t* = −*RC* (Ders 4.1, Konu 1).
- `dlt_satirlari(P, x)`: 3. bölümün 4. adımındaki iki satır. `dlt` satırları üst üste koyar ve SVD'nin son sağ tekil vektörünü döndürür. `np.linalg.svd` *V*ᵀ döndürür; son satırı *V*'nin son sütunudur.
- `dlt_homojen_olmayan`: *A*₃*p* = −*a*₄, `lstsq` ile.
- `isin` ve `orta_nokta`: SZ §7.1'in *v̂*ⱼ'si ve (7.4).
- `dogrusal_olmayan`: SZ (7.5)-(7.6) artıkları, SciPy `least_squares` ile Levenberg-Marquardt (`method="lm"`).
- `temel_matris`: göreli poz *R* = *R*₁*R*₀ᵀ, *t* = *t*₁ − *Rt*₀; `F = K_1^(−T)[t]_(×) RK_0^(−1)` (Konu 1, 3).
- `hartley_sturm`: 5. bölümün 3-11. adımları. Polinom `np.polynomial.Polynomial` ile kurulur; böylece *g*(*t*)'nin katsayılarını elle açmak gerekmez. `g.roots()` altı kökü verir.

```
"""Ders 0017 — Üçgenleme ile 3B nokta kestirimi.

Bölümler:
  1. Elle örnek: orta nokta, homojen olmayan (W=1) ve homojen DLT, düzeltilmiş çiftte optimal çözüm
  2. Gürültüde ışınlar kesişmez: ışınlar arası en kısa uzaklık
  3. Rastgele sahnede DLT, orta nokta, Hartley-Sturm (kendi kodumuz ve cv2.correctMatches), doğrusal olmayan EKK
  4. Homojen ve homojen olmayan çözüm: uzak noktalar ve sonsuzdaki nokta
  5. Üçgenleme açısı ve derinlik hatası: deney ve formül; taban çizgisi/derinlik oranı; koşul sayısı
  6. Çok görüntülü üçgenleme: görüntü sayısı ve uzaklığı farklı kameralar
  7. Kiralite denetimi ve sonsuzdaki noktalar
  8. cv2.triangulatePoints: girdi biçimi, homojen çıktı, kendi DLT'miz ile karşılaştırma
  9. İki IP kamera: odadaki bir kişinin başının 3B konumu (sentetik, lens bozulmalı)
 10. Gerçek stereo çift (OpenCV örneği left/right): satranç tahtası köşelerinin üçgenlemesi
Bu derste kamera karesi yerine sentetik sahne ve OpenCV örnek görüntüleri kullanılır.
Yalnız CPU, yaklaşık yarım dakika ile bir dakika arası (makine yüküne bağlı). Tohum sabit.
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf
KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri" / "opencv"
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"


def veri_yolu(ad):
    """Örnek dosyanın yolunu döndürür; yoksa indirme adresini yazar ve çıkar."""
    yol = VERI / ad
    if not yol.exists():
        print(f"{yol} yok. İndir: {ADRES}{ad}")
        sys.exit(1)
    return yol


# ---------------------------------------------------------------- kamera araçları (Ders 0001)
def bakis(C, hedef, yukari=(0.0, 0.0, 1.0)):
    """C'deki kamera hedefe baksın. Dünyadan kameraya R ve t = -R C döner.
    Kamera ekseni: z ileri, x sağa, y aşağı (OpenCV kuralı)."""
    C = np.asarray(C, float)
    z = np.asarray(hedef, float) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, yukari)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    return R, -R @ C


def izdusum_matrisi(K, R, t):
    return K @ np.hstack([R, t.reshape(3, 1)])


def izdus(P, X):
    """X: (N, 3) -> (N, 2) piksel."""
    h = np.c_[X, np.ones(len(X))] @ P.T
    return h[:, :2] / h[:, 2:]


# ---------------------------------------------------------------- üçgenleme yöntemleri
def dlt_satirlari(P, x):
    """x~ × (P X) = 0 denkleminin bağımsız iki satırı: x p3 - p1, y p3 - p2."""
    return np.vstack([x[0] * P[2] - P[0], x[1] * P[2] - P[1]])


def dlt(Pler, xler):
    """Homojen DLT: A X = 0, ||X|| = 1. SVD'de V'nin son sütunu. 4 bileşenli X döner."""
    A = np.vstack([dlt_satirlari(P, x) for P, x in zip(Pler, xler)])
    return np.linalg.svd(A)[2][-1]


def dlt_homojen_olmayan(Pler, xler):
    """W = 1 koyup 3 bilinmeyenli doğrusal en küçük kareler: A[:, :3] X = -A[:, 3]."""
    A = np.vstack([dlt_satirlari(P, x) for P, x in zip(Pler, xler)])
    X, *_ = np.linalg.lstsq(A[:, :3], -A[:, 3], rcond=None)
    return X


def isin(K, R, t, x):
    """Pikselin ışını: merkez C = -R^T t, birim yön v = N(R^T K^-1 x~) (SZ §7.1)."""
    v = R.T @ np.linalg.solve(K, np.array([x[0], x[1], 1.0]))
    return -R.T @ t, v / np.linalg.norm(v)


def orta_nokta(merkezler, yonler):
    """SZ (7.4): p = (Σ (I - v v^T))^-1 Σ (I - v v^T) c."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c, v in zip(merkezler, yonler):
        M = np.eye(3) - np.outer(v, v)
        A += M
        b += M @ c
    return np.linalg.solve(A, b)


def yeniden_izdusum_artiklari(X, Pler, xler):
    return np.concatenate([izdus(P, X[None])[0] - x for P, x in zip(Pler, xler)])


def dogrusal_olmayan(X0, Pler, xler):
    """SZ (7.5)-(7.6) artıklarını Levenberg-Marquardt ile en küçükle."""
    r = least_squares(yeniden_izdusum_artiklari, X0, args=(Pler, xler),
                      method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return r.x


def temel_matris(K1, R1, t1, K2, R2, t2):
    """İki kameranın F'si: göreli poz R = R2 R1^T, t = t2 - R t1; E = [t]x R; F = K2^-T E K1^-1."""
    R = R2 @ R1.T
    t = t2 - R @ t1
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(K2).T @ tx @ R @ np.linalg.inv(K1)
    return F / np.linalg.norm(F)


def hartley_sturm(F, x1, x2):
    """Optimal üçgenleme düzeltmesi (Hartley-Sturm 1997): 6. derece polinom.
    x2^T F x1 = 0 koşulunda d(x1, x1')^2 + d(x2, x2')^2'yi en küçükler. Düzeltilmiş çifti döner."""
    T1 = np.array([[1, 0, -x1[0]], [0, 1, -x1[1]], [0, 0, 1.0]])
    T2 = np.array([[1, 0, -x2[0]], [0, 1, -x2[1]], [0, 0, 1.0]])
    F1 = np.linalg.inv(T2).T @ F @ np.linalg.inv(T1)          # iki nokta orijinde
    e1 = np.linalg.svd(F1)[2][-1]                            # F1 e1 = 0
    e2 = np.linalg.svd(F1.T)[2][-1]                          # F1^T e2 = 0
    e1 = e1 / np.hypot(e1[0], e1[1])
    e2 = e2 / np.hypot(e2[0], e2[1])
    R1 = np.array([[e1[0], e1[1], 0], [-e1[1], e1[0], 0], [0, 0, 1.0]])
    R2 = np.array([[e2[0], e2[1], 0], [-e2[1], e2[0], 0], [0, 0, 1.0]])
    F2 = R2 @ F1 @ R1.T                                      # epipoller (1, 0, f)
    f1, f2 = e1[2], e2[2]
    a, b, c, d = F2[1, 1], F2[1, 2], F2[2, 1], F2[2, 2]
    P = np.polynomial.Polynomial
    t = P([0, 1])
    g = t * ((a * t + b) ** 2 + f2 ** 2 * (c * t + d) ** 2) ** 2 \
        - (a * d - b * c) * (1 + f1 ** 2 * t ** 2) ** 2 * (a * t + b) * (c * t + d)
    adaylar = np.real(g.roots())

    def maliyet(tt):
        return tt ** 2 / (1 + f1 ** 2 * tt ** 2) + \
            (c * tt + d) ** 2 / ((a * tt + b) ** 2 + f2 ** 2 * (c * tt + d) ** 2)

    s = [maliyet(tt) for tt in adaylar]
    s_sonsuz = 1 / f1 ** 2 + c ** 2 / (a ** 2 + f2 ** 2 * c ** 2) if f1 != 0 else np.inf
    if s_sonsuz < min(s):
        l1 = np.array([f1, 0, -1.0])
        l2 = np.array([-f2 * c, a, c])
    else:
        tm = adaylar[int(np.argmin(s))]
        l1 = np.array([tm * f1, 1, -tm])
        l2 = np.array([-f2 * (c * tm + d), a * tm + b, c * tm + d])

    def orijine_en_yakin(l):
        return np.array([-l[0] * l[2], -l[1] * l[2], l[0] ** 2 + l[1] ** 2])

    y1 = np.linalg.inv(T1) @ R1.T @ orijine_en_yakin(l1)
    y2 = np.linalg.inv(T2) @ R2.T @ orijine_en_yakin(l2)
    return y1[:2] / y1[2], y2[:2] / y2[2], g.degree(), F2


def oklid(Xh):
    return Xh[:3] / Xh[3]


# ===================================================================== 1. Elle örnek
print("=== 1. Elle örnek ===")
K0 = np.diag([100.0, 100.0, 1.0])                          # f = 100, ana nokta orijinde
R0, t0a = np.eye(3), np.zeros(3)
t0b = np.array([-1.0, 0, 0])                              # ikinci kamera C2 = (1, 0, 0)
P1 = izdusum_matrisi(K0, R0, t0a)
P2 = izdusum_matrisi(K0, R0, t0b)
print("P2 =\n", P2)
Xg = np.array([0.5, 0.25, 5.0])
print("gürültüsüz x1, x2 =", izdus(P1, Xg[None])[0], izdus(P2, Xg[None])[0])
x1 = np.array([10.0, 5.0])
x2 = np.array([-10.0, 6.0])                                # y'de 1 piksel hata
A = np.vstack([dlt_satirlari(P1, x1), dlt_satirlari(P2, x2)])
print("A =\n", A)
# orta nokta (iki ışın, ölçeklenmemiş yönlerle)
c1, c2 = np.zeros(3), np.array([1.0, 0, 0])
v1 = np.linalg.solve(K0, np.r_[x1, 1])
v2 = np.linalg.solve(K0, np.r_[x2, 1])
w0 = c1 - c2
a_, b_, c_, d_, e_ = v1 @ v1, v1 @ v2, v2 @ v2, v1 @ w0, v2 @ w0
pay = a_ * c_ - b_ ** 2
s = (b_ * e_ - c_ * d_) / pay
tt = (a_ * e_ - b_ * d_) / pay
q1, q2 = c1 + s * v1, c2 + tt * v2
print(f"a={a_:.6f} b={b_:.6f} c={c_:.6f} d={d_:.6f} e={e_:.6f} ac-b^2={pay:.6f}")
print(f"s={s:.6f} t={tt:.6f}")
print("q1 =", q1, " q2 =", q2)
print(f"ışınlar arası en kısa uzaklık |q1-q2| = {np.linalg.norm(q1 - q2):.6f}")
p_orta = (q1 + q2) / 2
p_74 = orta_nokta([c1, c2], [v1 / np.linalg.norm(v1), v2 / np.linalg.norm(v2)])
print("orta nokta (q1+q2)/2 =", p_orta, " SZ (7.4) =", p_74,
      f" fark {np.linalg.norm(p_orta - p_74):.1e}")
# homojen olmayan
A3 = A[:, :3]
print("A3^T A3 =\n", A3.T @ A3, "\nA3^T b =", A3.T @ (-A[:, 3]))
X_ho = dlt_homojen_olmayan([P1, P2], [x1, x2])
print("homojen olmayan (W=1) X =", X_ho)
# homojen DLT
U, S, Vt = np.linalg.svd(A)
print("A'nın tekil değerleri =", S)
print("V'nin son sütunu =", Vt[-1], " -> X =", oklid(Vt[-1]))
print(f"||A X~|| = {S[-1]:.6f} (en küçük tekil değer)")
# düzeltilmiş çiftte optimal çözüm: epipolar doğrular yatay, y'ler ortalanır
y_ort = (x1[1] + x2[1]) / 2
X_opt = dlt([P1, P2], [np.array([x1[0], y_ort]), np.array([x2[0], y_ort])])
print("optimal: ortak y =", y_ort, " X =", oklid(X_opt))
F0 = temel_matris(K0, R0, t0a, K0, R0, t0b)
h1, h2, derece, F2 = hartley_sturm(F0, x1, x2)
print("F =\n", F0, "\ndönüştürülmüş F2 =\n", F2)
print("Hartley-Sturm düzeltmesi:", h1, h2, " polinom derecesi", derece)
c1m, c2m = cv2.correctMatches(F0, x1.reshape(1, 1, 2), x2.reshape(1, 1, 2))
print("cv2.correctMatches     :", c1m.ravel(), c2m.ravel())
for ad, X in [("orta nokta", p_orta), ("W=1", X_ho), ("homojen DLT", oklid(Vt[-1])),
              ("optimal", oklid(X_opt))]:
    r = yeniden_izdusum_artiklari(X, [P1, P2], [x1, x2]).reshape(2, 2)
    print(f"{ad:12s}: artıklar kamera1 {r[0]}, kamera2 {r[1]}, "
          f"toplam kare {np.sum(r ** 2):.6f}, 3B hata {np.linalg.norm(X - Xg):.6f}")
X_lm = dogrusal_olmayan(oklid(Vt[-1]), [P1, P2], [x1, x2])
print("LM (SZ 7.5-7.6) X =", X_lm)

# ===================================================================== 2. Işınlar kesişmez
print("\n=== 2. Gürültüde ışınlar kesişmez ===")
rng = np.random.default_rng(0)
Kc = np.array([[1000.0, 0, 640], [0, 1000, 360], [0, 0, 1]])
Ra, ta = bakis([-1, -8, 1.5], [0, 0, 1])
Rb, tb = bakis([1, -8, 1.5], [0, 0, 1])
Pa, Pb = izdusum_matrisi(Kc, Ra, ta), izdusum_matrisi(Kc, Rb, tb)
X2 = rng.uniform([-2, -2, 0], [2, 2, 2], size=(1000, 3))
for sigma in [0.0, 0.5, 2.0]:
    ua = izdus(Pa, X2) + rng.normal(0, sigma, (1000, 2))
    ub = izdus(Pb, X2) + rng.normal(0, sigma, (1000, 2))
    uz = []
    for i in range(1000):
        ca, va = isin(Kc, Ra, ta, ua[i])
        cb, vb = isin(Kc, Rb, tb, ub[i])
        n = np.cross(va, vb)
        uz.append(abs((cb - ca) @ n) / np.linalg.norm(n))   # iki doğru arası uzaklık
    print(f"sigma={sigma:.1f} px: ışınlar arası uzaklık medyan {np.median(uz) * 1000:.3f} mm, "
          f"en büyük {np.max(uz) * 1000:.3f} mm")

# ===================================================================== 3. Yöntemlerin karşılaştırması
print("\n=== 3. DLT, orta nokta, Hartley-Sturm, LM (1000 nokta, sigma = 1 px) ===")
Fab = temel_matris(Kc, Ra, ta, Kc, Rb, tb)
ua = izdus(Pa, X2) + rng.normal(0, 1.0, (1000, 2))
ub = izdus(Pb, X2) + rng.normal(0, 1.0, (1000, 2))
sonuc = {k: [] for k in ["orta nokta", "DLT (piksel)", "DLT (normalleştirilmiş)", "Hartley-Sturm", "LM"]}
maliyet = {k: [] for k in sonuc}
hs_cv_fark, hs_lm_fark, epi = [], [], []
Kinv = np.linalg.inv(Kc)
Pa_n, Pb_n = np.hstack([Ra, ta[:, None]]), np.hstack([Rb, tb[:, None]])
cv_a, cv_b = cv2.correctMatches(Fab, ua.reshape(1, -1, 2), ub.reshape(1, -1, 2))
cv_a, cv_b = cv_a.reshape(-1, 2), cv_b.reshape(-1, 2)
for i in range(1000):
    xa, xb = ua[i], ub[i]
    ca, va = isin(Kc, Ra, ta, xa)
    cb, vb = isin(Kc, Rb, tb, xb)
    Xs = {"orta nokta": orta_nokta([ca, cb], [va, vb]),
          "DLT (piksel)": oklid(dlt([Pa, Pb], [xa, xb]))}
    na = (Kinv @ np.r_[xa, 1])[:2]
    nb = (Kinv @ np.r_[xb, 1])[:2]
    Xs["DLT (normalleştirilmiş)"] = oklid(dlt([Pa_n, Pb_n], [na, nb]))
    ha, hb, _, _ = hartley_sturm(Fab, xa, xb)
    hs_cv_fark.append(max(np.abs(ha - cv_a[i]).max(), np.abs(hb - cv_b[i]).max()))
    l2 = Fab @ np.r_[ha, 1]                               # ikinci görüntüdeki epipolar doğru
    epi.append(abs(np.r_[hb, 1] @ l2) / np.hypot(l2[0], l2[1]))
    Xs["Hartley-Sturm"] = oklid(dlt([Pa, Pb], [ha, hb]))
    Xs["LM"] = dogrusal_olmayan(Xs["DLT (piksel)"], [Pa, Pb], [xa, xb])
    hs_lm_fark.append(np.linalg.norm(Xs["Hartley-Sturm"] - Xs["LM"]))
    for k, X in Xs.items():
        sonuc[k].append(np.linalg.norm(X - X2[i]))
        maliyet[k].append(np.sum(yeniden_izdusum_artiklari(X, [Pa, Pb], [xa, xb]) ** 2))
for k in sonuc:
    print(f"{k:24s}: 3B hata ortalama {np.mean(sonuc[k]) * 1000:7.3f} mm, "
          f"yeniden izdüşüm kare toplamı ortalama {np.mean(maliyet[k]):.6f} px^2")
print(f"kendi Hartley-Sturm ile cv2.correctMatches en büyük fark: {max(hs_cv_fark):.2e} px "
      f"(eşik 1e-6) -> {'GEÇTİ' if max(hs_cv_fark) < 1e-6 else 'KALDI'}")
print(f"düzeltilmiş çiftin epipolar uzaklığı en büyük: {max(epi):.2e} px")
print(f"Hartley-Sturm ile LM noktası en büyük fark: {max(hs_lm_fark) * 1000:.2e} mm "
      f"(eşik 1e-3 mm) -> {'GEÇTİ' if max(hs_lm_fark) * 1000 < 1e-3 else 'KALDI'}")
fark_hs = np.array(maliyet["Hartley-Sturm"]) - np.array(maliyet["DLT (piksel)"])
print(f"Hartley-Sturm maliyeti <= DLT maliyeti: {np.mean(fark_hs <= 1e-9) * 100:.1f}% nokta")

# ===================================================================== 4. Homojen ve homojen olmayan
print("\n=== 4. Homojen ve homojen olmayan çözüm: uzak noktalar ===")
yon = np.array([0.1, 1.0, 0.05])
yon /= np.linalg.norm(yon)
Cort = (-(Ra.T @ ta) - (Rb.T @ tb)) / 2
print(" uzaklık   | homojen: yön hatası (derece), W/||X~|| | W=1: cond(A3), ||X||, yön hatası (derece)")
for D in [10, 1e3, 1e5, 1e7, np.inf]:
    if np.isinf(D):
        Xh = np.r_[yon, 0.0]                              # sonsuzdaki nokta: W = 0
    else:
        Xh = np.r_[Cort + D * yon, 1.0]
    xa = (Pa @ Xh)[:2] / (Pa @ Xh)[2]
    xb = (Pb @ Xh)[:2] / (Pb @ Xh)[2]
    Xd = dlt([Pa, Pb], [xa, xb])
    Xd = Xd * np.sign(Xd[3]) if abs(Xd[3]) > 1e-12 else Xd
    yon_h = Xd[:3] - (Xd[3] * Cort)
    yon_h /= np.linalg.norm(yon_h)
    hata_h = np.degrees(np.arccos(np.clip(abs(yon_h @ yon), -1, 1)))
    Ah = np.vstack([dlt_satirlari(Pa, xa), dlt_satirlari(Pb, xb)])
    kos = np.linalg.cond(Ah[:, :3])
    Xi = dlt_homojen_olmayan([Pa, Pb], [xa, xb])
    yon_i = (Xi - Cort) / np.linalg.norm(Xi - Cort)
    hata_i = np.degrees(np.arccos(np.clip(yon_i @ yon, -1, 1)))
    print(f" {D:9.0e} | {hata_h:9.2e}, {abs(Xd[3]) / np.linalg.norm(Xd):9.2e}        | "
          f"{kos:9.2e}, {np.linalg.norm(Xi):9.2e}, {hata_i:9.2e}")

# ===================================================================== 5. Açı ve derinlik hatası
print("\n=== 5. Üçgenleme açısı ve derinlik belirsizliği (R = 10 m, f = 1000 px, sigma = 0.5 px) ===")
Rm, fpx, sig, DENEME = 10.0, 1000.0, 0.5, 4000
Kk = np.array([[fpx, 0, 640], [0, fpx, 360], [0, 0, 1]])
acilar = [1, 2, 5, 10, 20, 40, 60, 90, 120, 150]
tablo = []
print(" açı(°)  B/Z     ölçülen sz(mm)  orta n. sz(mm)  formül sz(mm)  ölçülen sx(mm)  formül sx(mm)  s3/s1 (A, norm.)")
for th in acilar:
    yarim = np.radians(th) / 2
    Ca = Rm * np.array([-np.sin(yarim), -np.cos(yarim), 0])
    Cb = Rm * np.array([np.sin(yarim), -np.cos(yarim), 0])
    R1_, t1_ = bakis(Ca, [0, 0, 0])
    R2_, t2_ = bakis(Cb, [0, 0, 0])
    Q1, Q2 = izdusum_matrisi(Kk, R1_, t1_), izdusum_matrisi(Kk, R2_, t2_)
    u1 = izdus(Q1, np.zeros((1, 3)))[0] + rng.normal(0, sig, (DENEME, 2))
    u2 = izdus(Q2, np.zeros((1, 3)))[0] + rng.normal(0, sig, (DENEME, 2))
    E = np.array([oklid(dlt([Q1, Q2], [u1[k], u2[k]])) for k in range(DENEME)])
    sz, sx = E[:, 1].std(), E[:, 0].std()                  # y ekseni = açıortay (derinlik)
    M = np.array([orta_nokta(*zip(isin(Kk, R1_, t1_, u1[k]), isin(Kk, R2_, t2_, u2[k])))
                  for k in range(DENEME)])
    sz_o = M[:, 1].std()                                   # aynı gürültüde orta nokta
    sz_f = Rm * sig / fpx / (np.sqrt(2) * np.sin(yarim))
    sx_f = Rm * sig / fpx / (np.sqrt(2) * np.cos(yarim))
    B, Z = 2 * Rm * np.sin(yarim), Rm * np.cos(yarim)
    An = np.vstack([dlt_satirlari(np.hstack([R1_, t1_[:, None]]), [0, 0]),
                    dlt_satirlari(np.hstack([R2_, t2_[:, None]]), [0, 0])])
    sv = np.linalg.svd(An / np.linalg.norm(An, axis=1, keepdims=True), compute_uv=False)
    tablo.append((th, sz * 1000, sz_f * 1000, sx * 1000, sx_f * 1000, sz_o * 1000))
    print(f" {th:5d}  {B / Z:6.3f}  {sz * 1000:12.2f}  {sz_o * 1000:14.2f}  {sz_f * 1000:12.2f}  "
          f"{sx * 1000:12.2f}  {sx_f * 1000:12.2f}     {sv[2] / sv[0]:.4f}")
oran = [abs(r[1] / r[2] - 1) for r in tablo if r[0] >= 5]
print(f"açı >= 5°: ölçülen/formül sz göreli farkı en büyük {max(oran) * 100:.1f}% (eşik 10%) -> "
      f"{'GEÇTİ' if max(oran) < 0.10 else 'KALDI'}")
# 1°'de DLT neden formülden sapar: gürültüyü yönüne göre ayır. Ayrı üreteç; ana akış değişmez.
# Görüntü x'i epipolar düzlemin (dünya z = 0) içinde, görüntü y'si ona diktir.
yarim = np.radians(1) / 2
R1_, t1_ = bakis(Rm * np.array([-np.sin(yarim), -np.cos(yarim), 0]), [0, 0, 0])
R2_, t2_ = bakis(Rm * np.array([np.sin(yarim), -np.cos(yarim), 0]), [0, 0, 0])
Q1, Q2 = izdusum_matrisi(Kk, R1_, t1_), izdusum_matrisi(Kk, R2_, t2_)
x01, x02 = izdus(Q1, np.zeros((1, 3)))[0], izdus(Q2, np.zeros((1, 3)))[0]
print("1°, gürültü yönüne göre (4000 deneme; MAD = 1,4826·medyan mutlak sapma):")
print("  gürültü                 tohum  DLT sz(mm)  DLT MAD(mm)  orta n. sz(mm)")
for ad, maske, tohumlar in [("tam", (1, 1), (170, 171, 172)), ("yalnız x (düzlem içi)", (1, 0), (170,)),
                            ("yalnız y (düzleme dik)", (0, 1), (170,))]:
    for tohum in tohumlar:
        g = np.random.default_rng(tohum)
        e1 = g.normal(0, sig, (DENEME, 2)) * maske
        e2 = g.normal(0, sig, (DENEME, 2)) * maske
        Ez = np.array([oklid(dlt([Q1, Q2], [x01 + e1[k], x02 + e2[k]]))[1] for k in range(DENEME)])
        Mz = np.array([orta_nokta(*zip(isin(Kk, R1_, t1_, x01 + e1[k]), isin(Kk, R2_, t2_, x02 + e2[k])))[1]
                       for k in range(DENEME)])
        mad = 1.4826 * np.median(np.abs(Ez - np.median(Ez)))
        print(f"  {ad:22s}  {tohum:5d}  {Ez.std() * 1000:10.1f}  {mad * 1000:11.1f}  {Mz.std() * 1000:14.1f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
T = np.array(tablo)
ax[0].loglog(T[:, 0], T[:, 1], "o", label="ölçülen σ_derinlik (DLT)")
ax[0].loglog(T[:, 0], T[:, 5], "x", label="ölçülen σ_derinlik (orta nokta)")
ax[0].loglog(T[:, 0], T[:, 2], "-", label="formül Rσ/(f√2 sin(θ/2))")
ax[0].loglog(T[:, 0], T[:, 3], "s", label="ölçülen σ_yanal")
ax[0].loglog(T[:, 0], T[:, 4], "--", label="formül Rσ/(f√2 cos(θ/2))")
ax[0].set_xlabel("üçgenleme açısı θ (derece)")
ax[0].set_ylabel("standart sapma (mm)")
ax[0].set_title("R = 10 m, f = 1000 px, σ = 0,5 px")
ax[0].grid(True, which="both", alpha=0.3)
ax[0].legend(fontsize=8)
# sağ: 2B dağılım iki açı için
for th, renk in [(5, "C0"), (40, "C1")]:
    yarim = np.radians(th) / 2
    Ca = Rm * np.array([-np.sin(yarim), -np.cos(yarim), 0])
    Cb = Rm * np.array([np.sin(yarim), -np.cos(yarim), 0])
    R1_, t1_ = bakis(Ca, [0, 0, 0])
    R2_, t2_ = bakis(Cb, [0, 0, 0])
    Q1, Q2 = izdusum_matrisi(Kk, R1_, t1_), izdusum_matrisi(Kk, R2_, t2_)
    u1 = izdus(Q1, np.zeros((1, 3)))[0] + rng.normal(0, sig, (800, 2))
    u2 = izdus(Q2, np.zeros((1, 3)))[0] + rng.normal(0, sig, (800, 2))
    E = np.array([oklid(dlt([Q1, Q2], [u1[k], u2[k]])) for k in range(800)])
    ax[1].plot(E[:, 0] * 1000, E[:, 1] * 1000, ".", ms=2, color=renk, label=f"θ = {th}°")
ax[1].set_xlim(-350, 350); ax[1].set_ylim(-350, 350); ax[1].set_aspect("equal")
ax[1].set_xlabel("yanal hata x (mm)")
ax[1].set_ylabel("derinlik hatası (mm, açıortay)")
ax[1].set_title("Kestirim bulutu: küçük açıda derinlik boyunca uzar")
ax[1].legend(markerscale=4, fontsize=8)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0017_aci_hata.png", dpi=110)
plt.close(fig)
print("yazıldı: 0017_aci_hata.png")

# ===================================================================== 6. Çok görüntülü üçgenleme
print("\n=== 6. Çok görüntülü üçgenleme (sigma = 1 px, 500 deneme) ===")
Xh6 = np.array([0.3, -0.2, 1.2])


def kamera_halkasi(n, uzakliklar, rng_):
    kam = []
    for j in range(n):
        aci = np.radians(-40 + 80 * j / max(n - 1, 1))
        C = Xh6 + uzakliklar[j] * np.array([np.sin(aci), -np.cos(aci), 0.15])
        R_, t_ = bakis(C, Xh6 + rng_.normal(0, 0.05, 3))
        kam.append((R_, t_))
    return kam


rng6 = np.random.default_rng(6)
print(" görüntü sayısı | RMSE (mm): orta nokta, DLT, LM")
cok_tablo = []
for n in [2, 3, 5, 10, 20]:
    kam = kamera_halkasi(n, [6.0] * n, rng6)
    Pler = [izdusum_matrisi(Kc, R_, t_) for R_, t_ in kam]
    hata = {"orta": [], "dlt": [], "lm": []}
    for _ in range(500):
        xler = [izdus(P, Xh6[None])[0] + rng6.normal(0, 1.0, 2) for P in Pler]
        ray = [isin(Kc, R_, t_, x) for (R_, t_), x in zip(kam, xler)]
        Xo = orta_nokta([r[0] for r in ray], [r[1] for r in ray])
        Xd = oklid(dlt(Pler, xler))
        Xl = dogrusal_olmayan(Xd, Pler, xler)
        for k, X in zip(["orta", "dlt", "lm"], [Xo, Xd, Xl]):
            hata[k].append(np.sum((X - Xh6) ** 2))
    r = [np.sqrt(np.mean(hata[k])) * 1000 for k in ["orta", "dlt", "lm"]]
    cok_tablo.append((n, *r))
    print(f" {n:14d} | {r[0]:8.3f} {r[1]:8.3f} {r[2]:8.3f}")
print(" uzaklığı farklı iki kamera (2 m ve 20 m, aralarında 80°):")
kam = kamera_halkasi(2, [2.0, 20.0], rng6)
Pler = [izdusum_matrisi(Kc, R_, t_) for R_, t_ in kam]
hata = {"orta": [], "dlt": [], "lm": []}
for _ in range(2000):
    xler = [izdus(P, Xh6[None])[0] + rng6.normal(0, 1.0, 2) for P in Pler]
    ray = [isin(Kc, R_, t_, x) for (R_, t_), x in zip(kam, xler)]
    Xo = orta_nokta([r[0] for r in ray], [r[1] for r in ray])
    Xd = oklid(dlt(Pler, xler))
    Xl = dogrusal_olmayan(Xd, Pler, xler)
    for k, X in zip(["orta", "dlt", "lm"], [Xo, Xd, Xl]):
        hata[k].append(np.sum((X - Xh6) ** 2))
r = [np.sqrt(np.mean(hata[k])) * 1000 for k in ["orta", "dlt", "lm"]]
print(f"   RMSE (mm): orta nokta {r[0]:.3f}, DLT {r[1]:.3f}, LM {r[2]:.3f}")
fig, ax = plt.subplots(figsize=(6, 4))
C6 = np.array(cok_tablo)
for j, ad in enumerate(["orta nokta (7.4)", "DLT", "LM (7.5-7.6)"]):
    ax.loglog(C6[:, 0], C6[:, j + 1], "o-", label=ad)
ax.loglog(C6[:, 0], C6[0, 3] * np.sqrt(2 / C6[:, 0]), "k:", label="1/√n eğimi")
ax.set_xticks([2, 3, 5, 10, 20], ["2", "3", "5", "10", "20"]); ax.minorticks_off()
ax.set_yticks([3, 4, 5, 6, 8, 10], ["3", "4", "5", "6", "8", "10"])
ax.set_xlabel("görüntü sayısı n")
ax.set_ylabel("3B RMSE (mm)")
ax.set_title("Çok görüntülü üçgenleme, uzaklık 6 m, σ = 1 px")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0017_cok_goruntu.png", dpi=110)
plt.close(fig)
print("yazıldı: 0017_cok_goruntu.png")

# ===================================================================== 7. Kiralite
print("\n=== 7. Kiralite ve sonsuzdaki noktalar ===")


def derinlik_isareti(P, Xh):
    """Nokta kameranın önündeyse +. (P X~)_3 * W * sign(det M): X~'nın işaretinden bağımsız."""
    return np.sign((P @ Xh)[2] * Xh[3] * np.linalg.det(P[:, :3]))


Xu = Cort + 2000 * yon                                     # 2000 m uzakta, taban çizgisi 2 m
arkada, yon_hata, ileri_yon_hata = 0, [], []
rng7 = np.random.default_rng(7)
for _ in range(2000):
    xa = izdus(Pa, Xu[None])[0] + rng7.normal(0, 1.0, 2)
    xb = izdus(Pb, Xu[None])[0] + rng7.normal(0, 1.0, 2)
    Xd = dlt([Pa, Pb], [xa, xb])
    isaret = [derinlik_isareti(Pa, Xd), derinlik_isareti(Pb, Xd)]
    if isaret[0] < 0 and isaret[1] < 0:
        arkada += 1
        # SZ §7.1 sezgisi: ıraksayan ışınlar -> W = 0 (sonsuzdaki düzlem)
        va = isin(Kc, Ra, ta, xa)[1]
        vb = isin(Kc, Rb, tb, xb)[1]
        d_ = (va + vb) / np.linalg.norm(va + vb)
        yon_hata.append(np.degrees(np.arccos(np.clip(d_ @ yon, -1, 1))))
        Xd_ileri = Xd * np.sign(Xd[3])
        g = oklid(Xd_ileri) - Cort
        ileri_yon_hata.append(np.degrees(np.arccos(np.clip(g @ yon / np.linalg.norm(g), -1, 1))))
print(f"2000 m uzaktaki nokta, sigma = 1 px: {arkada}/2000 kestirim iki kameranın da arkasında")
print(f"bu noktalarda W=0 yönünün hatası medyan {np.median(yon_hata):.4f}°, "
      f"arkadaki noktanın yönü medyan {np.median(ileri_yon_hata):.1f}°")
Xon = np.array([0.0, 0.0, 1.0])
Xd = dlt([Pa, Pb], [izdus(Pa, Xon[None])[0], izdus(Pb, Xon[None])[0]])
print("SVD işareti keyfi: X~ =", Xd, " -X~ ile işaret testi:",
      derinlik_isareti(Pa, Xd), derinlik_isareti(Pa, -Xd))

# ===================================================================== 8. cv2.triangulatePoints
print("\n=== 8. cv2.triangulatePoints ===")
ua = izdus(Pa, X2) + rng.normal(0, 1.0, (1000, 2))
ub = izdus(Pb, X2) + rng.normal(0, 1.0, (1000, 2))
X4 = cv2.triangulatePoints(Pa, Pb, ua.T.astype(np.float64), ub.T.astype(np.float64))
print("girdi biçimi", ua.T.shape, "çıktı biçimi", X4.shape, "dtype", X4.dtype)
Xcv = (X4[:3] / X4[3]).T
Xbiz = np.array([oklid(dlt([Pa, Pb], [ua[i], ub[i]])) for i in range(1000)])
fark = np.abs(Xcv - Xbiz).max()
print(f"cv2 ile kendi DLT'miz en büyük fark: {fark:.2e} m (eşik 1e-9) -> "
      f"{'GEÇTİ' if fark < 1e-9 else 'KALDI'}")
print("bölmeden önce ilk sütun:", X4[:, 0], " bölünce:", Xcv[0], " gerçek:", X2[0])
X4f = cv2.triangulatePoints(Pa.astype(np.float32), Pb.astype(np.float32),
                            ua.T.astype(np.float32), ub.T.astype(np.float32))
print(f"float32 girdi: en büyük fark {np.abs((X4f[:3] / X4f[3]).T - Xbiz).max():.2e} m")
yanlis = cv2.triangulatePoints(Pa, Pb, ua[:5].astype(np.float64), ub[:5].astype(np.float64))
print("Nx2 (5x2) girdi verilirse çıktı biçimi:", yanlis.shape, "(hata yok, sonuç anlamsız)")
# normalleştirilmiş koordinatlarla: P = [R|t], noktalar undistortPoints çıktısı
na = cv2.undistortPoints(ua.reshape(-1, 1, 2), Kc, None).reshape(-1, 2)
nb = cv2.undistortPoints(ub.reshape(-1, 1, 2), Kc, None).reshape(-1, 2)
X4n = cv2.triangulatePoints(Pa_n, Pb_n, na.T, nb.T)
fark_n = np.abs((X4n[:3] / X4n[3]).T - Xbiz).max()
print(f"normalleştirilmiş koordinat + [R|t] ile piksel + K[R|t] farkı: {fark_n:.2e} m")
print(f"ortalama 3B hata: {np.mean(np.linalg.norm(Xcv - X2, axis=1)) * 1000:.3f} mm")

# ===================================================================== 9. İki IP kamera
print("\n=== 9. İki IP kamera: kişinin başı ===")
Kip = np.array([[1100.0, 0, 960], [0, 1100, 540], [0, 0, 1]])
dist = np.array([-0.30, 0.09, 0.0, 0.0, 0.0])              # geniş açı lens, fıçı bozulması
CA, CB = np.array([0.0, 0.0, 2.8]), np.array([6.0, 0.0, 2.8])
RA, tA = bakis(CA, [3.0, 4.0, 1.0])
RB, tB = bakis(CB, [3.0, 4.0, 1.0])
PA, PB = izdusum_matrisi(Kip, RA, tA), izdusum_matrisi(Kip, RB, tB)
bas = np.array([2.5, 4.0, 1.75])
pA = cv2.projectPoints(bas[None], cv2.Rodrigues(RA)[0], tA, Kip, dist)[0].reshape(2)
pB = cv2.projectPoints(bas[None], cv2.Rodrigues(RB)[0], tB, Kip, dist)[0].reshape(2)
print("baş pikseli A:", pA, " B:", pB)
vA = bas - CA
vB = bas - CB
print(f"taban çizgisi 6 m; A'ya uzaklık {np.linalg.norm(vA):.3f} m, B'ye {np.linalg.norm(vB):.3f} m; "
      f"üçgenleme açısı {np.degrees(np.arccos(vA @ vB / np.linalg.norm(vA) / np.linalg.norm(vB))):.2f}°")
# bozulmayı gidermeden (yanlış) ve giderip (doğru) üçgenle
X_yanlis = cv2.triangulatePoints(PA, PB, pA.reshape(2, 1), pB.reshape(2, 1))
qA = cv2.undistortPoints(pA.reshape(1, 1, 2), Kip, dist, P=Kip).reshape(2)
qB = cv2.undistortPoints(pB.reshape(1, 1, 2), Kip, dist, P=Kip).reshape(2)
X_dogru = cv2.triangulatePoints(PA, PB, qA.reshape(2, 1), qB.reshape(2, 1))
print("bozulma giderilmeden:", (X_yanlis[:3] / X_yanlis[3]).ravel(),
      f"hata {np.linalg.norm((X_yanlis[:3] / X_yanlis[3]).ravel() - bas) * 100:.1f} cm")
print("bozulma giderilince :", (X_dogru[:3] / X_dogru[3]).ravel(),
      f"hata {np.linalg.norm((X_dogru[:3] / X_dogru[3]).ravel() - bas) * 1000:.4f} mm")
bas2 = np.array([5.0, 1.8, 1.7])                           # B'nin altında, A'da görüntü kenarına yakın
p2A = cv2.projectPoints(bas2[None], cv2.Rodrigues(RA)[0], tA, Kip, dist)[0].reshape(2, 1)
p2B = cv2.projectPoints(bas2[None], cv2.Rodrigues(RB)[0], tB, Kip, dist)[0].reshape(2, 1)
X2y = cv2.triangulatePoints(PA, PB, p2A, p2B)
print("kenardaki ikinci kişi: piksel A", p2A.ravel(), " B", p2B.ravel(),
      f"; bozulma giderilmeden hata {np.linalg.norm((X2y[:3] / X2y[3]).ravel() - bas2) * 100:.1f} cm")
rng9 = np.random.default_rng(9)
E9 = []
for _ in range(2000):
    a_ = (pA + rng9.normal(0, 2.0, 2)).reshape(1, 1, 2)    # baş tespitinde 2 px gürültü
    b_ = (pB + rng9.normal(0, 2.0, 2)).reshape(1, 1, 2)
    qa = cv2.undistortPoints(a_, Kip, dist, P=Kip).reshape(2, 1)
    qb = cv2.undistortPoints(b_, Kip, dist, P=Kip).reshape(2, 1)
    Xh = cv2.triangulatePoints(PA, PB, qa, qb)
    E9.append((Xh[:3] / Xh[3]).ravel() - bas)
E9 = np.array(E9)
print("2 px gürültüde standart sapma (cm) X, Y, Z:", E9.std(axis=0) * 100)

# ===================================================================== 10. Gerçek stereo çift
print("\n=== 10. Gerçek stereo çift: OpenCV left/right satranç tahtası ===")
DESEN = (9, 6)
nesne = np.zeros((DESEN[0] * DESEN[1], 3), np.float32)
nesne[:, :2] = np.mgrid[0:DESEN[0], 0:DESEN[1]].T.reshape(-1, 2)   # kare kenarı = 1 birim
kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
nler, sol, sag = [], [], []
for no in [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]:
    gl = cv2.imread(str(veri_yolu(f"left{no:02d}.jpg")), cv2.IMREAD_GRAYSCALE)
    gr = cv2.imread(str(veri_yolu(f"right{no:02d}.jpg")), cv2.IMREAD_GRAYSCALE)
    okl, kl = cv2.findChessboardCorners(gl, DESEN)
    okr, kr = cv2.findChessboardCorners(gr, DESEN)
    if okl and okr:
        sol.append(cv2.cornerSubPix(gl, kl, (11, 11), (-1, -1), kriter))
        sag.append(cv2.cornerSubPix(gr, kr, (11, 11), (-1, -1), kriter))
        nler.append(nesne)
boyut = gl.shape[::-1]
print(f"iki görüntüde de bulunan çift: {len(sol)}")
rmsL, KL, dL, _, _ = cv2.calibrateCamera(nler, sol, boyut, None, None)
rmsR, KR, dR, _, _ = cv2.calibrateCamera(nler, sag, boyut, None, None)
rmsS, _, _, _, _, Rst, Tst, _, _ = cv2.stereoCalibrate(
    nler, sol, sag, KL, dL, KR, dR, boyut, flags=cv2.CALIB_FIX_INTRINSIC)
print(f"RMS sol {rmsL:.3f}, sağ {rmsR:.3f}, stereo {rmsS:.3f} px; "
      f"taban çizgisi |T| = {np.linalg.norm(Tst):.3f} kare")
PL = np.hstack([np.eye(3), np.zeros((3, 1))])
PR = np.hstack([Rst, Tst.reshape(3, 1)])
kenar_dogru, kenar_ham, duzlem, ilk3b = [], [], [], None
for j in range(len(sol)):
    nL = cv2.undistortPoints(sol[j], KL, dL).reshape(-1, 2)
    nR = cv2.undistortPoints(sag[j], KR, dR).reshape(-1, 2)
    Xs = cv2.triangulatePoints(PL, PR, nL.T, nR.T)
    Xs = (Xs[:3] / Xs[3]).T.reshape(DESEN[1], DESEN[0], 3)
    kenar = np.r_[np.linalg.norm(np.diff(Xs, axis=1), axis=2).ravel(),
                  np.linalg.norm(np.diff(Xs, axis=0), axis=2).ravel()]
    kenar_dogru.append(kenar)
    Y = Xs.reshape(-1, 3)
    duzlem.append(np.linalg.svd(Y - Y.mean(0), compute_uv=False)[2] / np.sqrt(len(Y)))
    if j == 0:
        ilk3b = Xs
        derinlik = Xs[..., 2]
    # bozulma giderilmeden, K'li P ile
    Xh = cv2.triangulatePoints(KL @ PL, KR @ PR, sol[j].reshape(-1, 2).T, sag[j].reshape(-1, 2).T)
    Xh = (Xh[:3] / Xh[3]).T.reshape(DESEN[1], DESEN[0], 3)
    kenar_ham.append(np.r_[np.linalg.norm(np.diff(Xh, axis=1), axis=2).ravel(),
                           np.linalg.norm(np.diff(Xh, axis=0), axis=2).ravel()])
kd, kh = np.concatenate(kenar_dogru), np.concatenate(kenar_ham)
print(f"komşu köşe uzaklığı (bozulma giderilmiş): ortalama {kd.mean():.4f}, "
      f"std {kd.std():.4f} kare (gerçek 1)")
print(f"komşu köşe uzaklığı (bozulma giderilmeden): ortalama {kh.mean():.4f}, std {kh.std():.4f} kare")
print(f"düzlemden sapma RMS ortalaması: {np.mean(duzlem):.4f} kare")
print(f"çift 1: derinlik aralığı {derinlik.min():.2f} - {derinlik.max():.2f} kare")
print(f"göreli kenar hatası |ort-1| = {abs(kd.mean() - 1) * 100:.2f}% (eşik 2%) -> "
      f"{'GEÇTİ' if abs(kd.mean() - 1) < 0.02 else 'KALDI'}")
fig = plt.figure(figsize=(10, 4))
a1 = fig.add_subplot(1, 2, 1, projection="3d")
Y = ilk3b.reshape(-1, 3)
a1.scatter(Y[:, 0], Y[:, 2], -Y[:, 1], c=Y[:, 2], cmap="viridis", s=12)
CR = (-Rst.T @ Tst).ravel()                                # sağ kameranın merkezi
a1.scatter([0, CR[0]], [0, CR[2]], [0, -CR[1]], c="r", marker="^", s=40)
a1.set_xlabel("X (kare)")
a1.set_ylabel("Z (derinlik)")
a1.set_zlabel("−Y")
a1.set_title("left01/right01: üçgenlenen 54 köşe\n(kırmızı: kamera merkezleri)")
a2 = fig.add_subplot(1, 2, 2)
a2.hist(kd, bins=40, alpha=0.7, label="bozulma giderilmiş")
a2.hist(kh, bins=40, alpha=0.7, label="bozulma giderilmeden")
a2.axvline(1.0, color="k", ls=":")
a2.set_xlabel("komşu köşe uzaklığı (kare)")
a2.set_ylabel("sayı")
a2.set_title(f"{len(sol)} çift, {len(kd)} kenar")
a2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0017_satranc_3b.png", dpi=110)
plt.close(fig)
print("yazıldı: 0017_satranc_3b.png")
```

Bu makinedeki gerçek çıktı:

```
=== 1. Elle örnek ===
P2 =
 [[ 100.    0.    0. -100.]
 [   0.  100.    0.    0.]
 [   0.    0.    1.    0.]]
gürültüsüz x1, x2 = [10.  5.] [-10.   5.]
A =
 [[-100.    0.   10.    0.]
 [   0. -100.    5.    0.]
 [-100.   -0.  -10.  100.]
 [   0. -100.    6.    0.]]
a=1.012500 b=0.993000 c=1.013600 d=-0.100000 e=0.100000 ac-b^2=0.040221
s=4.988936 t=4.986201
q1 = [0.498894 0.249447 4.988936]  q2 = [0.50138  0.299172 4.986201]
ışınlar arası en kısa uzaklık |q1-q2| = 0.049862
orta nokta (q1+q2)/2 = [0.500137 0.274309 4.987569]  SZ (7.4) = [0.500137 0.274309 4.987569]  fark 2.1e-14
A3^T A3 =
 [[20000.     0.     0.]
 [    0. 20000. -1100.]
 [    0. -1100.   261.]] 
A3^T b = [10000.     0.  1000.]
homojen olmayan (W=1) X = [0.5      0.274314 4.987531]
A'nın tekil değerleri = [161.836626 141.637244  63.311316   0.689072]
V'nin son sütunu = [0.097463 0.053598 0.974492 0.194921]  -> X = [0.500012 0.274974 4.999406]
||A X~|| = 0.689072 (en küçük tekil değer)
optimal: ortak y = 5.5  X = [0.5   0.275 5.   ]
F =
 [[ 0.        0.        0.      ]
 [ 0.        0.        0.707107]
 [ 0.       -0.707107  0.      ]] 
dönüştürülmüş F2 =
 [[ 0.        0.        0.      ]
 [ 0.        0.        0.707107]
 [ 0.       -0.707107  0.707107]]
Hartley-Sturm düzeltmesi: [10.   5.5] [-10.    5.5]  polinom derecesi 1
cv2.correctMatches     : [10.   5.5] [-10.    5.5]
orta nokta  : artıklar kamera1 [0.027666 0.499863], kamera2 [-0.022183 -0.500137], toplam kare 0.501258, 3B hata 0.027304
W=1         : artıklar kamera1 [0.025 0.5  ], kamera2 [-0.025 -0.5  ], toplam kare 0.501250, 3B hata 0.027325
homojen DLT : artıklar kamera1 [0.001425 0.500131], kamera2 [-0.00095  -0.499869], toplam kare 0.500003, 3B hata 0.024981
optimal     : artıklar kamera1 [-0.   0.5], kamera2 [-0.  -0.5], toplam kare 0.500000, 3B hata 0.025000
LM (SZ 7.5-7.6) X = [0.5   0.275 5.   ]

=== 2. Gürültüde ışınlar kesişmez ===
sigma=0.0 px: ışınlar arası uzaklık medyan 0.000 mm, en büyük 0.000 mm
sigma=0.5 px: ışınlar arası uzaklık medyan 3.681 mm, en büyük 17.041 mm
sigma=2.0 px: ışınlar arası uzaklık medyan 15.549 mm, en büyük 74.174 mm

=== 3. DLT, orta nokta, Hartley-Sturm, LM (1000 nokta, sigma = 1 px) ===
orta nokta              : 3B hata ortalama  37.598 mm, yeniden izdüşüm kare toplamı ortalama 0.964191 px^2
DLT (piksel)            : 3B hata ortalama  37.614 mm, yeniden izdüşüm kare toplamı ortalama 0.964419 px^2
DLT (normalleştirilmiş) : 3B hata ortalama  37.614 mm, yeniden izdüşüm kare toplamı ortalama 0.964419 px^2
Hartley-Sturm           : 3B hata ortalama  37.605 mm, yeniden izdüşüm kare toplamı ortalama 0.962784 px^2
LM                      : 3B hata ortalama  37.605 mm, yeniden izdüşüm kare toplamı ortalama 0.962784 px^2
kendi Hartley-Sturm ile cv2.correctMatches en büyük fark: 6.26e-10 px (eşik 1e-6) -> GEÇTİ
düzeltilmiş çiftin epipolar uzaklığı en büyük: 1.74e-13 px
Hartley-Sturm ile LM noktası en büyük fark: 1.63e-05 mm (eşik 1e-3 mm) -> GEÇTİ
Hartley-Sturm maliyeti <= DLT maliyeti: 100.0% nokta

=== 4. Homojen ve homojen olmayan çözüm: uzak noktalar ===
 uzaklık   | homojen: yön hatası (derece), W/||X~|| | W=1: cond(A3), ||X||, yön hatası (derece)
     1e+01 |  0.00e+00,  3.21e-01        |  1.01e+01,  2.95e+00,  0.00e+00
     1e+03 |  0.00e+00,  1.01e-03        |  1.01e+03,  9.92e+02,  0.00e+00
     1e+05 |  0.00e+00,  1.00e-05        |  1.01e+05,  1.00e+05,  0.00e+00
     1e+07 |  0.00e+00,  1.00e-07        |  1.01e+07,  1.00e+07,  0.00e+00
       inf |  0.00e+00,  8.58e-17        |  1.39e+16,  2.08e+00,  2.07e-01

=== 5. Üçgenleme açısı ve derinlik belirsizliği (R = 10 m, f = 1000 px, sigma = 0.5 px) ===
 açı(°)  B/Z     ölçülen sz(mm)  orta n. sz(mm)  formül sz(mm)  ölçülen sx(mm)  formül sx(mm)  s3/s1 (A, norm.)
     1   0.017        586.80          409.98        405.15          3.57          3.54     0.0087
     2   0.035        216.61          207.35        202.58          3.54          3.54     0.0175
     5   0.087         80.49           79.95         81.05          3.52          3.54     0.0436
    10   0.175         40.78           40.71         40.57          3.55          3.55     0.0872
    20   0.353         20.70           20.70         20.36          3.53          3.59     0.1736
    40   0.728         10.38           10.38         10.34          3.78          3.76     0.3420
    60   1.155          7.03            7.03          7.07          4.07          4.08     0.5000
    90   2.000          5.01            5.01          5.00          4.99          5.00     0.7071
   120   3.464          4.14            4.14          4.08          7.18          7.07     0.5000
   150   7.464          3.70            3.70          3.66         13.82         13.66     0.2588
açı >= 5°: ölçülen/formül sz göreli farkı en büyük 1.7% (eşik 10%) -> GEÇTİ
1°, gürültü yönüne göre (4000 deneme; MAD = 1,4826·medyan mutlak sapma):
  gürültü                 tohum  DLT sz(mm)  DLT MAD(mm)  orta n. sz(mm)
  tam                       170      1273.4        485.5           409.2
  tam                       171       560.3        480.1           412.1
  tam                       172       554.8        497.9           410.2
  yalnız x (düzlem içi)     170       410.5        404.6           410.5
  yalnız y (düzleme dik)    170       352.3         11.8            23.6
yazıldı: 0017_aci_hata.png

=== 6. Çok görüntülü üçgenleme (sigma = 1 px, 500 deneme) ===
 görüntü sayısı | RMSE (mm): orta nokta, DLT, LM
              2 |    9.656    9.657    9.656
              3 |    8.575    8.575    8.575
              5 |    7.358    7.358    7.359
             10 |    5.369    5.374    5.365
             20 |    3.955    3.955    3.957
 uzaklığı farklı iki kamera (2 m ve 20 m, aralarında 80°):
   RMSE (mm): orta nokta 23.391, DLT 23.395, LM 21.206
yazıldı: 0017_cok_goruntu.png

=== 7. Kiralite ve sonsuzdaki noktalar ===
2000 m uzaktaki nokta, sigma = 1 px: 476/2000 kestirim iki kameranın da arkasında
bu noktalarda W=0 yönünün hatası medyan 0.0468°, arkadaki noktanın yönü medyan 180.0°
SVD işareti keyfi: X~ = [0.       0.       0.707107 0.707107]  -X~ ile işaret testi: 1.0 1.0

=== 8. cv2.triangulatePoints ===
girdi biçimi (2, 1000) çıktı biçimi (4, 1000) dtype float64
cv2 ile kendi DLT'miz en büyük fark: 4.49e-14 m (eşik 1e-9) -> GEÇTİ
bölmeden önce ilk sütun: [ 0.368284 -0.635306  0.056426  0.676438]  bölünce: [ 0.544446 -0.939193  0.083416]  gerçek: [ 0.547847 -0.920853  0.081947]
float32 girdi: en büyük fark 2.55e-06 m
Nx2 (5x2) girdi verilirse çıktı biçimi: (4, 2) (hata yok, sonuç anlamsız)
normalleştirilmiş koordinat + [R|t] ile piksel + K[R|t] farkı: 4.49e-14 m
ortalama 3B hata: 38.797 mm

=== 9. İki IP kamera: kişinin başı ===
baş pikseli A: [868.538772 401.882178]  B: [878.336084 375.185598]
taban çizgisi 6 m; A'ya uzaklık 4.832 m, B'ye 5.418 m; üçgenleme açısı 71.40°
bozulma giderilmeden: [2.503729 4.000831 1.744281] hata 0.7 cm
bozulma giderilince : [2.5  4.   1.75] hata 0.0000 mm
kenardaki ikinci kişi: piksel A [1587.787707  439.180243]  B [1092.887603  703.256425] ; bozulma giderilmeden hata 28.1 cm
2 px gürültüde standart sapma (cm) X, Y, Z: [0.818266 1.13446  0.708832]

=== 10. Gerçek stereo çift: OpenCV left/right satranç tahtası ===
iki görüntüde de bulunan çift: 13
RMS sol 0.409, sağ 0.459, stereo 0.448 px; taban çizgisi |T| = 3.345 kare
komşu köşe uzaklığı (bozulma giderilmiş): ortalama 1.0013, std 0.0155 kare (gerçek 1)
komşu köşe uzaklığı (bozulma giderilmeden): ortalama 1.0554, std 0.1059 kare
düzlemden sapma RMS ortalaması: 0.0166 kare
çift 1: derinlik aralığı 13.87 - 16.68 kare
göreli kenar hatası |ort-1| = 0.13% (eşik 2%) -> GEÇTİ
yazıldı: 0017_satranc_3b.png
```

Çıktının bölüm bölüm okunuşu:

- **1. bölüm:** elle örneğin bütün ara sonuçları. *a*, *b*, *c*, *d*, *e*, *s*, *u*, *q*₀, *q*₁ ve orta nokta Adım 3 ile aynı. *A*, *A*₃ᵀ*A*₃ ve *W* = 1 çözümü Adım 4-5 ile aynı. *F*′′ kodda ‖*F*‖ = 1 ölçeğindedir (0,707107 = 1/√2); elle bulunan *a* = 0, *b* = 1, *c* = −1, *d* = 1'in 1/√2 katı. Polinom derecesi 1 çıktı (Adım 7). `correctMatches` aynı düzeltmeyi verdi.
- **2. bölüm:** gürültüsüz veride ışınlar kesişir (uzaklık 0). 0,5 ve 2 piksel gürültüde ışınlar arası uzaklığın medyanı 3,68 ve 15,55 mm.
- **3. bölüm:** 8 m uzaklık, 2 m taban çizgisi, *σ* = 1 px. Dört yöntemin 3B hatası 37,60-37,61 mm: iyi geometride fark küçüktür. Yeniden izdüşüm maliyetinde sıralama tutarlıdır: optimal ve LM 0,962784, DLT 0,964419. Eşikler: Hartley-Sturm ile `correctMatches` farkı 6,26×10⁻¹⁰ < 10⁻⁶ px: GEÇTİ; Hartley-Sturm ile LM noktası farkı 1,63×10⁻⁵ < 10⁻³ mm: GEÇTİ.
- **4. bölüm:** *A*₃'ün koşul sayısı uzaklıkla doğrusal büyür (10 → 10⁷ m: 10¹ → 10⁷); sonsuzda 1,39×10¹⁶. Gürültüsüz veride *W* = 1 sonlu noktaları yine buldu; sonsuzdaki noktayı bulamadı.
- **5. bölüm:** formül ile ölçüm tablosu ve Şekil 4. Eşik: *θ* ≥ 5°'de en büyük göreli fark %1,7 < %10: GEÇTİ. *B*/*Z* sütunu 2 tan(*θ*/2)'dir: 90°'de 2,000.
- **6. bölüm:** görüntü sayısı ve uzaklık farkı (Şekil 5).
- **7. bölüm:** 476/2000 kestirim kameraların arkasında; *W* = 0 kuralı yönü 0,047° hatayla kurtardı.
- **8. bölüm:** `cv2.triangulatePoints` ile kendi DLT'miz arasında en büyük fark 4,49×10⁻¹⁴ m; eşik 10⁻⁹: GEÇTİ. İlk sütun bölünmeden (0,368; −0,635; 0,056; 0,676): ölçeği anlamsızdır; bölünce (0,544; −0,939; 0,083).
- **9. bölüm:** iki IP kamera örneği (aşağıda).
- **10. bölüm:** gerçek stereo çift (aşağıda, Şekil 6).

![Üçgenleme açısına göre derinlik ve yanal hata, formül ve ölçüm; 5 ve 40 derecede kestirim bulutları](gorsel/k4-sek-04.png)

*Şekil 4. Kodun 5. bölümü. Solda: derinlik (açıortay) ve yanal standart sapma, üçgenleme açısına göre (log-log). Daireler 4000 denemelik DLT ölçümü, çarpılar aynı gürültüde orta nokta ölçümü, çizgiler 6. bölümdeki formüller. 1°'de DLT ölçümü formülün üstündedir (DLT'nin cebirsel hatası, 6. bölüm); orta nokta formül üstündedir. 90°'de iki hata eşit; 90°'den sonra yanal hata büyür. Sağda: 5° (mavi) ve 40° (turuncu) için 800 kestirimin hata bulutu, eşit eksen ölçeğiyle. 5°'de bulut derinlik yönünde ince uzun bir çizgidir.*

![Görüntü sayısına göre 3B RMSE; orta nokta, DLT ve LM eğrileri üst üste](gorsel/k4-sek-05.png)

*Şekil 5. Kodun 6. bölümü. 6 m uzaklıktaki noktanın, 80°'lik yaya dizilmiş 2-20 kamerayla üçgenleme hatası (σ = 1 px, 500 deneme). Üç yöntemin eğrileri üst üste biner: kameralar eşit uzaklıkta. Noktalı çizgi 1/√n eğimidir; ölçülen düşüş daha yavaştır, çünkü yeni kameralar geometriyi genişletmez.*

#### İki IP kamerayla bir noktanın 3B konumu

Senaryo (kodun 9. bölümü): 6 m genişliğinde bir oda. İki IP kamera tavana yakın iki köşede: `C_A = (0; 0; 2,8)`, `C_B = (6; 0; 2,8)` m. İkisi de odanın ortasına, (3; 4; 1)'e bakıyor. Dünya *z* ekseni yukarı. Kameralar 1920×1080, *f* = 1100 px, geniş açı lens: *k*₁ = −0,30, *k*₂ = 0,09 (Ders 4.1, Konu 2). Bir kişinin başı (2,5; 4; 1,75)'te. Kamera kalibrasyonu (Ders 4.3) ve iki kameranın dış parametreleri biliniyor varsayılır.

![Türetme kartı: İki IP kamerayla bir noktanın 3B konumu](gorsel/k4-tur-07.png)

*Türetme kartı: İki IP kamerayla bir noktanın 3B konumu (adımlar numaralı).*

Gerçek kurulumda iki ek sorun vardır: iki kameranın aynı anda çekmemesi (eş zamanlama; Konu 5) ve iki görüntüdeki başın aynı kişi olduğunun bilinmesi (eşleme). Hareket eden bir kişide 40 ms kare kayması, 1 m/s yürüyüşte 4 cm konum farkı demektir; bu, buradaki 1 cm'lik gürültüden büyüktür.

#### Gerçek stereo çiftte doğrulama

Kodun 10. bölümü OpenCV'nin stereo satranç tahtası çiftlerini kullanır. Gerçek kare boyu bilinmez; kare kenarı 1 birim alınır. Adımlar: 13 çiftte köşeler bulunur (`findChessboardCorners`, `cornerSubPix`); her kamera ayrı kalibre edilir (Ders 4.3; RMS 0,409 ve 0,459 px); `stereoCalibrate` iç parametreleri sabit tutarak *R*, *T*'yi bulur (RMS 0,448 px; bu adım Konu 5'in konusu, burada araç olarak kullanılır). Sonra her çiftin 54 köşesi `undistortPoints` + `triangulatePoints` ile üçgenlenir.

- Komşu köşe uzaklığı ortalaması 1,0013 kare, standart sapma 0,0155 (1209 kenar). Gerçek değer 1. Göreli hata %0,13; eşik %2: GEÇTİ.
- Köşelerin düzlemden sapması (RMS) 0,0166 kare.
- Bozulma giderilmeden ortalama 1,0554, standart sapma 0,1059: yedi kat dağınık.
- Taban çizgisi 3,345 kare; tahta 13,9-16,7 kare uzakta; *B*/*Z* ≈ 0,22 (üçgenleme açısı yaklaşık 12,5°).

![left01/right01 çiftinden üçgenlenen 54 köşe ve komşu köşe uzaklığı histogramı](gorsel/k4-sek-06.png)

*Şekil 6. Kodun 10. bölümü. Solda: left01/right01 çiftinden üçgenlenen 54 köşe (renk derinlik) ve iki kamera merkezi. Sağda: 13 çiftteki 1209 komşu köşe uzaklığı. Bozulma giderilince (mavi) dağılım 1 kare çevresinde dardır; giderilmeden (turuncu) geniş ve sağa kaymıştır.*

### Sık yapılan hatalar

**Hata 1: triangulatePoints'e N×2 dizi vermek.** Belirti: hata yok, ama çıktının sütun sayısı yanlış ve noktalar anlamsız. OpenCV 5.1.0'da 5×2 girdi 4×2 çıktı verdi. Neden: Python'da işlev 2×*N* bekler; şekli denetlemez. Düzeltme: `pts.T` ver ve çıktının `shape[1] == N` olduğunu doğrula.

**Hata 2: Homojen çıktıyı bölmemek.** Belirti: noktalar 1 birimlik bir küreye sıkışmış gibi görünür. Neden: çıktı 4×*N* homojendir; SVD çözümü birim boyludur. Düzeltme: `X = (P4[:3] / P4[3]).T`. |*W*| çok küçükse (< 10⁻⁹ gibi) bölme; o nokta sonsuza yakındır.

**Hata 3: Piksel ile normalleştirilmiş koordinatı karıştırmak.** Belirti: noktalar yüzlerce kat uzakta ya da saçma yerde çıkar. Neden: `undistortPoints` varsayılan olarak normalleştirilmiş koordinat (*K*⁻¹ uygulanmış) döndürür, ama *P* = *K*[*R*| *t*] verilmiş. Düzeltme: ya normalleştirilmiş nokta + [*R*| *t*], ya da `P=K` ile piksel + *K*[*R*| *t*]. `stereoCalibrate`'in *T*'si birinci kameradan ikinciye dönüşümdür; *P*₁ = [*R*| *T*].

**Hata 4: Lens bozulmasını gidermeden üçgenlemek.** Belirti: görüntü merkezinde sonuç iyi, kenarda kötü. Kodda kenardaki kişi için 28,1 cm hata; satranç tahtasında kare boyunun standart sapması 0,016'dan 0,106'ya çıktı. Neden: `triangulatePoints` delikli kamera modelini varsayar. Düzeltme: önce `cv2.undistortPoints`.

**Hata 5: Küçük açılı noktalara güvenmek.** Belirti: uzak noktaların derinliği çok dağınık, bazıları kameranın arkasında. Neden: `σ_z ∝ 1/sin(θ/2)`; 1°'de derinlik hatası yanal hatanın 100 katından büyük. Düzeltme: üçgenleme açısı birkaç dereceden küçük noktaları ele ya da *W* = 0 ile yön olarak tut; kiralite testi uygula. SfM sistemleri bu yüzden en küçük üçgenleme açısı eşiği kullanır (COLMAP makalesi §4.3; Ders 4.5).

**Hata 6: DLT sonucunu "optimal" sanmak.** Belirti: iki yöntemi karşılaştırırken DLT'yi doğru kabul etmek; uzaklıkları çok farklı kameralarda beklenenden büyük hata. Neden: DLT cebirsel hata en küçükler; her satır derinlikle ağırlıklıdır. Düzeltme: iki görüntüde `correctMatches` + DLT; çok görüntüde DLT ile başlayıp yeniden izdüşüm hatasını LM ile en küçükle.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Gürültülü iki piksel ölçümünün ışınları neden neredeyse hiç kesişmez?

a) SVD sayısal hata ürettiği için

b) Kamera merkezleri bilinmediği için

c) Kesişme, epipolar kısıt denen tek bir denklemi gerektirir; sürekli gürültü onu olasılık 1 ile bozar

d) Işınlar her zaman paralel olduğu için

**Soru 2.** DLT'de (*x* *p*³ᵀ − *p*¹ᵀ)*X̃* satırının artığı neye eşittir?

a) *a*₃(*x* − *x̂*): derinlikle çarpılmış piksel hatası

b) *x* − *x̂*: piksel hatası

c) Noktanın ışına 3B uzaklığı

d) Sıfır; DLT her zaman tam çözüm verir

**Soru 3.** Hangi durumda *W* = 1 koyan homojen olmayan çözüm başarısız olur, homojen çözüm olmaz?

a) Nokta iki kameraya çok yakınsa

b) Görüntü sayısı ikiden fazlaysa

c) Kameraların *K*'si farklıysa

d) Nokta çok uzak ya da sonsuzdaysa (ışınlar paralele yakınsa)

**Soru 4.** Nokta 10 m uzakta, üçgenleme açısı 10°. Açı 5°'ye inerse (aynı uzaklık) derinlik standart sapması yaklaşık ne olur?

a) Yarıya iner

b) İki katına çıkar

c) Dört katına çıkar

d) Değişmez; yalnız yanal hata değişir

**Soru 5.** Hartley-Sturm yönteminde neden altıncı derece polinom çıkar?

a) *F*'nin dokuz elemanından üçü bilinmediği için

b) 3B nokta üç, iki piksel dört bilinmeyen getirdiği için

c) Epipolar doğru demetinin parametresi *t*'ye göre iki uzaklık karesinin toplamının türevi, paydalar çarpılınca altıncı derece bir pay verir

d) Altı kamera serbestliği (3 dönme + 3 öteleme) yüzünden

### Kendin yap

1. **Epipolar doğru boyunca gürültü.** Elle örnekteki kameraları kullan. Ölçüm *x*₀ = (12, 5), *x*₁ = (−10, 5) olsun (gerçek *x*₀ = (10, 5)). Işınlar kesişir mi? DLT ve optimal yöntem hangi noktayı verir? Hata ne kadardır? **Cevap:**  *y*₀ = *y*₁ = 5: epipolar kısıt sağlanır, ışınlar kesişir. DLT satırları: (−100, 0, 12, 0), (0, −100, 5, 0), (−100, 0, −10, 100), (0, −100, 5, 0). 1. ve 3. satırdan −100*X* + 12*Z* = 0 ve −100*X* − 10*Z* + 100 = 0; çıkar: 22*Z* = 100, *Z* = 4,5455. *X* = 0,12·4,5455 = 0,5455, *Y* = 0,05·4,5455 = 0,2273. Bütün satırlar tam sağlanır; artık sıfır. Optimal yöntem de bir şey düzeltmez: maliyet zaten 0. Ama derinlik 0,455 birim (%9) yanlış. Ders: epipolar doğru boyundaki gürültü üçgenlemeyle görülemez; disparite 20'den 22'ye çıktı, *Z* = *fB*/*d* küçüldü. Kodla doğrula: `dlt([P1, P2], [np.array([12., 5]), np.array([-10., 5])])`.
2. **Taban çizgisi seç.** İki kamera 10 m uzaktaki bir noktaya bakacak. *f* = 1100 px, tespit gürültüsü *σ* = 1 px. Derinlik standart sapması en çok 5 cm olsun. En küçük üçgenleme açısı ve taban çizgisi nedir? **Cevap:**  `σ_z = Rσ/(f√2 sin(θ/2)) ≤ 0,05`. sin(*θ*/2) ≥ 10·1/(1100·1,41421·0,05) = 10/77,78 = 0,12856. *θ*/2 ≥ 7,387°, *θ* ≥ 14,77°. *B* = 2*R* sin(*θ*/2) = 2·10·0,12856 = 2,57 m. Kodun 5. bölümünü *f* = 1100, *σ* = 1, açı 14,77° ile çalıştırıp ölçülen `σ_z`'nin 50 mm çevresinde olduğunu doğrula.
3. **Kiralite testi.** *P* = [*I*| 0] (det *M* = 1). SVD iki farklı çalıştırmada *X̃*ₐ = (2, 1, −4, −1) ve `X̃_b = (1, 0, −2, 1)` verdi. Her biri kameranın önünde mi? **Cevap:**  *X̃*ₐ: (*PX̃*)₃ = −4, *W* = −1, çarpım 4 > 0: önde. Öklid nokta (−2, −1, 4), derinlik 4. İşaretin ikisi de eksi olduğu için tek başına (*PX̃*)₃ < 0'a bakmak yanlış sonuç verirdi. `X̃_b`: (*PX̃*)₃ = −2, *W* = 1, çarpım −2 < 0: arkada. Öklid nokta (1, 0, −2), derinlik −2. Kodda `derinlik_isareti(P, X)` aynı testi yapar.

**Yazı fikri.** Başlık: "İki kamera, bir baş: üçgenlemede dört yöntem ve bir açı kuralı". Üç şekil: (1) kesişmeyen ışınlar ve orta nokta (Şekil 1), (2) belirsizlik dörtgeni ve 1/sin(*θ*/2) eğrisi (Şekil 2 ve 4), (3) bozulma giderilmeden ve giderilerek satranç tahtası kare boyu histogramı (Şekil 6).

## Konu 5: Stereo düzeltme ve disparite

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0014](0014-epipolar-geometri-ve-temel-matris.html)): Temel matris *F* sol görüntüdeki **x**₁ noktasını neye götürür? Epipol nedir, *F* ile ilişkisi ne?

**Soru 2.** Soru 2 ([Ders 0016](0016-esas-matris-ve-goreli-poz.html)): **X**₂ = *R***X**₁ + **t** iken esas matris nedir? **t**'nin uzunluğu *E*'den bulunur mu?

**Soru 3.** Soru 3 ([Ders 0002](0002-lens-bozulmasi-modelleri.html)): `initUndistortRectifyMap` neden ters eşleme (çıktı pikselinden geriye) yapar? Haritayı her karede kurmak gerekir mi?

### Neden gerekli

Bir eşleşmeyi aramak pahalıdır. Ders 0014'te gördük: soldaki bir pikselin eşi sağda bir doğru üzerindedir. Ama o doğru eğiktir ve her piksel için başka bir doğrudur. Düzeltme (rectification) iki görüntüyü öyle döndürür ki bütün epipolar doğrular yatay olur ve aynı satıra düşer. Bundan sonra eşleme tek boyutlu bir aramadır: sol görüntüde (*x*, *y*) pikselinin eşi sağda (*x* − *d*, *y*)'dedir. *d* sayısına disparite (disparity) denir.

- **Arama 2B'den 1B'ye iner.** Ders 0019'daki blok eşleme ve SGM, satır satır kayan pencerelerle çalışır. Bu yalnız düzeltilmiş çiftte doğrudur.
- **Derinlik tek bir bölmedir.** Düzeltilmiş çiftte *Z* = *fB*/*d* (SZ 11.1, s. 539). Üçgenleme (Ders 0017) her piksel için bir SVD istemez.
- **Hata payı küçüktür.** Bu dersin örnek çiftinde 0,1°'lik dönme hatası satırları ortalama 0,98 piksel kaydırır (kodda bölüm 5). Bir piksellik dikey kayma, blok eşlemede yanlış satırla karşılaştırma demektir.
- **Güvenlik kamerasında iki ayrı sorun daha vardır.** İki IP kamera aynı anda çekmez; 40 ms'lik kare kayması, 12 cm taban çizgisinde 1,5 m/s yürüyen bir insanın derinliğini iki katına çıkarabilir (kod bölüm 8; matematik bölüm 10). Taban çizgisi de keyfi seçilemez: 5 m'de 5 cm hata için (0,25 px alt piksel eşlemeyle) yaklaşık 23 cm gerekir (matematik bölüm 8).

Bu derste kamera karesi yerine OpenCV örnek görüntüsü kullanılır (`asama-4/veri/opencv/`): `left01..14.jpg` ve `right01..14.jpg` bir stereo çiftin satranç tahtası kareleridir (9×6 iç köşe; `left10` yoktur, 13 çift). Kare kenarını `left_intrinsics.yml`'deki 25 mm olarak alıyoruz; gerçek değer bilinmiyorsa bütün uzunluklar bu birimle ölçeklenir. `aloeL/R.jpg` zaten düzeltilmiş bir çifttir.

### Sezgi

İki kamerayı yukarıdan bakarak düşün. Merkezleri *C*₁ ve *C*₂. Aralarındaki doğru parçası taban çizgisidir (baseline). Kameralar biraz içe dönük ya da eğik takılmış olabilir. Her kamerayı *kendi merkezi çevresinde* döndürürsek görüntüyü yeniden üretebiliriz; derinlik bilmeden. Çünkü saf dönmede piksel eşlemesi bir homografidir (SZ 2.72, s. 57). Düzeltme tam budur: iki sanal kamera seçeriz. İkisi de aynı yöne bakar, *x* eksenleri taban çizgisine paraleldir, odakları aynıdır. Gerçek görüntüleri bu sanal kameralara yeniden örnekleriz.

![Yukarıdan görünüş: içe dönük ham görüntü düzlemleri ve taban çizgisine paralel düzeltilmiş ortak düzlem](gorsel/k5-sek-01.png)

*Şekil 1. Yukarıdan görünüş. Turuncu kesikli: içe dönük takılmış iki kameranın ham görüntü düzlemleri. Mavi: düzeltmeden sonra iki sanal görüntü düzlemi. İkisi aynı doğru üzerindedir ve taban çizgisine paraleldir; optik eksenler paraleldir. Her kamera yalnız kendi merkezi çevresinde döner, merkezler yerinde kalır. Bu yüzden düzeltme derinlik bilgisi istemez.*

İkinci sezgi: disparite derinliğin tersidir. Gözünü kapatıp açtığında yakındaki parmağın çok, uzaktaki dağ hiç kaymaz. Yakın nokta büyük *d*, uzak nokta küçük *d* verir; sonsuzdaki noktanın disparitesi sıfırdır. Bu ters ilişki iki şey söyler. (1) Uzakta derinlik kabadır: bir piksellik disparite adımı büyük bir derinlik aralığına karşılık gelir. (2) Yakında arama aralığı büyür: en yakın nokta en büyük *d*'yi verir.

![Ham, Bouguet ile düzeltilmiş ve Hartley ile düzeltilmiş stereo çift; yatay çizgiler satır hizasını gösterir](gorsel/k5-sek-02.png)

*Şekil 2. Turuncu yatay çizgiler aynı *y* satırlarıdır. Üst: ham çift (01). Satranç köşeleri iki görüntüde farklı satırlardadır (13 çiftte ortalama 12,8 px). Orta: Bouguet düzeltmesi (`stereoRectify` + `remap`); köşeler aynı satırda; yeşil çerçeve geçerli bölgedir (ROI); şekil `alpha = -1` ile çizildiği için ROI bütün görüntüdür ve çerçeve görüntü kenarıyla çakışır (`alpha = 1`'de sol ROI (37, 44, 566, 404) olur, kod bölüm 3). Alt: kalibrasyonsuz Hartley düzeltmesi; satırlar yine hizalıdır ama sol görüntü 146 piksel sola kaymış, sağ kenarı siyahtır (bölüm 12).*

Üçüncü sezgi: iki kamera bir "ölçüm aleti"dir ve iki ayrı bölümden oluşur. Geometrisi (kalibrasyon ve düzeltme) her pikseli doğru satıra koyar. Zamanlaması (eş zamanlama) iki pikselin aynı anı göstermesini sağlar. Birinin hatası diğerinin hatası gibi görünür: zaman kayması da disparite hatası üretir.

### Matematik: adım adım

Gösterim. Sol kamera 1, sağ kamera 2. Bir nokta sol kamera koordinatında **X**₁, sağda **X**₂. OpenCV kuralı (OCV `stereoCalibrate`): **X**₂ = *R* **X**₁ + *T*. Sol kameranın merkezi sağ kamerada *T* noktasındadır; sağ kamera sağdaysa *T*ₓ < 0. Piksel homojen vektörü **x** = (*u*, *v*, 1)ᵀ. `[a]_(×)` çapraz çarpım matrisidir (SZ 2.32, s. 42). **e**₁ = (1, 0, 0)ᵀ.

#### 1. Düzeltilmiş (standart) düzen ve epipolar doğruların yatay olması

Düzeltilmiş düzeni tanımlayalım: iki kamera aynı iç matrise sahip, aynı yöne bakıyor, ikinci kamera birinciye göre yalnız *x* ekseni boyunca *B* kadar ötede.

![Formül: K = \begin{bmatrix} f & 0 & c_x \\ 0 & f & c_y \\ 0 & 0 & 1 \end{bmatrix}, \qquad R = I, \qquad T = (-B,\ 0,\ 0)^\top.](gorsel/k5-form-01.png)

![Türetme kartı: 1. Düzeltilmiş (standart) düzen ve epipolar doğruların yatay olması](gorsel/k5-tur-01.png)

*Türetme kartı: Düzeltilmiş (standart) düzen ve epipolar doğruların yatay olması (adımlar numaralı).*

Ters yön de doğrudur: `F ∝ [e_1]_(×)` ise bütün epipolar doğrular yataydır ve eş satırlar aynıdır. Düzeltmenin hedefi, iki görüntüye birer homografi uygulayarak *F*'yi bu biçime getirmektir. Kod bölüm 4, OpenCV'nin düzeltilmiş kameralarından `F = [e_2]_(×) P_2 P_1^(+)` ile hesaplar ve `[[0, 0, 0], [0, 0, 1], [0, −1, 0]]` bulur (en büyük elemana bölünmüş).

> **Sonuç: düzeltilmiş düzen.** *R* = *I*, *T* = (−*B*, 0, 0), *K*₁ = *K*₂ ise `F ∝ [e_1]_(×)`. Epipoller *x* yönünde sonsuzdadır; epipolar doğrular yataydır; eş noktalar *v*₂ = *v*₁ sağlar. Ham çiftimizde epipolar doğrular yatayla −1,03° ile −0,38° arasında açı yapar; düzeltmeden sonra açı sıfırdır.

#### 2. Stereo kalibrasyon: *R*, *T* ve ortak yeniden projeksiyon hatası

Ders 0013'te tek kamerayı kalibre ettik: her görüntü *i* için bir poz (*R*ᵢ, **t**ᵢ), ortak *K*, *D*. Stereo kalibrasyonda iki kamera aynı tahtayı aynı anda görür. Sağ kameranın pozu serbest değildir.

![Türetme kartı: 2. Stereo kalibrasyon: R, T ve ortak yeniden projeksiyon hatası](gorsel/k5-tur-02.png)

*Türetme kartı: Stereo kalibrasyon: R, T ve ortak yeniden projeksiyon hatası (adımlar numaralı).*

Bulduğumuz değerler: *R* yalnız 0,31°'lik bir dönme; *T* = (−83,61; 1,04; 1,32) mm, *B* = ‖*T*‖ = 83,62 mm. Kameralar neredeyse paralel; yine de `T_y, T_z` ve 0,31° ham görüntüde 12-13 piksellik dikey fark üretir (bölüm 11).

> **Sonuç: stereo kalibrasyon.** Sağ poz (*RR*ᵢ, *R***t**ᵢ + *T*). Amaç, iki kameranın bütün köşelerindeki yeniden projeksiyon hatalarının toplamıdır. Önce her kamerayı tek tek kalibre et, sonra `CALIB_FIX_INTRINSIC` ile *R*, *T*'yi kestir. Stereo RMS, tek tek RMS'lerin karesel ortalamasına yakın olmalıdır; çok büyükse çiftler eş zamanlı değildir ya da köşe sırası karışmıştır.

#### 3. Düzeltme neden bir homografidir

Kamerayı merkezi çevresinde *R*ᵣ kadar döndür ve iç matrisini *K*′ yap. Aynı 3B nokta eski kamerada **X**, yeni kamerada *R*ᵣ**X** koordinatındadır.

![Türetme kartı: 3. Düzeltme neden bir homografidir](gorsel/k5-tur-03.png)

*Türetme kartı: Düzeltme neden bir homografidir (adımlar numaralı).*

Lens bozulması varsa **x** önce bozulmadan arındırılır; bu doğrusal değildir. Bu yüzden OpenCV homografiyi görüntüye doğrudan uygulamaz; ters eşleme haritası kurar. `initUndistortRectifyMap(K, D, R_r, P, ...)` her çıktı pikseli **x**′ için şunu yapar: ışın *R*ᵣᵀ*K*′⁻¹**x**′ (*K*′, *P*'nin ilk üç sütunu), bu ışını *D* ile boz, *K* ile piksele çevir. `remap` o konumdan ara değerler (Ders 0002, bölüm 7).

> **Sonuç.** Düzeltme her kamera için bir dönme *R*ᵣ ve yeni bir iç matris *K*′'dır. Bozulmasız piksel düzleminde etkisi *H* = *K*′*R*ᵣ*K*⁻¹ homografisidir. Derinlikten bağımsızdır; bu yüzden harita bir kez kurulur.

#### 4. Düzeltme dönmelerinin türetmesi: ortak dönme ve Bouguet yöntemi

İki koşul istiyoruz: (K1) iki yeni kamera aynı yöne baksın (aralarındaki dönme *I* olsun); (K2) yeni *x* ekseni taban çizgisine paralel olsun. Ayrıca dönmeler *mümkün olduğunca küçük* olsun: SZ §11.1.1 (s. 538) "the smallest rotations that achieve this should be used" der; büyük dönme görüntüyü büyük ölçüde yeniden örnekler ve görüş alanını kaybettirir. OpenCV'nin `stereoRectify`'ı bu iki koşulu Bouguet'nin yöntemiyle sağlar. Adımlar aşağıda; kod bölüm 3 her adımı sıfırdan yazar.

![Türetme kartı: 4. Düzeltme dönmelerinin türetmesi: ortak dönme ve Bouguet yöntemi](gorsel/k5-tur-04.png)

*Türetme kartı: Düzeltme dönmelerinin türetmesi: ortak dönme ve Bouguet yöntemi (adımlar numaralı).*

Bizim çiftimizde: *θ* = 0,3117°, yarım dönme 0,1558°. **t** = *r*ᵣ*T* = (−83,610; 0,871; 1,176) mm. `w_R`'nin açısı arccos(83,6104/83,6232) = 1,0028°. Son: *R*₂*T* = (−83,623; 0; 0). Bizim *R*₁, *R*₂'miz OpenCV'ninkinden en çok 9,8×10⁻¹⁵ farklıdır (bölüm 3 çıktısı).

> **Sonuç: Bouguet dönmeleri.** `r_r = exp(−(1/2)[ω]_(×))`, **t** = *r*ᵣ*T*, `w_R`: **t**'yi ±*x*'e çeviren en küçük dönme. `R_1 = w_R r_r^T`, `R_2 = w_R r_r`. İspat: *r*ᵣ*Rr*ᵣ = *I* (aynı eksen), *w**R****t*** ∥ ***e***₁.

#### 5. Yeni iç parametreler: *P*₁, *P*₂, `alpha` ve geçerli bölge (ROI)

Dönmeler belli oldu. Düzeltilmiş kameraların iç matrisleri de seçilmelidir. Bölüm 1'deki türetme iki kameranın aynı *f* ve aynı `c_y`'ye sahip olmasını ister; yoksa satırlar ölçeklenir ya da kayar.

![Türetme kartı: 5. Yeni iç parametreler: P₁, P₂, alpha ve geçerli bölge (ROI)](gorsel/k5-tur-05.png)

*Türetme kartı: Yeni iç parametreler: P₁, P₂, alpha ve geçerli bölge (ROI) (adımlar numaralı, sonuç kutusu en altta).*

#### 6. Disparite ve *Z* = *fB*/*d*

Düzeltilmiş koordinatta sol kamera merkezi orijinde, sağ kamera merkezi (*B*, 0, 0)'dadır (*R*₂*T* = (−*B*, 0, 0): sol merkez sağ kamerada −*B*'dedir). Nokta sol düzeltilmiş koordinatta (*X*, *Y*, *Z*).

![Düzeltilmiş stereo düzende benzer üçgenlerle disparite ve derinlik ilişkisi](gorsel/k5-sek-03.png)

*Şekil 3. Yukarıdan görünüş, düzeltilmiş düzen. İki görüntü düzlemi aynı doğrudadır (*f* uzakta). Sol ışın *P*'den sol merkeze, sağ ışın sağ merkeze iner. Sol üçgen: `(x_L − c_x)/f = X/Z`. Sağ üçgen: `(x_R − c_x)/f = (X − B)/Z`. Fark: `d = x_L − x_R = fB/Z`. Şekildeki sayılar: *f* = 60, *B* = 200, *Z* = 240 birim; `x_L − c_x = 15`, `x_R − c_x = −35`, *d* = 50 = 60·200/240.*

![Türetme kartı: 6. Disparite ve Z = fB/d](gorsel/k5-tur-06.png)

*Türetme kartı: Disparite ve Z = fB/d (adımlar numaralı, sonuç kutusu en altta).*

#### 7. *Q* matrisi: pikselden 3B noktaya

*Q*, (*x*, *y*, *d*)'yi tek matris çarpımıyla homojen 3B noktaya götürür. OpenCV'nin kurduğu biçim, *T*′ₓ = (*R*₂*T*)ₓ = −*B* ile:

![Formül: Q = \begin{bmatrix} 1 & 0 & 0 & -c_{x,1} \\ 0 & 1 & 0 & -c_y \\ 0 & 0 & 0 & f \\ 0 & 0 & -1/T'_x & (c_{x,1} - c_{x,2})/T'_x \end{bmatrix}, \qquad \begin{bmatrix} X_h \\ Y_h \\ Z_h \\ W \end{bmatrix} = Q\begin{bmatrix} x \\ y \\ d \\ 1 \end{bmatrix}.](gorsel/k5-form-02.png)

![Türetme kartı: 7. Q matrisi: pikselden 3B noktaya](gorsel/k5-tur-07.png)

*Türetme kartı: Q matrisi: pikselden 3B noktaya (adımlar numaralı).*

Bizim *Q*'muzun son satırı (0, 0, 0,011958, −0): 1/83,623 = 0,011958, ve ana noktalar ortak olduğu için son eleman sıfırdır. `reprojectImageTo3D(disp, Q)` bu çarpımı her piksele uygular; kod bölüm 6 tek pikselde ikisinin aynı sonucu verdiğini gösterir. Doğrulama olarak her köşe çiftinin *d*'sinden 3B nokta kurduk ve komşu köşe uzaklığını ölçtük: 25,033 mm, bilinen 25 mm'den %0,13 sapma.

> **Sonuç.** *Q* (*x*, *y*, *d*, 1)ᵀ homojen 3B noktadır; *W* = (*d* − Δ*c*ₓ)/*B*. `disp` görüntüsü `float` ve gerçek piksel biriminde olmalıdır: `StereoSGBM`'in `int16` çıktısı önce 16'ya bölünür (Ders 0019).

#### 8. Derinlik hatası Δ*Z* ≈ *Z*²Δ*d*/(*fB*) ve taban çizgisi seçimi

![Türetme kartı: 8. Derinlik hatası ΔZ ≈ Z²Δd/(fB) ve taban çizgisi seçimi](gorsel/k5-tur-08.png)

*Türetme kartı: Derinlik hatası ΔZ ≈ Z²Δd/(fB) ve taban çizgisi seçimi (adımlar numaralı).*

**Taban çizgisi seçimi.** Hedef: en uzak çalışma derinliği *Z*ₘₐₓ'ta hata en çok *ε*. Adım 3'ten *B* ≥ *Z*ₘₐₓ² Δ*d*/(*fε*). Örnek: *f* = 538,8 px, alt piksel eşleme Δ*d* = 0,25 px, *Z*ₘₐₓ = 5 m, *ε* = 5 cm: *B* ≥ 25·10⁶·0,25/(538,8·50) = 232 mm. Büyük *B*'nin bedelleri de vardır:

- **Arama aralığı büyür:** *d*ₘₐₓ = *fB*/*Z*ₘᵢₙ (bölüm 9). Eşleme süresi *d* aralığıyla doğru orantılıdır.
- **Yakın kör bölge büyür:** nokta iki görüntüde de görünmeli: `0 ≤ x_R = x_L − d`, yani *d* < *W*. Bu *Z* > *fB*/*W* demektir. *B* = 300 mm, *f* = 538,8, *W* = 640: *Z* > 25 cm. Aynı derinlikte iki görüntünün ortak kısmı (*W* − *d*)/*W* oranındadır.
- **Eşleme zorlaşır:** iki görüş açısı ayrıştıkça örtülme (occlusion) ve perspektif farkı artar (Ders 0019). Ders 0017'deki üçgenleme açısı ödünleşiminin düzeltilmiş hâlidir.

> **Sonuç: derinlik hatası.** Δ*Z* ≈ *Z*²Δ*d*/(*fB*); hata uzaklığın karesiyle büyür, *fB* ile küçülür. Bağıl hata Δ*d*/*d*. Taban çizgisi *B* ≥ *Z*ₘₐₓ²Δ*d*/(*fε*) ile seçilir; üst sınırı arama aralığı, yakın kör bölge (*Z* > *fB*/*W*) ve örtülme koyar.

#### 9. En büyük disparite ve arama aralığı

![Türetme kartı: 9. En büyük disparite ve arama aralığı](gorsel/k5-tur-09.png)

*Türetme kartı: En büyük disparite ve arama aralığı (adımlar numaralı, sonuç kutusu en altta).*

#### 10. İki kameranın eş zamanlanması

Bütün türetmeler iki görüntünün *aynı anda* çekildiğini varsaydı. Sahne hareket ediyorsa bu varsayımın ihlali doğrudan disparite hatasıdır. Sağ kare sol kareden Δ*t* sonra çekilsin; nokta yatayda *v*, dikeyde `v_y` hızla hareket etsin (*Z* sabit).

![Türetme kartı: 10. İki kameranın eş zamanlanması](gorsel/k5-tur-10.png)

*Türetme kartı: İki kameranın eş zamanlanması (adımlar numaralı).*

Sayılar (bölüm 8 çıktısı): *B* = 120 mm, *Z* = 5 m, *v* = 1,5 m/s (yürüyen insan). Δ*t* = 10 ms: %14,3. Δ*t* = 40 ms (25 FPS'de tek kare kayması): *v*Δ*t* = 60 mm = *B*/2, *Z*ₘ = 2*Z*: %100 hata. Doğrusal yaklaşım (%50) burada çöker.

![İki kameranın kare zamanları; zaman damgasıyla ve sıra numarasıyla eşleme](gorsel/k5-sek-04.png)

*Şekil 4. İki bağımsız 25 FPS kamera. B, A'dan 13 ms sonra çeker ve 3. karesini kaybeder. Yeşil: çekim zaman damgasına göre en yakın eşleme; fark her çiftte 13 ms, eşi olmayan kare atılır. Turuncu kesikli: sıra numarasıyla eşleme; kayıptan sonra her çift 40 + 13 = 53 ms farklıdır ve bu hata kendiliğinden düzelmez.*

**Pratikte eş zamanlama.**

- **Donanım tetikleme (hardware trigger).** Bir tetik sinyali (GPIO hattı ya da kameraların birinin "master" çıkışı) iki sensörün pozlamasını aynı anda başlatır. Δ*t* mikro saniye düzeyine iner. Endüstriyel kameralar ve tek kart üstündeki stereo modüller böyle çalışır. Stereo derinlik için tek güvenilir yol budur.
- **Zaman damgası.** Donanım tetikleme yoksa her kareye *çekim* anının damgası eklenir. Eşleme varış sırasına göre değil, damgaya göre yapılır; damga farkı bir eşiği (ör. 5-10 ms) aşan çift atılır. Bu Δ*t*'yi sıfırlamaz, yalnız ölçer ve sınırlar. İki kameranın saati ortak bir saate (NTP ya da PTP) bağlı olmalıdır; yoksa damgaları karşılaştırılamaz.
- **IP kamera.** İki bağımsız IP kamera kendi saatleriyle çeker: pozlama anları arasında 0 ile yarım kare (25 FPS'de 20 ms) arası bir faz farkı kalır ve zamanla kayar. Kodlayıcı tamponu ve ağ, varış zamanına değişken gecikme ekler. Akış bir kare düşürürse sıra numarasıyla eşleme bütün sonraki çiftleri bir kare kaydırır. Kod bölüm 8'in benzetimi (400 kare, B'de 13 ms faz, bir kayıp kare): sıra numarası ile çiftlerin %62,4'ü 20 ms'den fazla farklı; varış zamanı ile %40,8; çekim damgası ile %0,2 ve 20 ms eşiğiyle 399/400 çift kabul. Yine de kalan 13 ms, yürüyen insanda yaklaşık %16 (doğrusal, 1,5·13/120), tam ifadeyle %19 derinlik hatası demektir; IP kamera çifti hareketli sahnede ancak kaba derinlik verir.
- **Kayan deklanşör (rolling shutter).** Satırlar farklı anlarda pozlanır (Ders 0003). İki kamera tetiklense bile satır zamanlaması farklıysa hareketli nesnede satıra bağlı bir Δ*t* kalır. Stereo için küresel deklanşörlü (global shutter) sensör tercih edilir.
- **Kalibrasyonda da geçerlidir.** Tahta elde tutulup hareket ettirilirken çekilen çiftlerde Δ*t*, *R*, *T*'yi bozar. Belirti: stereo RMS tek tek RMS'lerden belirgin büyük (bölüm 2, adım 5). Tahtayı her çekimde durdur.

> **Sonuç: eş zamanlama.** Δ*d* = *fv*Δ*t*/*Z*, Δ*Z*/*Z* ≈ *v*Δ*t*/*B*; tam: *Z*ₘ = *Z*/(1 − *v*Δ*t*/*B*). Dikey hareket satır kısıtını bozar. Sıra: donanım tetikleme > çekim zaman damgası + eşik > varış zamanı > sıra numarası.

#### 11. Düzeltme kalitesinin satır hizalamasıyla denetlenmesi

Düzeltme doğruysa eş noktaların *y*'si aynıdır. Ölçüt doğrudan budur: eşleşmiş noktalarda `Δy = y_R − y_L`.

![Türetme kartı: 11. Düzeltme kalitesinin satır hizalamasıyla denetlenmesi](gorsel/k5-tur-11.png)

*Türetme kartı: Düzeltme kalitesinin satır hizalamasıyla denetlenmesi (adımlar numaralı).*

Bizim çiftte: ham |Δ*y*| ortalaması 12,8 px; düzeltilmiş görüntülerde yeniden bulunan köşelerde ortalama |Δ*y*| 0,130 px, RMS 0,202 px, ortalama Δ*y* = +0,016 px. Eşik geçildi. En büyük değer 2,3 px; hepsi çift 02'den (bu çiftte Δ*y* RMS'i 0,47 px; iki köşe 2 px'i aşar). Aynı çiftin kalibrasyondaki yeniden projeksiyon RMS'i de 1,23 px, öteki çiftlerinki 0,65 px'in altında: çift 02 baştan sorunludur, atılması önerilir. `aloeL/R` çiftinde SIFT eşleşmelerinin medyan Δ*y*'si +0,017 px; oran testi 0,5 iken eşleşmelerin %93'ü |Δ*y*| < 1 px.

![Ham çiftte, Bouguet, dönme hatalı ve Hartley düzeltmesinde köşe satır farkı dağılımları](gorsel/k5-sek-05.png)

*Şekil 5. Sol: ham çiftte köşelerin Δ*y*'si; 3-23 px arasında, ortalama yaklaşık 13 px. Sağ: düzeltmeden sonra. Mavi: Bouguet; sıfır çevresinde dar. Turuncu: *R*'ye 0,1° hata eklenince bütün dağılım yaklaşık *fδ* kadar kayar. Yeşil: kalibrasyonsuz Hartley; Bouguet kadar dar (aynı noktalarla kurulduğu için iyimser).*

> **Sonuç: kalite denetimi.** Ölçüt eş noktaların Δ*y*'sidir: ortalama (sistematik), RMS (yayılım), |Δ*y*| < 1 oranı (sağlam). Küçük dönme hatası *fδ* piksel kaydırır: 0,1° ≈ 1 px. Denetimi kurulumda bir kez değil, düzenli yap.

#### 12. Kalibrasyonsuz düzeltme: Hartley yöntemi

Elimizde yalnız eşleşmeler ve onlardan kestirilen *F* (Ders 0015) olsun; *K*, *R*, *T* bilinmesin. Yine de iki homografi *H*₁, *H*₂ bulabiliriz: düzeltilmiş görüntülerin temel matrisi `[e_1]_(×)` olsun. OpenCV `stereoRectifyUncalibrated` Hartley'nin 1999 yöntemini uygular (OCV belgesi; Hartley-Zisserman kitabı elimizde değil, adla anıyoruz).

![Türetme kartı: 12. Kalibrasyonsuz düzeltme: Hartley yöntemi](gorsel/k5-tur-12.png)

*Türetme kartı: Kalibrasyonsuz düzeltme: Hartley yöntemi (adımlar numaralı).*

**Ne kaybedilir?** *H*₁, *H*₂ yalnız projektif koşulu sağlar. Dönme olmak zorunda değildir: görüntüler kesilebilir (shear), ölçeklenebilir, kayabilir. Bizde *H*₁ sol görüntüyü 146 px sola kaydırdı (köşe görüntüleri *x* = −146'dan başlar). *f*′, *B*, *Q* yoktur: disparite derinliğe metrik olarak çevrilemez. Bozulma da modellenmez; OCV belgesi önce `undistortPoints` ile bozulmanın giderilmesini önerir. Bizde: ham noktalarla RMS Δ*y* = 0,477 px; bozulması giderilmiş noktalarla 0,272 px. Bouguet hattının aynı noktalarla (`undistortPoints(R=R_k, P=P_k)`) ölçülen RMS'i 0,278 px'tir. Hartley'nin sayısı iyimserdir: *F* ve *a*, *b*, *c* aynı noktalarla kestirildi.

> **Sonuç: Hartley.** *H*₂ epipolü (1, 0, 0)'a gönderir; `H_1 = H_A H_2 M`, `F = [e_2]_(×) M`; `H_A` *x* yönündeki farkı en küçük kareler ile azaltır. Satır hizası sağlanır ama metrik derinlik yoktur ve görüntü projektif olarak bozulabilir. Kalibrasyon mümkünse Bouguet; değilse (eski görüntüler, bilinmeyen kameralar) Hartley.

### Elle örnek: içe dönük iki kamerayı düzelt

Kurulum. Dünya koordinatı düzeltilmiş düzlemle aynı seçilsin. *K*: *f* = 500, *c* = (320, 240); iki kamerada aynı. Sol merkez (0, 0, 0), sağ merkez *C*ᵣ = (0,2; 0; 0) m: *B* = 0,2 m. Her kamera içe *α* kadar dönük; cos *α* = 0,96, sin *α* = 0,28 (0,96² + 0,28² = 1; *α* = 16,26°). *R**y*(*c*, *s*) = `[[c, 0, s], [0, 1, 0], [−s, 0, c]]` yazalım. Dünyadan kameraya: sol `R_l = R_y (0,96; −0,28)`, sağ `R_r = R_y (0,96; 0,28)`.

#### Adım 1: *R* ve *T*

![Türetme kartı: Adım 1: R ve T](gorsel/k5-tur-13.png)

*Türetme kartı: Adım 1: R ve T (adımlar numaralı).*

#### Adım 2: ham pikseller

![Türetme kartı: Adım 2: ham pikseller](gorsel/k5-tur-14.png)

*Türetme kartı: Adım 2: ham pikseller (adımlar numaralı).*

#### Adım 3: Bouguet dönmeleri

![Türetme kartı: Adım 3: Bouguet dönmeleri](gorsel/k5-tur-15.png)

*Türetme kartı: Adım 3: Bouguet dönmeleri (adımlar numaralı).*

#### Adım 4: düzeltilmiş pikseller, disparite, derinlik

![Türetme kartı: Adım 4: düzeltilmiş pikseller, disparite, derinlik](gorsel/k5-tur-16.png)

*Türetme kartı: Adım 4: düzeltilmiş pikseller, disparite, derinlik (adımlar numaralı).*

Kod bölüm 1 bu sayıların hepsini yazdırır. `cv2.stereoRectify` aynı *R*₁, *R*₂'yi 5,6×10⁻¹⁷ farkla verir. Tek fark: OpenCV ana noktayı köşe ortalamasından seçer, *c*′ₓ = 320,10, `c′_y = 240,04`; bizim *K*′ = *K* seçimimiz yalnız bir ötelemedir ve *d*'yi değiştirmez (iki görüntüye aynı *c*′ₓ).

### Kod: stereoCalibrate + stereoRectify + remap hattı

Dosya: `asama-4/kod/0018_stereo_duzeltme.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0018_stereo_duzeltme.py`. Yalnız CPU, yaklaşık 5-15 saniye (makineye bağlı). Tohum sabit (`default_rng(0)`, `cv2.setRNGSeed(0)`). Ortam: Python 3.12, NumPy 2.5.5, OpenCV contrib 5.1.0, Matplotlib. Veri: `asama-4/veri/opencv/` altındaki `left01..14.jpg`, `right01..14.jpg` (10 yok), `aloeL.jpg`, `aloeR.jpg`; dosya yoksa kod indirme adresini yazar.

Kod dokuz bölümdür:

- **Yardımcılar.** `capraz` `[a]_(×)`'tir (SZ 2.32). `rodrigues` SZ (2.34)'ün satır satır karşılığıdır; `log_R` tersidir (izden açı, ters simetrik kısımdan eksen). `roty` `R_y (c, s)`'dir. `bouguet` matematik bölüm 4-5'in adımlarıdır: yarım dönme `r_r`, `t = r_r @ T`, yatay/dikey seçimi `idx`, en küçük dönmenin ekseni `np.cross(t, uu)` ve açısı `arccos(|c|/|t|)`, *R*₁, *R*₂, *f*′ (iki `f_y`'nin ortalaması), köşe ortalamasıyla ana nokta, *P*₁, *P*₂, *Q*.
- **Bölüm 1.** Elle örneği adım adım yazdırır ve `cv2.stereoRectify` ile karşılaştırır. OpenCV 5'te `T` 3×1 sütun vektörü olarak verilmelidir (`T.reshape(3, 1)`); düz dizi `gemm` doğrulama hatası verir.
- **Bölüm 2.** 13 çiftte köşeleri bulur (`findChessboardCorners` + `cornerSubPix`, Ders 0013). İki kamerayı tek tek kalibre eder; sonra `stereoCalibrateExtended` ile `CALIB_FIX_INTRINSIC` altında *R*, *T*'yi kestirir. Döngü, sağ pozu (*RR*ᵢ, *R***t**ᵢ + *T*) ile kurup RMS'i elle hesaplar. Sonra iç parametreleri de serbest bırakan ortak kalibrasyonu çalıştırır; *E*, *F*'yi *R*, *T*'den yeniden kurar. Not: OpenCV 5.1'de `cornerSubPix` köşeleri (54, 2) biçiminde döndürür; `projectPoints` (54, 1, 2) döndürür. Farkı almadan önce ikisi de `reshape(-1, 2)` yapılır; yoksa NumPy yayını 54×54 matris üretir ve RMS yüzlerce piksel çıkar.
- **Bölüm 3.** `bouguet` ile `stereoRectify`'ı karşılaştırır; *P*₁, *P*₂, *Q*'yu yazdırır; `alpha` -1, 0, 1 için *f*′ ve ROI'yi verir.
- **Bölüm 4.** İki haritayı bir kez kurar (`CV_16SC2`: sabit noktalı, hızlı biçim, Ders 0002); 10 ısınma + 50 tekrar `remap` süresinin medyanını ölçer. Ham çiftte epipolar doğruların yataya açısını, düzeltilmiş çiftte `F = [e_2]_(×) P_2 P_1^(+)`'yi hesaplar.
- **Bölüm 5.** `satir_hatasi` her çifti düzeltir, köşeleri *düzeltilmiş görüntüde* yeniden bulur ve Δ*y* döndürür. Eşik RMS < 0,5 px. Aynı ölçümü görüntüsüz (`undistortPoints` ile) tekrarlar. Sonra *R*'ye 0,1° ve 0,5° hata ekler ve kaymayı *fδ* ile karşılaştırır.
- **Bölüm 6.** Her köşeyi *Q* ile 3B'ye taşır; komşu köşe uzaklığını bilinen 25 mm ile karşılaştırır; `reprojectImageTo3D`'yi tek pikselde sınar.
- **Bölüm 7.** Taban çizgisine ve derinliğe göre Δ*Z* tablosu; yaklaşık ile tam formül; 200 000 örnekli Monte Carlo; *d*ₘₐₓ ve `numDisparities`.
- **Bölüm 8.** Δ*t*'ye göre Δ*d*, Δ*y*, ölçülen *Z*. IP kamera benzetimi: A ve B 25 FPS, B 13 ms geç ve 150. karesini kaybetmiş; varış = çekim + 60 ms + üstel titreşim (ortalama 15 ms), akış sırası korunur. Üç eşleme stratejisi karşılaştırılır.
- **Bölüm 9.** 702 köşe çiftinden `FM_8POINT` ile *F*, `stereoRectifyUncalibrated` ile *H*₁, *H*₂; ham ve bozulması giderilmiş noktalarla Δ*y*. `aloeL/R`'de SIFT ile satır denetimi; iki oran testi eşiği.

```
"""Ders 0018 — Stereo düzeltme ve disparite.

Bölümler:
  1. Elle örnek: içe dönük (toe-in) sentetik çift; Bouguet dönmeleri, düzeltilmiş pikseller, Z = fB/d, ΔZ
  2. Gerçek çift (OpenCV örneği left/right01..14): köşeler, tek tek kalibrasyon, stereoCalibrate; RMS'in yeniden hesabı
  3. Bouguet düzeltmesi sıfırdan: R1, R2, P1, P2, Q; cv2.stereoRectify ile karşılaştırma; alpha ve ROI
  4. remap hattı: haritayı bir kez kur, her karede remap; süre; epipolar doğruların eğimi
  5. Satır hizalaması denetimi: düzeltilmiş görüntülerde köşe bul, |Δy|; dönme hatasına duyarlılık
  6. Q ile 3B: komşu köşe uzaklığı (bilinen 25 mm) ve Z = fB/d karşılaştırması
  7. Derinlik hatası tablosu: taban çizgisi, Z, Δd; Monte Carlo denetimi; en büyük disparite
  8. Eş zamanlama: zaman farkının derinliğe etkisi; IP kamera kare eşleme benzetimi
  9. Kalibrasyonsuz düzeltme (Hartley, stereoRectifyUncalibrated); aloeL/R satır denetimi
Bu derste kamera karesi yerine OpenCV örnek görüntüleri kullanılır (asama-4/veri/opencv).
Yalnız CPU, yaklaşık 5-15 saniye (makineye bağlı). Tohum sabit.
"""
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf
KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri" / "opencv"
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
cv2.setRNGSeed(0)
rng = np.random.default_rng(0)
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
DESEN = (9, 6)                             # iç köşe sayısı (sütun, satır)
KARE = 25.0                                # kare kenarı, mm (left_intrinsics.yml: 0.025 m)
CIFTLER = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "11", "12", "13", "14"]


def veri_yolu(ad):
    """Örnek dosyanın yolunu döndürür; yoksa indirme adresini yazar ve çıkar."""
    yol = VERI / ad
    if not yol.exists():
        print(f"{yol} yok. İndir: {ADRES}{ad}")
        sys.exit(1)
    return yol


# ---------------------------------------------------------------- dönme yardımcıları (SZ 2.34)
def capraz(n):
    """[n]_x: çapraz çarpım matrisi (SZ 2.32)."""
    return np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])


def rodrigues(w):
    """Eksen-açı vektöründen dönme matrisi: R = I + sinθ[n]x + (1-cosθ)[n]x^2."""
    th = np.linalg.norm(w)
    if th < 1e-15:
        return np.eye(3)
    N = capraz(w / th)
    return np.eye(3) + np.sin(th) * N + (1 - np.cos(th)) * N @ N


def log_R(R):
    """Dönme matrisinden eksen-açı vektörü (θ < π için)."""
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if th < 1e-15:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return th * v / (2 * np.sin(th))


def roty(c, s):
    """y ekseni çevresinde dönme; cos ve sin doğrudan verilir."""
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def izdus(K, X):
    """3B nokta (kamera koordinatı) -> piksel."""
    p = K @ X
    return p[:2] / p[2]


# ---------------------------------------------------------------- Bouguet düzeltmesi (sıfırdan)
def bouguet(K1, D1, K2, D2, boyut, R, T):
    """cv2.stereoRectify'ın varsayılanı (STEREO_ZERO_DISPARITY, alpha = -1) sıfırdan.

    Adım 1: R'yi iki yarıya böl: r_r = exp(-log(R)/2). Kamera 1'e r_r^T, kamera 2'ye r_r.
    Adım 2: ortak dönmeden sonra taban çizgisi t = r_r T. t'yi x eksenine çeviren en küçük dönme wR.
    Adım 3: R1 = wR r_r^T, R2 = wR r_r. Yeni odak: iki fy'nin ortalaması.
    Adım 4: ana nokta: dört köşenin düzeltilmiş görüntüsünün ortası, iki kamera için ortalama.
    """
    w, h = boyut
    om = log_R(R)
    r_r = rodrigues(-0.5 * om)
    t = r_r @ T
    idx = 0 if abs(t[0]) > abs(t[1]) else 1          # yatay mı dikey mi stereo
    c = t[idx]
    uu = np.zeros(3)
    uu[idx] = 1.0 if c > 0 else -1.0
    ww = np.cross(t, uu)
    nw = np.linalg.norm(ww)
    if nw > 0:
        ww *= np.arccos(abs(c) / np.linalg.norm(t)) / nw
    wR = rodrigues(ww)
    R1 = wR @ r_r.T
    R2 = wR @ r_r
    t_yeni = R2 @ T
    fc = (K1[idx ^ 1, idx ^ 1] + K2[idx ^ 1, idx ^ 1]) / 2
    koseler = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], np.float64)
    cc = []
    for K, D, Rk in ((K1, D1, R1), (K2, D2, R2)):
        xn = cv2.undistortPoints(koseler.reshape(-1, 1, 2), K, D).reshape(-1, 2)
        X = Rk @ np.c_[xn, np.ones(4)].T                 # düzeltilmiş ışınlar
        uv = fc * X[:2] / X[2]                           # ana nokta 0 iken piksel
        ort = uv.mean(axis=1)
        cc.append(np.array([(w - 1) / 2 - ort[0], (h - 1) / 2 - ort[1]]))
    cx, cy = (cc[0] + cc[1]) / 2                         # STEREO_ZERO_DISPARITY
    P1 = np.array([[fc, 0, cx, 0], [0, fc, cy, 0], [0, 0, 1, 0]])
    P2 = P1.copy()
    P2[idx, 3] = t_yeni[idx] * fc
    Tx = t_yeni[0]
    Q = np.array([[1, 0, 0, -cx], [0, 1, 0, -cy], [0, 0, 0, fc], [0, 0, -1 / Tx, 0]])
    return dict(R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, r_r=r_r, t=t, ww=ww, wR=wR, t_yeni=t_yeni)


# ================================================================ 1. Elle örnek
print(f"OpenCV {cv2.__version__}, NumPy {np.__version__}")
print("\n=== 1. Elle örnek: içe dönük (toe-in) sentetik çift ===")
f0, B0 = 500.0, 0.2
K0 = np.array([[f0, 0, 320], [0, f0, 240], [0, 0, 1]])
c, s = 0.96, 0.28                                     # alfa = atan(0.28/0.96)
print(f"alfa = {np.degrees(np.arctan2(s, c)):.4f} derece; yakınsama açısı 2*alfa = {2*np.degrees(np.arctan2(s, c)):.4f}")
Rl = roty(c, -s)                                      # dünya -> sol kamera (ekseni +x'e döner)
Rr = roty(c, s)                                       # dünya -> sağ kamera (ekseni -x'e döner)
Cr = np.array([B0, 0, 0])
R0 = Rr @ Rl.T
T0 = -Rr @ Cr
print("R = Rr Rl^T =\n", R0)
print("T = -Rr C_r =", T0)
Xw = np.array([0.5, 0.3, 2.0])
X1 = Rl @ Xw
X2 = Rr @ (Xw - Cr)
print("X1 (sol kamera) =", X1, " X2 (sağ kamera) =", X2)
u1, u2 = izdus(K0, X1), izdus(K0, X2)
print(f"ham pikseller: sol ({u1[0]:.4f}, {u1[1]:.4f}), sağ ({u2[0]:.4f}, {u2[1]:.4f}); dikey fark {u2[1]-u1[1]:.4f} px")
om0 = log_R(R0)
print("log(R) =", om0, f"(açı {np.degrees(np.linalg.norm(om0)):.4f} derece)")
b0 = bouguet(K0, np.zeros(5), K0, np.zeros(5), (640, 480), R0, T0)
print("r_r =\n", b0["r_r"])
print("t = r_r T =", b0["t"] + 0.0, " ww =", b0["ww"] + 0.0)
print("R1 =\n", b0["R1"], "\nR2 =\n", b0["R2"])
H1 = K0 @ b0["R1"] @ np.linalg.inv(K0)
H2 = K0 @ b0["R2"] @ np.linalg.inv(K0)
p1 = H1 @ np.r_[u1, 1]
p2 = H2 @ np.r_[u2, 1]
p1, p2 = p1[:2] / p1[2], p2[:2] / p2[2]
print(f"H = K R_i K^-1 ile düzeltilmiş: sol ({p1[0]:.4f}, {p1[1]:.4f}), sağ ({p2[0]:.4f}, {p2[1]:.4f})")
d0 = p1[0] - p2[0]
print(f"disparite d = {d0:.4f} px; Z = fB/d = {f0*B0/d0:.4f} m (gerçek Z = {Xw[2]})")
dd = 0.25
print(f"Δd = {dd}: ΔZ ≈ Z^2 Δd/(fB) = {Xw[2]**2*dd/(f0*B0):.5f} m; tam: fB/(d-Δd) - Z = {f0*B0/(d0-dd)-Xw[2]:.5f} m")
R1c, R2c, P1c, P2c, Qc, _, _ = cv2.stereoRectify(K0, np.zeros(5), K0, np.zeros(5), (640, 480), R0, T0.reshape(3, 1))
print(f"cv2.stereoRectify ile fark: R1 {np.abs(R1c-b0['R1']).max():.2e}, R2 {np.abs(R2c-b0['R2']).max():.2e}, "
      f"P1 {np.abs(P1c-b0['P1']).max():.2e}, P2 {np.abs(P2c-b0['P2']).max():.2e}")
print("cv2 P1 =\n", P1c, "\ncv2 P2[0,3] =", P2c[0, 3], " (= -fB)")

# ================================================================ 2. Gerçek çift, stereo kalibrasyon
print("\n=== 2. Gerçek çift: köşeler, tek tek kalibrasyon, stereoCalibrate ===")
obj = np.zeros((DESEN[0] * DESEN[1], 3), np.float32)
obj[:, :2] = np.mgrid[0:DESEN[0], 0:DESEN[1]].T.reshape(-1, 2) * KARE
ol, il, ir, gl, gr = [], [], [], [], []
kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
for k in CIFTLER:
    a = cv2.imread(str(veri_yolu(f"left{k}.jpg")), cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(str(veri_yolu(f"right{k}.jpg")), cv2.IMREAD_GRAYSCALE)
    oka, ca = cv2.findChessboardCorners(a, DESEN)
    okb, cb = cv2.findChessboardCorners(b, DESEN)
    if not (oka and okb):
        print(f"  çift {k}: köşe bulunamadı, atlandı")
        continue
    ca = cv2.cornerSubPix(a, ca, (11, 11), (-1, -1), kriter)
    cb = cv2.cornerSubPix(b, cb, (11, 11), (-1, -1), kriter)
    ol.append(obj); il.append(ca); ir.append(cb); gl.append(a); gr.append(b)
boyut = (gl[0].shape[1], gl[0].shape[0])
print(f"{len(ol)} çift kullanıldı, görüntü {boyut[0]}x{boyut[1]}, çift başına {len(obj)} köşe")
rms1, K1, D1, _, _ = cv2.calibrateCamera(ol, il, boyut, None, None)
rms2, K2, D2, _, _ = cv2.calibrateCamera(ol, ir, boyut, None, None)
print(f"tek tek RMS: sol {rms1:.4f} px, sağ {rms2:.4f} px")
print(f"K1: fx {K1[0,0]:.2f}, fy {K1[1,1]:.2f}, cx {K1[0,2]:.2f}, cy {K1[1,2]:.2f}")
print(f"K2: fx {K2[0,0]:.2f}, fy {K2[1,1]:.2f}, cx {K2[0,2]:.2f}, cy {K2[1,2]:.2f}")
skr = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-6)
sabit = cv2.stereoCalibrateExtended(ol, il, ir, K1, D1, K2, D2, boyut, np.eye(3), np.zeros(3),
                                    flags=cv2.CALIB_FIX_INTRINSIC, criteria=skr)
rmsS, _, _, _, _, R, T, E, F, rv, tv, pve = sabit
T = T.ravel()
print(f"stereoCalibrate (CALIB_FIX_INTRINSIC): RMS {rmsS:.4f} px")
print(f"  R açısı {np.degrees(np.linalg.norm(log_R(R))):.4f} derece, eksen-açı {log_R(R)}")
print(f"  T = {T} mm, taban çizgisi |T| = {np.linalg.norm(T):.3f} mm")
# RMS'i elle yeniden hesapla: sağ kameranın pozu (R R_i, R t_i + T)
top, n = 0.0, 0
for i in range(len(ol)):
    Ri = cv2.Rodrigues(rv[i])[0]
    pl = cv2.projectPoints(ol[i], rv[i], tv[i], K1, D1)[0]
    pr = cv2.projectPoints(ol[i], cv2.Rodrigues(R @ Ri)[0], R @ tv[i] + T.reshape(3, 1), K2, D2)[0]
    top += np.sum((pl.reshape(-1, 2) - il[i].reshape(-1, 2)) ** 2)   # OpenCV 5: köşeler (54, 2)
    top += np.sum((pr.reshape(-1, 2) - ir[i].reshape(-1, 2)) ** 2)
    n += 2 * len(ol[i])
print(f"  elle RMS = sqrt(toplam kare / (2 x {n//2} nokta)) = {np.sqrt(top / n):.4f} px")
print(f"  çift başına RMS (sol, sağ) en büyük: {pve.max(axis=0)}")
ortak = cv2.stereoCalibrate(ol, il, ir, K1.copy(), D1.copy(), K2.copy(), D2.copy(), boyut,
                            flags=cv2.CALIB_USE_INTRINSIC_GUESS, criteria=skr)
print(f"stereoCalibrate (ortak, CALIB_USE_INTRINSIC_GUESS): RMS {ortak[0]:.4f} px, "
      f"|T| = {np.linalg.norm(ortak[6]):.3f} mm, fx1 {ortak[1][0,0]:.2f}")
# E ve F'nin tanımı: E = [T]x R, F = K2^-T E K1^-1 (SZ 7.11, 7.29)
E_el = capraz(T) @ R
F_el = np.linalg.inv(K2).T @ E_el @ np.linalg.inv(K1)
print(f"E = [T]x R farkı {np.abs(E_el/np.linalg.norm(E_el) - E/np.linalg.norm(E)).max():.2e}; "
      f"F farkı {np.abs(F_el/F_el[2,2] - F/F[2,2]).max():.2e}")

# ================================================================ 3. Bouguet sıfırdan, alpha ve ROI
print("\n=== 3. Bouguet düzeltmesi: sıfırdan ve cv2.stereoRectify ===")
bg = bouguet(K1, D1, K2, D2, boyut, R, T)
R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(K1, D1, K2, D2, boyut, R, T.reshape(3, 1))
print(f"ortak dönme r_r açısı {np.degrees(np.linalg.norm(log_R(bg['r_r']))):.4f} derece; t = r_r T = {bg['t']}")
print(f"ek dönme wR açısı {np.degrees(np.linalg.norm(bg['ww'])):.4f} derece; t_yeni = R2 T = {bg['t_yeni']}")
for ad in ("R1", "R2", "P1", "P2", "Q"):
    print(f"  {ad} farkı (sıfırdan - OpenCV): {np.abs(bg[ad] - locals()[ad]).max():.2e}")
print("P1 =\n", P1, "\nP2 =\n", P2, "\nQ =\n", Q)
f, Bm = P1[0, 0], -P2[0, 3] / P1[0, 0]
print(f"düzeltilmiş odak f = {f:.3f} px, taban çizgisi B = -P2[0,3]/f = {Bm:.3f} mm")
for al in (-1, 0, 1):
    _, _, Pa, _, _, ra, rb = cv2.stereoRectify(K1, D1, K2, D2, boyut, R, T.reshape(3, 1), alpha=al)
    print(f"  alpha = {al:>2}: f = {Pa[0,0]:7.2f}, ROI1 = {ra}, ROI2 = {rb}, "
          f"ROI1 alanı %{100*ra[2]*ra[3]/(boyut[0]*boyut[1]):.1f}")

# ================================================================ 4. remap hattı ve epipolar doğrular
print("\n=== 4. remap hattı: haritayı bir kez kur, her karede remap ===")
t0 = time.perf_counter()
m1x, m1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, boyut, cv2.CV_16SC2)
m2x, m2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, boyut, cv2.CV_16SC2)
t_harita = (time.perf_counter() - t0) * 1e3
sureler = []
for i in range(60):
    t0 = time.perf_counter()
    dl = cv2.remap(gl[0], m1x, m1y, cv2.INTER_LINEAR)
    dr = cv2.remap(gr[0], m2x, m2y, cv2.INTER_LINEAR)
    if i >= 10:                                       # ilk 10 ısınma
        sureler.append((time.perf_counter() - t0) * 1e3)
print(f"iki harita kurulumu {t_harita:.1f} ms (bir kez); iki remap medyan {np.median(sureler):.3f} ms/çift")
# Ham çiftte epipolar doğruların eğimi: l2 = F x1
x1 = np.vstack([c.reshape(-1, 2) for c in il])
l2 = (F @ np.c_[x1, np.ones(len(x1))].T).T
aci = np.degrees(np.arctan(-l2[:, 0] / l2[:, 1]))    # ax + by + c = 0 doğrusunun yataya açısı
print(f"ham çift: epipolar doğrunun yataya açısı {aci.min():+.2f} .. {aci.max():+.2f} derece")
# Düzeltilmiş kameraların F'si: F = [e2]x P2 P1^+
e2 = P2 @ np.array([0, 0, 0, 1.0])                    # kamera 1 merkezinin görüntü 2'deki izdüşümü
Fd = capraz(e2) @ P2 @ np.linalg.pinv(P1)
Fd = Fd / np.abs(Fd).max()
print("düzeltilmiş F (en büyük elemana bölünmüş) =\n", Fd)
print("epipol e2 =", e2, "(üçüncü bileşen 0: sonsuzdaki nokta, x yönünde)")

# ================================================================ 5. satır hizalaması denetimi
print("\n=== 5. Satır hizalaması: düzeltilmiş görüntülerde köşe bul, |Δy| ===")


def satir_hatasi(Ra, Rb, Pa, Pb):
    """Her çifti remap ile düzelt, köşeleri yeniden bul; sağ-sol y farklarını döndür."""
    ma = cv2.initUndistortRectifyMap(K1, D1, Ra, Pa, boyut, cv2.CV_16SC2)
    mb = cv2.initUndistortRectifyMap(K2, D2, Rb, Pb, boyut, cv2.CV_16SC2)
    farklar = []
    for a, b in zip(gl, gr):
        ra_ = cv2.remap(a, *ma, cv2.INTER_LINEAR)
        rb_ = cv2.remap(b, *mb, cv2.INTER_LINEAR)
        oka, ca = cv2.findChessboardCorners(ra_, DESEN)
        okb, cb = cv2.findChessboardCorners(rb_, DESEN)
        if oka and okb:
            ca = cv2.cornerSubPix(ra_, ca, (11, 11), (-1, -1), kriter).reshape(-1, 2)
            cb = cv2.cornerSubPix(rb_, cb, (11, 11), (-1, -1), kriter).reshape(-1, 2)
            farklar.append(cb[:, 1] - ca[:, 1])
    return np.concatenate(farklar), len(farklar)


ham = np.concatenate([b.reshape(-1, 2)[:, 1] - a.reshape(-1, 2)[:, 1] for a, b in zip(il, ir)])
dy, nc = satir_hatasi(R1, R2, P1, P2)
print(f"ham çift:        ortalama |Δy| {np.abs(ham).mean():7.3f} px, en büyük {np.abs(ham).max():7.3f} px")
print(f"düzeltilmiş ({nc} çift): ortalama |Δy| {np.abs(dy).mean():.3f} px, RMS {np.sqrt(np.mean(dy**2)):.3f} px, "
      f"en büyük {np.abs(dy).max():.3f} px, ortalama Δy {dy.mean():+.3f} px")
print(f"eşik: RMS < 0.5 px -> {'GEÇTİ' if np.sqrt(np.mean(dy**2)) < 0.5 else 'KALDI'}")
# Aynı denetim görüntüsüz: ham köşeleri undistortPoints(R=R_i, P=P_i) ile doğrudan taşı
dyn = np.concatenate([cv2.undistortPoints(b, K2, D2, R=R2, P=P2).reshape(-1, 2)[:, 1]
                      - cv2.undistortPoints(a, K1, D1, R=R1, P=P1).reshape(-1, 2)[:, 1] for a, b in zip(il, ir)])
print(f"noktalarla (remap'siz): ortalama |Δy| {np.abs(dyn).mean():.3f} px, RMS {np.sqrt(np.mean(dyn**2)):.3f} px, "
      f"en büyük {np.abs(dyn).max():.3f} px")
# Duyarlılık: R'ye x ekseni çevresinde 0.1 derece hata ekle, düzeltmeyi yeniden kur
dyler = {}
for derece in (0.1, 0.5):
    Rh = rodrigues(np.array([np.radians(derece), 0, 0])) @ R
    Ra, Rb, Pa, Pb, _, _, _ = cv2.stereoRectify(K1, D1, K2, D2, boyut, Rh, T.reshape(3, 1))
    dyh, _ = satir_hatasi(Ra, Rb, Pa, Pb)
    dyler[derece] = dyh
    print(f"R'de x çevresinde {derece} derece hata: ortalama Δy {dyh.mean():+.3f} px, "
          f"RMS {np.sqrt(np.mean(dyh**2)):.3f} px; kuramsal f*θ = {f*np.radians(derece):.3f} px")

# ================================================================ 6. Q ile 3B ve bilinen uzaklık
print("\n=== 6. Q ile 3B: bilinen 25 mm kare kenarı ===")
aralik, zfark = [], []
for a, b in zip(il, ir):
    pa = cv2.undistortPoints(a, K1, D1, R=R1, P=P1).reshape(-1, 2)
    pb = cv2.undistortPoints(b, K2, D2, R=R2, P=P2).reshape(-1, 2)
    d = pa[:, 0] - pb[:, 0]
    X4 = (Q @ np.c_[pa, d, np.ones(len(d))].T).T
    X3 = X4[:, :3] / X4[:, 3:]
    zfark.append(X3[:, 2] - f * Bm / d)
    G = X3.reshape(DESEN[1], DESEN[0], 3)
    aralik.append(np.linalg.norm(np.diff(G, axis=1), axis=2).ravel())
    aralik.append(np.linalg.norm(np.diff(G, axis=0), axis=2).ravel())
aralik = np.concatenate(aralik)
print(f"komşu köşe uzaklığı: ortalama {aralik.mean():.3f} mm, std {aralik.std():.3f} mm (bilinen {KARE} mm); "
      f"bağıl hata %{100*abs(aralik.mean()-KARE)/KARE:.2f}")
print(f"Q ile Z ve fB/d farkı en çok {np.abs(np.concatenate(zfark)).max():.2e} mm")
pa = cv2.undistortPoints(il[0], K1, D1, R=R1, P=P1).reshape(-1, 2)
pb = cv2.undistortPoints(ir[0], K2, D2, R=R2, P=P2).reshape(-1, 2)
d1 = pa[:, 0] - pb[:, 0]
print(f"çift 01: disparite {d1.min():.2f} .. {d1.max():.2f} px, Z {f*Bm/d1.max():.1f} .. {f*Bm/d1.min():.1f} mm")
# reprojectImageTo3D ile aynı Q: tek pikselli disparite görüntüsünde dene
dimg = np.zeros((480, 640), np.float32)
x0, y0 = int(round(pa[0, 0])), int(round(pa[0, 1]))
dimg[y0, x0] = d1[0]
X_r3 = cv2.reprojectImageTo3D(dimg, Q)[y0, x0]
X_q = Q @ np.array([x0, y0, d1[0], 1.0])
print(f"reprojectImageTo3D ({x0},{y0}) = {X_r3}, elle Q = {X_q[:3]/X_q[3]}")

# ================================================================ 7. derinlik hatası ve arama aralığı
print("\n=== 7. Derinlik hatası: ΔZ ≈ Z^2 Δd / (f B) ===")
dd = 0.25
print(f"f = {f:.1f} px, Δd = {dd} px. Tablo: ΔZ (cm)")
B_lis = [50, 120, 200, 300]
Z_lis = [1, 2, 5, 10, 20]
print("  B (mm) | " + " | ".join(f"Z={z:>2} m" for z in Z_lis))
tablo = np.zeros((len(B_lis), len(Z_lis)))
for i, Bb in enumerate(B_lis):
    for j, Z in enumerate(Z_lis):
        tablo[i, j] = (Z * 1000) ** 2 * dd / (f * Bb) / 10
    print(f"  {Bb:>6} | " + " | ".join(f"{v:7.2f}" for v in tablo[i]))
# yaklaşık formül ile tam formül, ve Monte Carlo
Bb, Z = 120.0, 5000.0
d_ = f * Bb / Z
tam = f * Bb / (d_ - dd) - Z
print(f"B = 120 mm, Z = 5 m: d = {d_:.3f} px, yaklaşık ΔZ {Z**2*dd/(f*Bb):.1f} mm, tam (d-Δd) {tam:.1f} mm")
gur = rng.normal(0, dd, 200000)
Zs = f * Bb / (d_ + gur)
print(f"Monte Carlo (σ_d = {dd} px, 200000 örnek): std(Z) {Zs.std():.1f} mm, formül {Z**2*dd/(f*Bb):.1f} mm; "
      f"ortalama Z {Zs.mean():.1f} mm (yanlılık {Zs.mean()-Z:+.1f} mm)")
print("En büyük disparite ve numDisparities (16'nın katı):")
for Bb in B_lis:
    for Zmin in (0.5, 1.0):
        dmax = f * Bb / (Zmin * 1000)
        nd = int(np.ceil(dmax / 16) * 16)
        print(f"  B = {Bb:>3} mm, Z_min = {Zmin} m: d_max = {dmax:6.1f} px -> numDisparities = {nd}")

# ================================================================ 8. eş zamanlama
print("\n=== 8. Eş zamanlama: zaman farkı -> disparite ve derinlik hatası ===")
Bb, Z, v, vy = 120.0, 5000.0, 1500.0, 500.0           # mm, mm, mm/s yatay, mm/s dikey
d_ = f * Bb / Z
print(f"B = {Bb:.0f} mm, Z = {Z/1000:.0f} m, d = {d_:.3f} px; nesne yatay {v/1000} m/s, dikey {vy/1000} m/s")
for dt_ms in (0, 1, 5, 10, 20, 40):
    dt = dt_ms / 1000
    Dd = f * v * dt / Z                              # sağ kare dt geç: nesne +x'e kaydı
    dm = d_ - Dd
    Zm = f * Bb / dm if dm > 0 else np.inf
    print(f"  Δt = {dt_ms:>2} ms: Δd = {Dd:6.3f} px, Δy = {f*vy*dt/Z:5.3f} px, Z ölçülen {Zm/1000:7.3f} m, "
          f"bağıl hata %{100*(Zm-Z)/Z:6.1f} (doğrusal yaklaşık %{100*v*dt/Bb:5.1f})")
# IP kamera: iki 25 FPS akış, B kamerası 13 ms faz farkıyla çeker, ağ gecikmesi titrer, B 1 kare düşürür
N, per = 400, 40.0
ta = np.arange(N) * per
tb = 13.0 + np.arange(N) * per
tb = np.delete(tb, 150)                              # B akışında 150. kare kayboldu
var_a = ta + 60 + rng.exponential(15, len(ta))        # varış zamanı (ms): taban gecikme + titreşim
var_b = tb + 60 + rng.exponential(15, len(tb))
var_a, var_b = np.maximum.accumulate(var_a), np.maximum.accumulate(var_b)   # akış sırası korunur
m = min(len(ta), len(tb))
sira = np.abs(ta[:m] - tb[:m])                       # strateji 1: sıra numarasıyla eşle
j = np.abs(var_b[None, :] - var_a[:, None]).argmin(axis=1)
varis = np.abs(ta - tb[j])                           # strateji 2: en yakın varış zamanı
j = np.abs(tb[None, :] - ta[:, None]).argmin(axis=1)
damga = np.abs(ta - tb[j])                           # strateji 3: en yakın çekim zaman damgası
kabul = damga <= 20
for ad, x in (("sıra numarası", sira), ("varış zamanı", varis), ("zaman damgası", damga)):
    print(f"  {ad:>14}: ortalama |Δt| {x.mean():6.2f} ms, |Δt| > 20 ms olan çift %{100*np.mean(x>20):5.1f}")
print(f"  zaman damgası + 20 ms eşiği: {kabul.sum()}/{N} çift kabul, kabul edilenlerde en büyük |Δt| {damga[kabul].max():.1f} ms")

# ================================================================ 9. kalibrasyonsuz düzeltme
print("\n=== 9. Kalibrasyonsuz düzeltme: Hartley, stereoRectifyUncalibrated ===")
x1 = np.vstack([c.reshape(-1, 2) for c in il]).astype(np.float64)
x2 = np.vstack([c.reshape(-1, 2) for c in ir]).astype(np.float64)
x1u = cv2.undistortPoints(x1.reshape(-1, 1, 2), K1, D1, P=K1).reshape(-1, 2)
x2u = cv2.undistortPoints(x2.reshape(-1, 1, 2), K2, D2, P=K2).reshape(-1, 2)
sonuc_h = {}
for ad, a, b in (("ham noktalar", x1, x2), ("bozulması giderilmiş", x1u, x2u)):
    Fh, _ = cv2.findFundamentalMat(a, b, cv2.FM_8POINT)
    ok, Ha, Hb = cv2.stereoRectifyUncalibrated(a, b, Fh, boyut)
    ya = cv2.perspectiveTransform(a.reshape(-1, 1, 2), Ha).reshape(-1, 2)
    yb = cv2.perspectiveTransform(b.reshape(-1, 1, 2), Hb).reshape(-1, 2)
    fark = yb[:, 1] - ya[:, 1]
    sonuc_h[ad] = (Ha, Hb, fark)
    # epipolar uzaklık: x2'nin l2 = F x1 doğrusuna uzaklığı (piksel)
    l = (Fh @ np.c_[a, np.ones(len(a))].T).T
    art = np.abs(np.sum(l * np.c_[b, np.ones(len(b))], axis=1)) / np.hypot(l[:, 0], l[:, 1])
    print(f"  {ad}: epipolar uzaklık ortalama {art.mean():.3f} px; düzeltme sonrası ortalama |Δy| "
          f"{np.abs(fark).mean():.3f} px, RMS {np.sqrt(np.mean(fark**2)):.3f} px, en büyük {np.abs(fark).max():.3f} px")
Ha, Hb, _ = sonuc_h["bozulması giderilmiş"]
print("  H1 =\n", Ha / Ha[2, 2], "\n  H2 =\n", Hb / Hb[2, 2])
# H'nin düzeltilmiş görüntüde x yönünde ölçeği: sol üst ve sağ üst köşe arası
kos = np.array([[[0, 0]], [[639, 0]], [[0, 479]], [[639, 479]]], np.float64)
ka = cv2.perspectiveTransform(kos, Ha).reshape(-1, 2)
print(f"  H1 köşe görüntüleri (x, y): {np.round(ka, 1).tolist()}")
# aloeL/R: zaten düzeltilmiş çift; SIFT eşleşmelerinde Δy
al = cv2.imread(str(veri_yolu("aloeL.jpg")), cv2.IMREAD_GRAYSCALE)
ar = cv2.imread(str(veri_yolu("aloeR.jpg")), cv2.IMREAD_GRAYSCALE)
sift = cv2.SIFT_create(2000)
ka_, da_ = sift.detectAndCompute(al, None)
kb_, db_ = sift.detectAndCompute(ar, None)
es = cv2.BFMatcher().knnMatch(da_, db_, k=2)
for oran in (0.7, 0.5):                               # yaprak dokusu tekrarlı: oran testi sıkı olmalı
    iyi = [m for m, n in es if m.distance < oran * n.distance]
    pa_ = np.array([ka_[m.queryIdx].pt for m in iyi])
    pb_ = np.array([kb_[m.trainIdx].pt for m in iyi])
    dya = pb_[:, 1] - pa_[:, 1]
    dxa = pa_[:, 0] - pb_[:, 0]
    sat = np.abs(dya) < 1                             # satır kısıtını sağlayan eşleşmeler
    print(f"aloe {al.shape[1]}x{al.shape[0]}, oran {oran}: {len(iyi)} eşleşme, Δy medyan {np.median(dya):+.3f} px, "
          f"|Δy| < 1 px olan %{100*sat.mean():.1f}; bunlarda disparite %5-%95: "
          f"{np.percentile(dxa[sat],5):.1f} .. {np.percentile(dxa[sat],95):.1f} px, d < 0 olan {np.sum(dxa[sat]<0)}")

# ================================================================ şekiller
dl = cv2.remap(gl[0], m1x, m1y, cv2.INTER_LINEAR)
dr = cv2.remap(gr[0], m2x, m2y, cv2.INTER_LINEAR)
ul = cv2.warpPerspective(cv2.undistort(gl[0], K1, D1), Ha, boyut)
ur = cv2.warpPerspective(cv2.undistort(gr[0], K2, D2), Hb, boyut)
fig, ax = plt.subplots(3, 2, figsize=(10, 11))
for a_, im, bas in ((ax[0, 0], gl[0], "ham sol"), (ax[0, 1], gr[0], "ham sağ"),
                    (ax[1, 0], dl, "Bouguet düzeltilmiş sol"), (ax[1, 1], dr, "Bouguet düzeltilmiş sağ"),
                    (ax[2, 0], ul, "Hartley (kalibrasyonsuz) sol"), (ax[2, 1], ur, "Hartley (kalibrasyonsuz) sağ")):
    a_.imshow(im, cmap="gray")
    for yy in range(40, 480, 40):
        a_.axhline(yy, color="C1", lw=0.7)
    a_.set_title(bas); a_.axis("off")
x, y, w_, h_ = roi1
ax[1, 0].add_patch(plt.Rectangle((x, y), w_, h_, fill=False, ec="C2", lw=1.2))
x, y, w_, h_ = roi2
ax[1, 1].add_patch(plt.Rectangle((x, y), w_, h_, fill=False, ec="C2", lw=1.2))
fig.tight_layout(); fig.savefig(CIKTI / "0018_duzeltme.png", dpi=90); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(ham, bins=60, color="0.6", label="ham")
ax[0].set_xlabel("Δy = y_sağ - y_sol (px)"); ax[0].set_ylabel("köşe sayısı"); ax[0].set_title("ham çift")
kut = np.linspace(-2, 2, 81)
ax[1].hist(dy, bins=kut, alpha=0.8, label="Bouguet")
ax[1].hist(dyler[0.1], bins=kut, alpha=0.6, label="R'de 0,1° hata")
ax[1].hist(sonuc_h["bozulması giderilmiş"][2], bins=kut, alpha=0.6, label="Hartley")
ax[1].set_xlabel("Δy (px)"); ax[1].set_title("düzeltilmiş"); ax[1].legend()
fig.tight_layout(); fig.savefig(CIKTI / "0018_satir_hatasi.png", dpi=100); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
Zg = np.linspace(0.5, 20, 200)
for Bb in B_lis:
    ax[0].plot(Zg, (Zg * 1000) ** 2 * 0.25 / (f * Bb) / 10, label=f"B = {Bb} mm")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("Z (m), log"); ax[0].set_ylabel("ΔZ (cm), Δd = 0,25 px")
ax[0].grid(alpha=0.3); ax[0].legend(); ax[0].set_title("derinlik hatası")
dtg = np.linspace(0, 60, 200)
for Bb in (60, 120, 300):
    dm = f * Bb / 5000 - f * 1500 * dtg / 1000 / 5000
    ax[1].plot(dtg, np.where(dm > 0, 100 * (f * Bb / np.maximum(dm, 1e-9) - 5000) / 5000, np.nan),
               label=f"B = {Bb} mm")
ax[1].set_ylim(0, 200); ax[1].set_xlabel("Δt (ms)"); ax[1].set_ylabel("bağıl derinlik hatası (%)")
ax[1].set_title("eş zamanlama: Z = 5 m, 1,5 m/s yatay"); ax[1].grid(alpha=0.3); ax[1].legend()
fig.tight_layout(); fig.savefig(CIKTI / "0018_derinlik_hatasi.png", dpi=100); plt.close(fig)
print("\nPNG: 0018_duzeltme.png, 0018_satir_hatasi.png, 0018_derinlik_hatasi.png")
```

Gerçek çıktı (bu makine; süreler makineye özgüdür, diğer sayılar her çalıştırmada aynıdır):

```
OpenCV 5.1.0, NumPy 2.5.5

=== 1. Elle örnek: içe dönük (toe-in) sentetik çift ===
alfa = 16.2602 derece; yakınsama açısı 2*alfa = 32.5204
R = Rr Rl^T =
 [[ 0.8432  0.      0.5376]
 [ 0.      1.      0.    ]
 [-0.5376  0.      0.8432]]
T = -Rr C_r = [-0.192  0.     0.056]
X1 (sol kamera) = [-0.08  0.3   2.06]  X2 (sağ kamera) = [0.848 0.3   1.836]
ham pikseller: sol (300.5825, 312.8155), sağ (550.9368, 321.6993); dikey fark 8.8838 px
log(R) = [0.       0.567588 0.      ] (açı 32.5204 derece)
r_r =
 [[ 0.96  0.   -0.28]
 [ 0.    1.    0.  ]
 [ 0.28  0.    0.96]]
t = r_r T = [-0.2  0.  -0. ]  ww = [0. 0. 0.]
R1 =
 [[ 0.96  0.    0.28]
 [ 0.    1.    0.  ]
 [-0.28  0.    0.96]] 
R2 =
 [[ 0.96  0.   -0.28]
 [ 0.    1.    0.  ]
 [ 0.28  0.    0.96]]
H = K R_i K^-1 ile düzeltilmiş: sol (445.0000, 315.0000), sağ (395.0000, 315.0000)
disparite d = 50.0000 px; Z = fB/d = 2.0000 m (gerçek Z = 2.0)
Δd = 0.25: ΔZ ≈ Z^2 Δd/(fB) = 0.01000 m; tam: fB/(d-Δd) - Z = 0.01005 m
cv2.stereoRectify ile fark: R1 5.55e-17, R2 5.55e-17, P1 5.54e-06, P2 5.54e-06
cv2 P1 =
 [[500.         0.       320.102505   0.      ]
 [  0.       500.       240.039576   0.      ]
 [  0.         0.         1.         0.      ]] 
cv2 P2[0,3] = -99.99999999999999  (= -fB)

=== 2. Gerçek çift: köşeler, tek tek kalibrasyon, stereoCalibrate ===
13 çift kullanıldı, görüntü 640x480, çift başına 54 köşe
tek tek RMS: sol 0.4087 px, sağ 0.4586 px
K1: fx 536.07, fy 536.02, cx 342.37, cy 235.54
K2: fx 542.35, fy 541.62, cx 328.32, cy 246.95
stereoCalibrate (CALIB_FIX_INTRINSIC): RMS 0.4478 px
  R açısı 0.3117 derece, eksen-açı [ 0.000271  0.003531 -0.004129]
  T = [-83.6062     1.043028   1.324099] mm, taban çizgisi |T| = 83.623 mm
  elle RMS = sqrt(toplam kare / (2 x 702 nokta)) = 0.4478 px
  çift başına RMS (sol, sağ) en büyük: [1.230151 1.214321]
stereoCalibrate (ortak, CALIB_USE_INTRINSIC_GUESS): RMS 0.4447 px, |T| = 83.453 mm, fx1 535.75
E = [T]x R farkı 0.00e+00; F farkı 8.74e-16

=== 3. Bouguet düzeltmesi: sıfırdan ve cv2.stereoRectify ===
ortak dönme r_r açısı 0.1558 derece; t = r_r T = [-83.610382   0.870605   1.17634 ]
ek dönme wR açısı 1.0028 derece; t_yeni = R2 T = [-83.623189   0.         0.      ]
  R1 farkı (sıfırdan - OpenCV): 9.82e-15
  R2 farkı (sıfırdan - OpenCV): 3.43e-16
  P1 farkı (sıfırdan - OpenCV): 1.47e-06
  P2 farkı (sıfırdan - OpenCV): 1.47e-06
  Q farkı (sıfırdan - OpenCV): 1.47e-06
P1 =
 [[538.815762   0.       350.6119     0.      ]
 [  0.       538.815762 243.05368    0.      ]
 [  0.         0.         1.         0.      ]] 
P2 =
 [[   538.815762      0.          350.6119   -45057.492408]
 [     0.          538.815762    243.05368       0.      ]
 [     0.            0.            1.            0.      ]] 
Q =
 [[   1.          0.          0.       -350.6119  ]
 [   0.          1.          0.       -243.05368 ]
 [   0.          0.          0.        538.815762]
 [   0.          0.          0.011958   -0.      ]]
düzeltilmiş odak f = 538.816 px, taban çizgisi B = -P2[0,3]/f = 83.623 mm
  alpha = -1: f =  538.82, ROI1 = (0, 0, 640, 480), ROI2 = (0, 0, 640, 480), ROI1 alanı %100.0
  alpha =  0: f =  520.80, ROI1 = (0, 0, 640, 480), ROI2 = (0, 0, 640, 479), ROI1 alanı %100.0
  alpha =  1: f =  425.85, ROI1 = (37, 44, 566, 404), ROI2 = (51, 37, 560, 399), ROI1 alanı %74.4

=== 4. remap hattı: haritayı bir kez kur, her karede remap ===
iki harita kurulumu 7.3 ms (bir kez); iki remap medyan 0.353 ms/çift
ham çift: epipolar doğrunun yataya açısı -1.03 .. -0.38 derece
düzeltilmiş F (en büyük elemana bölünmüş) =
 [[ 0.  0.  0.]
 [ 0. -0.  1.]
 [-0. -1.  0.]]
epipol e2 = [-45057.492408      0.            0.      ] (üçüncü bileşen 0: sonsuzdaki nokta, x yönünde)

=== 5. Satır hizalaması: düzeltilmiş görüntülerde köşe bul, |Δy| ===
ham çift:        ortalama |Δy|  12.835 px, en büyük  22.976 px
düzeltilmiş (13 çift): ortalama |Δy| 0.130 px, RMS 0.202 px, en büyük 2.326 px, ortalama Δy +0.016 px
eşik: RMS < 0.5 px -> GEÇTİ
noktalarla (remap'siz): ortalama |Δy| 0.145 px, RMS 0.278 px, en büyük 3.769 px
R'de x çevresinde 0.1 derece hata: ortalama Δy +0.982 px, RMS 1.006 px; kuramsal f*θ = 0.940 px
R'de x çevresinde 0.5 derece hata: ortalama Δy +4.860 px, RMS 4.868 px; kuramsal f*θ = 4.702 px

=== 6. Q ile 3B: bilinen 25 mm kare kenarı ===
komşu köşe uzaklığı: ortalama 25.033 mm, std 0.388 mm (bilinen 25.0 mm); bağıl hata %0.13
Q ile Z ve fB/d farkı en çok 5.68e-14 mm
çift 01: disparite 108.27 .. 129.43 px, Z 348.1 .. 416.2 mm
reprojectImageTo3D (243,95) = [ -79.62675  -109.551384  398.6933  ], elle Q = [ -79.626747 -109.551387  398.693325]

=== 7. Derinlik hatası: ΔZ ≈ Z^2 Δd / (f B) ===
f = 538.8 px, Δd = 0.25 px. Tablo: ΔZ (cm)
  B (mm) | Z= 1 m | Z= 2 m | Z= 5 m | Z=10 m | Z=20 m
      50 |    0.93 |    3.71 |   23.20 |   92.80 |  371.18
     120 |    0.39 |    1.55 |    9.67 |   38.67 |  154.66
     200 |    0.23 |    0.93 |    5.80 |   23.20 |   92.80
     300 |    0.15 |    0.62 |    3.87 |   15.47 |   61.86
B = 120 mm, Z = 5 m: d = 12.932 px, yaklaşık ΔZ 96.7 mm, tam (d-Δd) 98.6 mm
Monte Carlo (σ_d = 0.25 px, 200000 örnek): std(Z) 96.9 mm, formül 96.7 mm; ortalama Z 5001.9 mm (yanlılık +1.9 mm)
En büyük disparite ve numDisparities (16'nın katı):
  B =  50 mm, Z_min = 0.5 m: d_max =   53.9 px -> numDisparities = 64
  B =  50 mm, Z_min = 1.0 m: d_max =   26.9 px -> numDisparities = 32
  B = 120 mm, Z_min = 0.5 m: d_max =  129.3 px -> numDisparities = 144
  B = 120 mm, Z_min = 1.0 m: d_max =   64.7 px -> numDisparities = 80
  B = 200 mm, Z_min = 0.5 m: d_max =  215.5 px -> numDisparities = 224
  B = 200 mm, Z_min = 1.0 m: d_max =  107.8 px -> numDisparities = 112
  B = 300 mm, Z_min = 0.5 m: d_max =  323.3 px -> numDisparities = 336
  B = 300 mm, Z_min = 1.0 m: d_max =  161.6 px -> numDisparities = 176

=== 8. Eş zamanlama: zaman farkı -> disparite ve derinlik hatası ===
B = 120 mm, Z = 5 m, d = 12.932 px; nesne yatay 1.5 m/s, dikey 0.5 m/s
  Δt =  0 ms: Δd =  0.000 px, Δy = 0.000 px, Z ölçülen   5.000 m, bağıl hata %   0.0 (doğrusal yaklaşık %  0.0)
  Δt =  1 ms: Δd =  0.162 px, Δy = 0.054 px, Z ölçülen   5.063 m, bağıl hata %   1.3 (doğrusal yaklaşık %  1.2)
  Δt =  5 ms: Δd =  0.808 px, Δy = 0.269 px, Z ölçülen   5.333 m, bağıl hata %   6.7 (doğrusal yaklaşık %  6.2)
  Δt = 10 ms: Δd =  1.616 px, Δy = 0.539 px, Z ölçülen   5.714 m, bağıl hata %  14.3 (doğrusal yaklaşık % 12.5)
  Δt = 20 ms: Δd =  3.233 px, Δy = 1.078 px, Z ölçülen   6.667 m, bağıl hata %  33.3 (doğrusal yaklaşık % 25.0)
  Δt = 40 ms: Δd =  6.466 px, Δy = 2.155 px, Z ölçülen  10.000 m, bağıl hata % 100.0 (doğrusal yaklaşık % 50.0)
   sıra numarası: ortalama |Δt|  37.96 ms, |Δt| > 20 ms olan çift % 62.4
    varış zamanı: ortalama |Δt|  21.44 ms, |Δt| > 20 ms olan çift % 40.8
   zaman damgası: ortalama |Δt|  13.04 ms, |Δt| > 20 ms olan çift %  0.2
  zaman damgası + 20 ms eşiği: 399/400 çift kabul, kabul edilenlerde en büyük |Δt| 13.0 ms

=== 9. Kalibrasyonsuz düzeltme: Hartley, stereoRectifyUncalibrated ===
  ham noktalar: epipolar uzaklık ortalama 0.278 px; düzeltme sonrası ortalama |Δy| 0.285 px, RMS 0.477 px, en büyük 3.899 px
  bozulması giderilmiş: epipolar uzaklık ortalama 0.132 px; düzeltme sonrası ortalama |Δy| 0.132 px, RMS 0.272 px, en büyük 3.825 px
  H1 =
 [[   0.985915   -0.017883 -146.284193]
 [   0.006937    1.005384    7.448154]
 [  -0.000003   -0.000001    1.      ]] 
  H2 =
 [[ 1.003271 -0.012123  2.395501]
 [ 0.013362  1.001576 -4.25473 ]
 [ 0.000005 -0.        1.      ]]
  H1 köşe görüntüleri (x, y): [[-146.3, 7.4], [484.6, 11.9], [-154.9, 489.3], [476.3, 494.7]]
aloe 1282x1110, oran 0.7: 432 eşleşme, Δy medyan +0.020 px, |Δy| < 1 px olan %72.2; bunlarda disparite %5-%95: 46.5 .. 109.3 px, d < 0 olan 4
aloe 1282x1110, oran 0.5: 201 eşleşme, Δy medyan +0.017 px, |Δy| < 1 px olan %93.0; bunlarda disparite %5-%95: 46.8 .. 110.1 px, d < 0 olan 0

PNG: 0018_duzeltme.png, 0018_satir_hatasi.png, 0018_derinlik_hatasi.png
```

Çıktının okunuşu:

- Bölüm 1: elle örneğin bütün ara sayıları tuttu (*d* = 50, *Z* = 2, Δ*Z* = 0,01). `t = r_r T` satırındaki `-0.`, 10⁻¹⁷ düzeyinde yuvarlama artığıdır. OpenCV *R*₁, *R*₂: fark 5,6×10⁻¹⁷.
- Bölüm 2: stereo RMS 0,4478 px; elle hesap aynı. Tek tek RMS'lerin karesel ortalaması 0,4344: kısıtın bedeli 0,013 px. Ortak kalibrasyon RMS'i 0,4447'ye indirdi ama *B*'yi 0,17 mm değiştirdi: iç parametre ile *T* arasında küçük bir ödünleşim vardır.
- Bölüm 3: sıfırdan Bouguet = OpenCV (*R*: 10⁻¹⁴; *P*, *Q*: 1,5×10⁻⁶, `float32` köşe hesabı). Kaynak notundaki ve müfredattaki "Bouguet yöntemi" böylece sayısal olarak doğrulandı.
- Bölüm 4: iki harita kurulumu bu çalıştırmada 7,3 ms (ilk çağrı ısınma içerir; çalıştırmalar arasında 0,5-7 ms gördük), iki `remap` 0,35 ms (640×480). Harita bir kez kurulduğu için kurulum süresi kare bütçesine girmez. Epipolar doğrular düzeltmeden önce −1,03°.. − 0,38° eğik; düzeltilmiş *F* tam olarak `[e_1]_(×)` biçiminde, epipol *x* yönünde sonsuzda.
- Bölüm 5: RMS 0,202 px < 0,5 eşiği. 0,1° dönme hatası 0,98 px kaydırır.
- Bölüm 6: 3B köşe aralığı 25,033 ± 0,388 mm; bilinen uzunluk %0,13 içinde. Bu çiftteki tahta 35-42 cm uzakta, disparite 108-129 px.
- Bölüm 7: Monte Carlo std 96,9 mm, formül 96,7 mm; yanlılık +1,9 mm (ikinci mertebe formül 1,87).
- Bölüm 8 ve 9: yukarıdaki matematik bölümlerinde yorumlandı.

![Taban çizgisine göre derinlik hatası ve zaman farkına göre bağıl derinlik hatası](gorsel/k5-sek-06.png)

*Şekil 6. Sol: Δ*d* = 0,25 px iken Δ*Z* (log-log). Doğrular eğimi 2 olan *Z*² yasasıdır; *B*'yi altıya katlamak (50 → 300 mm) hatayı altıda bire indirir. Sağ: *Z* = 5 m, yatay 1,5 m/s hareket; Δ*t*'ye göre bağıl hata. *B* = 60 mm'de 27 ms'de %200'ü aşar; *B* = 300 mm'de 60 ms'de %43.*

### Sık yapılan hatalar

**Hata 1: Düzeltilmiş görüntüde K ile çalışmak.** Belirti: derinlik yaklaşık %0,5 yanlış, *X* ana nokta farkı (8 px) kadar kayık. Neden: düzeltmeden sonra kamera değişti; iç matris artık *K*₁ değil, *P*₁'in ilk üç sütunudur (*f*′ = 538,8, *K*₁'de *f*ₓ = 536,1; *c*′ₓ = 350,6, *K*₁'de 342,4). Düzeltme: düzeltilmiş görüntüde her hesap *P*₁, *P*₂, *Q* ile yapılır; *B* = −*P*₂[0, 3]/*P*₂[0, 0].

**Hata 2: Ana nokta farkını unutmak.** Belirti: derinlik bütün sahnede orantısız; uzakta hata büyür, sonsuz derinlik sonlu çıkar. Neden: `flags=0` ile `c_(x,1) ≠ c_(x,2)`; sonsuz derinlik `d = c_(x,1) − c_(x,2)`'dedir. Bizde 5,95 px; düz *fB*/*d* derinliği %4-5 küçük verir. Düzeltme: varsayılan `STEREO_ZERO_DISPARITY`'yi kullan ya da her zaman *Q* ile (`reprojectImageTo3D`) çevir; *Q*[3, 3] farkı taşır.

**Hata 3: Birim ve işaret karışıklığı.** Belirti: derinlik 1000 kat ya da 25 kat yanlış; ya da negatif. Neden: *T*'nin birimi tahtanın birimidir. Kare kenarı 1 (birim yok) girilirse *B* "kare" birimindedir; 0,025 girilirse metre, 25 girilirse milimetre. Sol ve sağ görüntü yer değiştirirse *T*ₓ > 0 olur ve disparite negatife döner. Düzeltme: kare kenarını gerçek ölçüyle gir; ‖*T*‖'yi cetvelle ölçülen taban çizgisiyle karşılaştır; `P2[0,3] < 0` olduğunu denetle.

**Hata 4: Kareleri varış sırasıyla eşlemek.** Belirti: durağan sahnede derinlik doğru, hareketli nesnede derinlik sıçrıyor ya da yok; bir süre sonra bütün hareketli nesneler bozuluyor. Neden: iki IP akışı bağımsızdır; ağ titreşimi ve tek bir kayıp kare eşlemeyi kaydırır. Benzetimde sıra numarası çiftlerin %62,4'ünü 20 ms'den fazla ayırdı. Δ*Z*/*Z* ≈ *v*Δ*t*/*B*: 40 ms, 1,5 m/s, 12 cm'de %100. Düzeltme: donanım tetikleme; olmazsa çekim zaman damgası + eşik; damga farkını her çiftte kaydet.

**Hata 5: Kalibrasyondan sonra kamerayı oynatmak.** Belirti: ilk gün iyi, sonra disparite haritasında delikler artıyor. Neden: montajda 0,1°'lik eğilme satırları yaklaşık *fδ* ≈ 1 px kaydırır. Odak ya da yakınlaştırma değişirse *K* de değişir. Düzeltme: kameraları rijit bir çubuğa sabitle; odağı kilitle; Δ*y* denetimini (bölüm 11) düzenli çalıştır, Δ*y* RMS'i 0,5 px'i geçince yeniden kalibre et.

**Hata 6: Haritayı başka çözünürlükte kullanmak.** Belirti: düzeltilmiş görüntü kayık, satırlar tutmuyor. Neden: `stereoRectify`'a verilen `imageSize` ile kalibrasyon çözünürlüğü ve `initUndistortRectifyMap`'in boyutu aynı olmalıdır; *K* piksel birimindedir. Düzeltme: akış çözünürlüğü farklıysa önce *K*'ları ölçekle (Ders 0002, Hata 5), sonra `stereoRectify`'ı yeniden çağır; haritaları başlangıçta bir kez kur.

**Hata 7: Hartley düzeltmesinde bozulmayı gidermemek.** Belirti: görüntünün ortasında satırlar hizalı, kenarlarda 1-4 px kayık. Neden: homografi doğrusal olmayan lens bozulmasını düzeltemez. Bizde ham noktalarla RMS 0,477, bozulması giderilmiş noktalarla 0,272 px. Düzeltme: her kamerayı en azından tek tek kalibre et, önce `undistortPoints`, sonra `findFundamentalMat` ve `stereoRectifyUncalibrated`.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Düzeltilmiş bir stereo çiftin temel matrisi `F ∝ [e_1]_(×)`'tir. Epipoller nerededir?

a) İki görüntünün ana noktasında

b) *x* yönünde sonsuzda: (1, 0, 0)ᵀ

c) *y* yönünde sonsuzda: (0, 1, 0)ᵀ

d) Karşı kameranın merkezinin görüntüdeki sonlu izdüşümünde

**Soru 2.** *f* = 700 px, *B* = 100 mm, bir pikselin disparitesi *d* = 14 px. Derinlik nedir?

a) 0,5 m

b) 2 m

c) 5 m

d) 9,8 m

**Soru 3.** Aynı sistemde nesne 2 m'den 6 m'ye uzaklaşıyor; disparite ölçüm hatası Δ*d* aynı kalıyor. Derinlik hatası kaç katına çıkar?

a) 3 katına

b) Değişmez

c) √3 katına

d) 9 katına

**Soru 4.** *B* = 120 mm, iki IP kamera arasında 40 ms fark var, sağ kare 40 ms geç çekiliyor, nesne +*x* yönünde (sol kameradan sağ kameraya doğru) 1,5 m/s gidiyor. Ölçülen derinlik gerçeğin kaç katıdır?

a) Yaklaşık 2 katı: *Z*ₘ = *Z*/(1 − *v*Δ*t*/*B*) ve *v*Δ*t*/*B* = 0,5

b) 1,5 katı: bağıl hata *v*Δ*t*/*B* = 0,5

c) Aynı: derinlik zamandan bağımsızdır

d) Uzaklığa bağlıdır; *Z* bilinmeden söylenemez

**Soru 5.** `stereoRectifyUncalibrated` (Hartley) ile düzeltilmiş çiftten ne elde *edilemez*?

a) Yatay epipolar doğrular

b) Satır satır 1B eşleme

c) *Q* ile metrik derinlik (milimetre)

d) Disparite haritası

### Kendin yap

1. **Kâğıtta taban çizgisi tasarla.** Bir depo kapısına stereo çift koyacaksın. *f* = 700 px, *W* = 1280. Çalışma aralığı 1-6 m. Alt piksel eşleme Δ*d* = 0,2 px. (a) 6 m'de hata en çok 10 cm olsun: en küçük *B*? (b) Bu *B* ile 1 m'de *d*ₘₐₓ ve `numDisparities` (`minDisparity = 0`)? (c) Yakın kör bölge *Z* > *fB*/*W* nedir? (d) 25 FPS'de yarım kare (20 ms) eş zamanlama farkı ve 1 m/s yatay harekette 6 m'de bağıl hata? **Cevap:** (a) *B* ≥ *Z*²Δ*d*/(*fε*) = 36·10⁶·0,2/(700·100) = 7,2·10⁶/70000 = 102,9 mm; *B* = 105 mm al. (b) *d*ₘₐₓ = 700·105/1000 = 73,5 px; ⌈73,5/16⌉ = 5, `numDisparities` = 80. (c) *Z* > 700·105/1280 = 57,4 mm; 1 m'de ortak görüş (1280 − 73,5)/1280 = %94. (d) *v*Δ*t*/*B* = 1000·0,02/105 = 0,19: tam ifade 1/(1 − 0,19) − 1 = %23,5. Geometrik hata (10 cm, %1,7) eş zamanlama hatasının yanında önemsizdir: bu kurulumda önce donanım tetikleme gerekir.
2. **Bayrağı kapat.** Koddaki bölüm 3'te `stereoRectify`'ı `flags=0` ile çağır. `c′_(x,1)`, `c′_(x,2)` ve *Q*'nun son satırını yazdır. Çift 01'in köşelerinden *d*'yi hesapla; derinliği (i) *Q* ile, (ii) düz *fB*/*d* ile bul. Hangisi bölüm 6'daki (bayrak açık) sonuçla aynıdır? **Cevap:** Bu makinede ölçülen: `c′_(x,1) = 353,585`, `c′_(x,2) = 347,639`, fark 5,946 px; `c′_y = 243,054` ikisinde aynı. *Q*'nun son satırı (0, 0, 0,011958, −0,071107): −0,071107 = 5,946/(−83,623). Çift 01'de disparite 114,22-135,37 px (bayrak açıkken 108,27-129,43; fark 5,95). (i) *Q* ile *Z* = 348,1-416,2 mm: bayrak açıkkenkiyle aynı. (ii) düz *fB*/*d* = 332,8-394,5 mm: %4-5 küçük. Ders: bayrak 0 iken derinliği yalnız *Q* ile çevir.
3. **Medium yazısı.** Başlık önerisi: "İki kamera, bir cetvel: stereo düzeltme ve neden 40 milisaniye derinliğinizi iki katına çıkarır". Üç şekil: (1) Şekil 2'deki ham ve düzeltilmiş çift, yatay çizgilerle; (2) Şekil 6 sol, log-log *Z*² yasası; (3) Şekil 4'teki zaman çizelgesi. Ana fikir: "düzeltme geometriyi, eş zamanlama zamanı hizalar; ikisinin hatası da disparite hatası olarak görünür". **Cevap (taslak iskelet):** Giriş: iki ucuz IP kamerayla derinlik denemesi; durağan sahnede iyi, yürüyen insanda saçma. 1) Epipolar doğru ve "düzeltme = iki sanal kamera" (Şekil 1). 2) Bouguet: yarım dönme + taban çizgisine hizalama; 10 satır NumPy ile OpenCV'nin aynısı. 3) *Z* = *fB*/*d* ve Δ*Z* ≈ *Z*²Δ*d*/(*fB*); taban çizgisi seçim formülü. 4) Satır hizalaması ile kalite: 0,1° = 1 piksel. 5) Eş zamanlama: Δ*Z*/*Z* ≈ *v*Δ*t*/*B*, kayıp karenin sıra eşlemesini nasıl kalıcı bozduğu. Kapanış: kontrol listesi (birim, bayrak, ROI, zaman damgası, düzenli Δ*y* denetimi).

## Konu 6: Stereo eşleme: blok eşleme ve SGM

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0018](0018-stereo-duzeltme-ve-disparite.html)): Düzeltilmiş çiftte *f* = 700 piksel, *B* = 0,12 m, *d* = 20 piksel. Derinlik kaçtır? Disparitede 0,25 piksellik hata derinliği ne kadar bozar?

**Soru 2.** Soru 2 ([Ders 0018](0018-stereo-duzeltme-ve-disparite.html)): Düzeltme (rectification) eşleme aramasını neden tek boyuta indirir?

**Soru 3.** Soru 3 ([Ders 0005](0005-konvolusyon-ve-goruntu-filtreleme.html)): *k*×*k* kutu ortalamasını integral görüntüyle her pencere boyunda kaç okumayla hesaplarsın?

### Neden gerekli

Ders 0018 düzeltilmiş bir çift üretti ve *Z* = *fB*/*d* formülünü verdi. Formülde *d* bilinmiyor. Her piksel için *d*'yi bulan adım stereo eşlemedir (stereo matching). Derinlik haritasının kalitesi tümüyle bu adıma bağlıdır.

- **Doğruluk.** Yanlış eşleşen piksel yanlış derinlik verir. Disparitede 1 piksellik hata, 4 m'de *fB* = 84 iken yaklaşık 19 cm derinlik hatasıdır. Bir robot boş yere durur ya da engele çarpar.
- **Boşluklar.** Örtülü bölge, düz duvar ve tekrarlı desen eşleşmez. Bu pikselleri işaretlemezsen yanlış derinliği gerçek sanarsın. İşaretlersen haritada delik kalır; doldurmak ayrı bir iştir.
- **Hız.** Maliyet hacmi *W*·*H*·*D* boyludur. 640×480 karede *D* = 128 için 39 milyon maliyet eder. 30 FPS'de saniyede bir milyardan fazla maliyet hesaplanır. Yöntem ve parametre seçimi FPS'i 10 kattan fazla değiştirir (kod 12. bölüm).
- **Işık.** İki kameranın pozlaması ve kazancı hiçbir zaman tam aynı değildir. SAD bu farkta çöker; census çökmez (kod 3. bölüm: dokulu bölgede %36,8'e karşı %0,48 kötü piksel).
- **Öğrenilmiş yöntemlerin temeli.** RAFT-Stereo gibi ağlar da bir korelasyon (maliyet) hacmi kurar ve bunu yinelemeyle düzgünleştirir ([Ders 0029](0029-raft-optik-akis.html)). Bu dersin kavramları orada aynen geçer.

Bu derste kamera karesi yerine OpenCV örnek görüntüsü (`aloeL.jpg`, `aloeR.jpg`; düzeltilmiş çift) kullanılır. Ayrıca disparitesi bilinen sentetik bir çift kurulur. Sentetik çiftte her yöntemin hatasını bölge bölge ölçeriz.

### Sezgi

Sol görüntüde bir piksel seç. Eşi sağ görüntüde aynı satırda, biraz soldadır. Ne kadar solda olduğunu bilmiyorsun. Her aday kaymayı *d* = 0, 1, …, *D* − 1 dene. Her adayda iki pikselin (ya da çevrelerindeki küçük pencerelerin) ne kadar benzemediğini bir sayıyla ölç. Bu sayı maliyettir (cost). Bütün pikseller ve bütün adaylar için maliyetler üç boyutlu bir kutu oluşturur: maliyet hacmi (cost volume). Her pikselin sütununda en küçük maliyeti seçersen disparite haritası çıkar. Bu seçime "kazanan her şeyi alır" (winner-takes-all, WTA) denir. Şekil 1 bu düzeni gösterir.

![Sol ve sağ satırda aday kaymalar ve maliyet hacmi](gorsel/k6-sek-01.png)

*Şekil 1. Solda: sol görüntünün *x* pikseli için sağ görüntüde aynı satırdaki *D* aday. Sağda: bütün adayların maliyeti *C*(*x*, *y*, *d*) hacmini doldurur. Mavi sütun bir pikselin *D* maliyetidir; WTA bu sütunun en küçüğünü (turuncu hücre) seçer.*

Tek pikselin parlaklığı güvenilir bir benzerlik ölçüsü değildir. Gürültü vardır; aynı parlaklıkta çok piksel vardır. Bu yüzden pikselin çevresindeki bir pencereyi karşılaştırırız: blok eşleme (block matching). Pencere büyüdükçe gürültü ortalanır, ama pencere bir nesnenin kenarına taşarsa iki farklı derinliği karıştırır.

İkinci yol pencereyi küçük tutup komşu pikseller arasında bir anlaşma aramaktır: "komşu pikselin disparitesi genelde aynıdır, bazen 1 değişir, nadiren çok değişir." Bu kuralı bir enerjiye yazarız. Enerjiyi bütün görüntüde en küçük yapmak zordur. Yarı küresel eşleme (semi-global matching, SGM), enerjiyi 8 doğru boyunca ayrı ayrı ve kesin olarak en küçük yapar, sonra sonuçları toplar. Bu ders iki yolu da sıfırdan yazar.

### Matematik: adım adım

**Gösterim.** `I_L, I_R` düzeltilmiş sol ve sağ gri görüntüdür. Sol görüntü taban (base) görüntüdür. *p* = (*x*, *y*) sol pikseldir. Disparitesi *d* ise eşi *q* = (*x* − *d*, *y*) sağ pikseldir. Hirschmüller bu eşlemeyi `e_bm (p, d) = [p_x − d, p_y]^T` diye yazar (SGM §II-A). SZ ise (*x*′, *y*′) = (*x* + *d*, *y*) yazar (SZ §11.1.1); işaret kuralı farklıdır, içerik aynıdır. Bu derste her yerde *x* − *d* kullanılır. *W*ₚ pikselin çevresindeki *N* = *k*×*k* pencerededir. SZ, Szeliski'nin kitabıdır; SGM, Hirschmüller'in 2008 makalesidir (kaynak bölümü). Kod çıktısında ondalık ayırıcı noktadır; metinde virgüldür.

**Dört adım.** SZ §11.3, Scharstein-Szeliski sınıflamasını verir. Yoğun stereo yöntemleri şu adımların bir alt kümesini yapar: (1) eşleme maliyetinin hesabı, (2) maliyetin toplanması (aggregation), (3) disparite hesabı ve eniyileme, (4) disparitenin iyileştirilmesi. Blok eşleme 1-2-3'ü yapar. SGM 1-3'ü yapar; 2. adımın yerine yollar boyunca eniyileme koyar. Sol-sağ denetimi, benek filtresi ve boşluk doldurma 4. adımdır.

#### 1. Eşleme maliyetleri: SAD, SSD, NCC, census

Pencere içindeki piksel çiftleri `a_i = I_L (p_i)`, `b_i = I_R (p_i − (d, 0))`, *i* = 1, …, *N*.

![Formül: C_{\mathrm{SAD}}(p, d) = \sum_{i=1}^{N} |a_i - b_i| \quad \text{(SZ 8.3)}, \qquad C_{\mathrm{SSD}}(p, d) = \sum_{i=1}^{N} (a_i - b_i)^2 \quad \text{(SZ 8.1)}](gorsel/k6-form-01.png)

![Formül: \mathrm{NCC}(p, d) = \frac{\sum_i (a_i - \bar a)(b_i - \bar b)}{\sqrt{\sum_i (a_i - \bar a)^2}\ \sqrt{\sum_i (b_i - \bar b)^2}}, \quad \bar a = \tfrac1N \sum_i a_i,\ \bar b = \tfrac1N \sum_i b_i \quad \text{(SZ 8.11-8.13)}](gorsel/k6-form-02.png)

NCC bir benzerliktir; [−1, 1] aralığındadır. Maliyet olarak `C_NCC = 1 − NCC` kullanılır. Kodda bütün maliyetler toplam yerine pencere ortalamasıdır (toplam bölü *N*); argmin değişmez.

**Census dönüşümü (census transform).** Zabih ve Woodfill'in yöntemidir (SZ §11.3.1). Her piksel için penceredeki her komşu bir bit verir: komşu merkezden küçükse 1, değilse 0.

![Formül: \xi(p, p') = \begin{cases} 1, & I(p') \lt I(p) \\ 0, & \text{aksi hâlde} \end{cases}, \qquad \mathrm{cen}(p) = \big(\xi(p, p')\big)_{p' \in W_p \setminus \{p\}}](gorsel/k6-form-03.png)

5×5 pencerede 24 bitlik bir dizi çıkar. Maliyet iki dizinin Hamming uzaklığıdır: farklı bit sayısı, `C_cen (p, d) = Ham(cen_L (p), cen_R (p − (d, 0)))`. Aralık 0-24'tür. Kodda 24 bit bir `uint32`'ye paketlenir; Hamming uzaklığı `np.bitwise_count(cL ^ cR)` ile bulunur. İstersen bu piksel maliyeti ayrıca bir pencerede toplanır.

#### 2. Işık değişimine dayanım: ispatlar

İki kameranın kazancı ve siyah seviyesi farklıdır. Basit model kazanç-kayma (bias-gain) modelidir (SZ 8.8): sağ görüntüde *b*ᵢ′ = *αb*ᵢ + *β*, *α* > 0. Bu derste kayma (bias), parlaklığın sabit ötelenmesidir (offset) *β*; sinir ağındaki sapma (bias) değildir. Doğru eşte *b*ᵢ = *a*ᵢ olsun (gürültüsüz).

![Türetme kartı: 2. Işık değişimine dayanım: ispatlar](gorsel/k6-tur-01.png)

*Türetme kartı: Işık değişimine dayanım: ispatlar (adımlar numaralı, sonuç kutusu en altta).*

#### 3. Maliyet hacmi ve blok eşleme

![Türetme kartı: 3. Maliyet hacmi ve blok eşleme](gorsel/k6-tur-02.png)

*Türetme kartı: Maliyet hacmi ve blok eşleme (adımlar numaralı).*

#### 4. Pencere boyu ödünleşimi

Model: *a*ᵢ = *s*ᵢ + *n*ᵢ, *b*ᵢ = *s*ᵢ′ + *m*ᵢ. *s* gerçek sahne, *n*, *m* bağımsız 𝒩(0, *σ*²) gürültü. SSD üzerinde çalışalım.

![Türetme kartı: 4. Pencere boyu ödünleşimi](gorsel/k6-tur-03.png)

*Türetme kartı: Pencere boyu ödünleşimi (adımlar numaralı, sonuç kutusu en altta).*

#### 5. Alt piksel disparite: parabol uydurma

WTA tamsayı *d* verir. Gerçek disparite süreklidir. SZ §11.4.1, eğri uydurmayı en kolay yol olarak verir. SGM §II-C, en küçük maliyetin iki komşusundan bir parabol geçirir.

![Türetme kartı: 5. Alt piksel disparite: parabol uydurma](gorsel/k6-tur-04.png)

*Türetme kartı: Alt piksel disparite: parabol uydurma (adımlar numaralı).*

#### 6. Hata kaynakları

- **Doku yokluğu (textureless).** Pencerede *s*ᵢ sabitse her adayda Δᵢ = 0'dır. Bütün adayların maliyeti aynı dağılımdan gelir: Σᵢ(*n*ᵢ − *m*ᵢ)². Argmin yalnız gürültüye bağlıdır; *D* aday arasında rastgeledir. Kod 6. bölüm: dokusuz bölgede census 7×7 %82,64 kötü, ortanca hata 7,71 piksel. Pencere büyütmek ancak pencere bölgenin dışındaki dokuya erişince yardım eder.
- **Tekrarlı desen (repetitive pattern).** Desen *P* periyotluysa *s*(*x*) = *s*(*x* + *P*). Doğru *d*'nin yanında *d* ± *P*, *d* ± 2*P* da aynı maliyeti alır. Maliyet eğrisinin birkaç eşit çukuru vardır. Kod: periyot 10; hataların en sık değerleri 10 ve 19 piksel (yaklaşık bir ve iki periyot). Pencere desenin dışına taşacak kadar büyürse belirsizlik çözülür: SAD 21×21'de %14,59.
- **Örtülme (occlusion).** Ön plan nesnesinin sol yanındaki arka plan, sol kameradan görünür, sağ kameradan görünmez. Bu piksellerin doğru eşi yoktur. WTA yine bir *d* seçer; seçim anlamsızdır. Sentetik çiftte 2100 örtülü piksel vardır (Şekil 4'te kırmızı). Çözüm onları tespit etmektir: sol-sağ denetimi (Bölüm 9).
- **Görüş dışı.** Sol görüntünün sol kenarındaki *x* < *d* pikselleri sağ kameranın görüş alanının dışındadır. OpenCV ilk `numDisparities` sütunu hep geçersiz verir (kod 10-11. bölüm).
- **Yansıma (reflection, specularity).** Parlak yüzeydeki ışık lekesi, yüzeyin değil yansıyan kaynağın derinliğinde görünür. Sonsuzdaki bir kaynağın lekesi iki görüntüde aynı yerdedir: *d* = 0. Parlaklık sabitliği (brightness constancy, SZ §8.1) bozulur. Sentetik çiftte leke iki görüntüde aynı yere eklendi. SAD orada %81,56 kötüdür; NCC %37,61; census %13,38. Census'un dayanımı lekenin düzgün olmasındandır: yumuşak bir ek, 5×5 penceredeki sırayı çoğu yerde bozmaz. Dokulu bir yansıma (ayna, cam vitrin) her maliyeti yanıltır; çünkü yansıyan sahne kendi derinliğinde gerçekten eşleşir.

#### 7. SGM: enerji, cezalar ve yol yinelemesi

**Enerji.** SZ (11.8)-(11.10), küresel yöntemlerin enerjisini veri terimi artı düzgünlük terimi olarak yazar. SGM bu enerjiyi iki sabit cezayla kurar (SGM 11):

![Formül: E(D) = \sum_p \Big( C(p, D_p) + \sum_{q \in N_p} P_1\, T\big[|D_p - D_q| = 1\big] + \sum_{q \in N_p} P_2\, T\big[|D_p - D_q| \gt 1\big] \Big)](gorsel/k6-form-04.png)

*T*[·] koşul doğruysa 1, değilse 0'dır. *N*ₚ, *p*'nin komşularıdır.

- ***P*₁** 1 piksellik değişimin küçük cezasıdır. Eğik ve eğri yüzeyde disparite yavaş yavaş değişir; *P*₁ bunu ucuz tutar.
- ***P*₂** daha büyük her değişimin sabit cezasıdır. Değişimin boyundan bağımsızdır; bu yüzden süreksizliği korur: 20 piksellik sıçrama da 2 piksellik sıçrama kadar ceza alır.
- ***P*₂ ≥ *P*₁** her zaman sağlanmalıdır (SGM §II-B). Aşağıdaki türetme bu koşulu kullanır.
- **Gradyana uyarlanan *P*₂.** Derinlik süreksizliği çoğunlukla parlaklık kenarıyla çakışır. SGM §II-B, `P_2 = P_2′/|I_bp − I_bq|` önerir: kenarda ceza düşer, sıçrama oraya yerleşir. SZ (11.11) aynı fikri genel biçimde yazar. Alıştırma 2 bunu dener.

**Neden yarı küresel.** İki boyutta *E*(*D*)'nin en küçüğünü bulmak süreksizliği koruyan birçok enerji için NP-tamdır (SGM §II-B; SZ §11.5.1: NP-zor). Tek bir doğru boyunca ise dinamik programlama (dynamic programming) kesin en küçüğü polinom sürede bulur. Yalnız satırlar boyunca çözmek satırlar arasında bağ kurmaz; yatay çizgiler (streaking) çıkar. SGM, maliyeti birçok yönden 1B olarak toplar (SGM §II-B; SZ §11.5.1, (11.14)'ün 8 yönden hesaplanması).

![SGM: pikselde biten sekiz yol ve bir adımın yinelemesi](gorsel/k6-sek-02.png)

*Şekil 2. Solda: SGM, *p*'de biten 8 düz yolun maliyetini toplar (SGM Şekil 2 ve §II-B; makale 16 yön önerir, en az 8). Sağda: yol üzerinde bir adım. *p*'de *d*'ye gelmenin dört yolu vardır: aynı disparite (ceza yok), bir komşu disparite (*P*₁), daha uzak her disparite (*P*₂).*

**Yol yinelemesinin türetmesi.** *r* yönünde bir yol: *p*₀, *p*₁, …, *p*ₖ = *p*, *p*ⱼ = *p*ⱼ₋₁ + *r*. Yol boyunca disparite dizisi (*d*₀, …, *d*ₖ). (11)'in yola kısıtlanmış hâli, komşu olarak yalnız öncülü alır:

![Formül: E_r(d_0, \dots, d_k) = \sum_{j=0}^{k} C(p_j, d_j) + \sum_{j=1}^{k} V(d_j - d_{j-1}), \qquad V(\Delta) = \begin{cases} 0, & \Delta = 0 \\ P_1, & |\Delta| = 1 \\ P_2, & |\Delta| \gt 1 \end{cases}](gorsel/k6-form-05.png)

![Türetme kartı: 7. SGM: enerji, cezalar ve yol yinelemesi](gorsel/k6-tur-05.png)

*Türetme kartı: SGM: enerji, cezalar ve yol yinelemesi (adımlar numaralı).*

**Normalleştirme ve sınır.** *L*′ yol boyunca hep büyür; sayılar taşar. SGM (13) öncülün en küçüğünü çıkarır:

![Formül: L_r(p, d) = C(p, d) + \min\Big( L_r(p-r, d),\ L_r(p-r, d \pm 1) + P_1,\ \min_i L_r(p-r, i) + P_2 \Big) - \min_k L_r(p-r, k).](gorsel/k6-form-06.png)

![Türetme kartı: 7. SGM: enerji, cezalar ve yol yinelemesi](gorsel/k6-tur-06.png)

*Türetme kartı: SGM: enerji, cezalar ve yol yinelemesi (adımlar numaralı).*

#### 8. Neden 8 yön

Tek yönde (soldan sağa) her satır ayrı çözülür. Yolun başındaki pikseller hiç düzgünleşmez; bir hata sonraki piksellere taşınır. Satırlar arasında bağ yoktur; yatay çizgiler çıkar (Şekil 7, en solda). İki karşıt yatay yön çizgileri kısaltır ama dikey bağı yine kurmaz. Dikey ve köşegen yönler bu bağı kurar. SGM §II-B en az 8, iyi kapsam için 16 yön ister. Kod 7. bölüm, dokusuz bölgede kötü piksel oranını 1, 2, 4, 8 yönde 82,77 → 79,73 → 75,66 → 70,19 olarak ölçer; tekrarlı bölgede 54,89 → 20,84.

Köşegen yönün uygulaması: *r* = (1, 1) yönünde *L*(*y*, *x*)'in öncülü *L*(*y* − 1, *x* − 1)'dir. Sütun sütun ilerlenir: *x* sütununun 1. satırdan sonraki pikselleri, *x* − 1 sütununun bir satır yukarı kaydırılmış değerlerini öncül alır; 0. satırda yol yeni başlar. Öteki üç köşegen, görüntü çevrilerek bu yöne indirgenir; dikey yönler devrik alınarak yatay yöne indirgenir (`yon_L`).

#### 9. Sol-sağ tutarlılık denetimi

![Örtülme ve sol-sağ denetimi: tek satır](gorsel/k6-sek-03.png)

*Şekil 3. Tek satırda örtülme. Arka plan *d* = 2, ön plan (mavi) *x* = 5..7, *d* = 5. Sağ görüntüde ön plan *x* = 0..2'yi kapatır. Sol görüntünün *x* = 2..4 pikselleri (turuncu) sağda görünmez; doğru eşleri yoktur. Sol-sağ denetimi bu pikselleri reddeder. Kod 1d aynı satırı denetler.*

![Türetme kartı: 9. Sol-sağ tutarlılık denetimi](gorsel/k6-tur-07.png)

*Türetme kartı: Sol-sağ tutarlılık denetimi (adımlar numaralı).*

#### 10. Benzersizlik oranı, benek filtresi, boşluk doldurma

- **Benzersizlik oranı (uniqueness ratio) *u*.** OpenCV belgesi: en iyi maliyet ikinciyi yüzde *u* payla "yenmeli". Bu derste ve OpenCV uygulamasında en iyinin ±1 komşuları ikinci sayılmaz (parabol çukurunun parçasıdır). Kural: |*d* − *d*\*| > 1 olan her *d* için *S*(*d*) (100 − *u*) ≥ *S*(*d*\*)·100; değilse piksel geçersiz. Düz ya da tekrarlı bölgede iki çukur benzer derinliktedir; kural bunları atar. Kod 9. bölüm: SAD 7×7'de *u* = 10 piksellerin %12'sini atar, kalanlarda kötü oranı %16,24'ten %6,05'e iner. Belge 5-15 aralığını önerir.
- **Benek filtresi (speckle filter).** SGM §II-E.1: disparite haritası bölütlenir; 4-komşuluda komşuların disparitesi en çok 1 farklıysa aynı bölgedir. Belli bir boydan küçük bölgeler geçersiz yapılır: bunlar genelde düşük doku, yansıma ya da gürültü kaynaklı "tepeler"dir (peaks). OpenCV karşılığı `cv2.filterSpeckles(img, newVal, maxSpeckleSize, maxDiff)`; `StereoSGBM`'de `speckleWindowSize` ve `speckleRange`. Kodda kendi BFS sürümümüz OpenCV ile piksel piksel aynıdır (2096 piksel silindi, fark 0). Disparite 16 ile çarpılı olduğundan 1 piksellik fark `maxDiff = 16`'dır.
- **Boşluk doldurma (hole filling).** SGM (18): örtülü piksel yalnız arka plandan, yani daha küçük disparitelerden doldurulur (8 yönde bulunan değerlerin ikinci küçüğü); yanlış eşleşme ise bütün komşulardan (ortanca) doldurulur. Bu derste yalınlaştırılmış biçim kullanılır: satır boyunca en yakın geçerli sol ve sağ değerin küçüğü. Kod 9. bölüm: örtülü bölgede küçüğü seçmek %4,90 kötü, büyüğü (ön plan) seçmek %98,90 kötü verir. Kural fizikseldir: örtülen şey her zaman arkadadır.

#### 11. WLS filtresi: kenar korumalı düzgünleştirme

Doldurulmuş harita yine de pürüzlüdür ve kenarlar görüntü kenarına oturmayabilir. Ağırlıklı en küçük kareler (weighted least squares, WLS) filtresi, haritayı görüntü kenarlarına uyarak düzgünleştirir. OpenCV belgesine göre `DisparityWLSFilter`, WLS'nin hızlı bir biçimini (Fast Global Smoother) ve isteğe bağlı sol-sağ güvenini kullanır. Genel WLS enerjisi şudur (*f* girdi disparitesi, *g* sol görüntü, *c*ₚ güven, *u* çıktı):

![Formül: E(u) = \sum_p c_p (u_p - f_p)^2 + \lambda \sum_{(p, q)} w_{pq}(g)\,(u_p - u_q)^2, \qquad w_{pq} = \exp\!\big(-|g_p - g_q| / \sigma_c\big).](gorsel/k6-form-07.png)

![Türetme kartı: 11. WLS filtresi: kenar korumalı düzgünleştirme](gorsel/k6-tur-08.png)

*Türetme kartı: WLS filtresi: kenar korumalı düzgünleştirme (adımlar numaralı).*

#### 12. OpenCV: `StereoBM` ve `StereoSGBM` parametreleri

**`StereoSGBM` makaleden nasıl ayrılır** (OpenCV belgesi): piksel yerine blok eşler (`blockSize`; 1 verilirse piksel bazlı olur); MI yoktur, piksel maliyeti Birchfield-Tomasi'dir; varsayılan tek geçişlidir ve 8 yerine 5 yön kullanır; `MODE_HH` tam iki geçişli 8 yön sürümüdür ve *O*(*W* · *H* · `numDisparities`) bayt bellek ister. StereoBM'den ön süzme (x-Sobel) ve son işlemeler (benzersizlik, parabol, benek) alınmıştır. `MODE_SGBM_3WAY` ve `MODE_HH4` belgede ayrıntılı anlatılmaz; bu derste yalnız süreleri ölçülür.

- `minDisparity`, `numDisparities`: arama aralığı [*d*ₘᵢₙ, *d*ₘᵢₙ + *D*). *D* 16'nın katıdır (kaynak notu). İlk *d*ₘᵢₙ + *D* sütun hep geçersizdir.
- `blockSize`: tek sayı. SGBM'de 3-11 tipiktir.
- `P1`, `P2`: Bölüm 7'nin cezaları; *P*₂ > *P*₁. Belge önerisi *P*₁ = 8·*c*ₙ·*b*², *P*₂ = 32·*c*ₙ·*b*² (*c*ₙ kanal sayısı, *b* blok boyu). Maliyet blok toplamı olduğundan cezalar da *b*² ile ölçeklenir.
- `disp12MaxDiff`: sol-sağ denetiminin eşiği (tamsayı piksel); 0 ya da negatif denetimi kapatır.
- `preFilterCap`: x-türevinin [−*c*, *c*] aralığına kırpılması; sonra Birchfield-Tomasi maliyeti.
- `uniquenessRatio`: Bölüm 10; tipik 5-15.
- `speckleWindowSize` (tipik 50-200; 0 kapatır), `speckleRange` (tipik 1-2; içeride 16 ile çarpılır).
- `mode`: `MODE_SGBM` (0), `MODE_HH` (1), `MODE_SGBM_3WAY` (2), `MODE_HH4` (3) (kod 10. bölüm).
- **Çıktı:** `int16`, 16 ile çarpılmış (4 kesir biti); *Z* = *fB*/*d* için önce 16'ya bölünür (kaynak notu). Geçersiz değer (*d*ₘᵢₙ − 1)·16; *d*ₘᵢₙ = 0'da −16.

**`StereoBM`**: SAD blok eşlemedir. `preFilterType` (normalleştirilmiş yanıt ya da x-Sobel), `preFilterSize`, `preFilterCap` ön süzmeyi ayarlar. `textureThreshold` pencere dokusu düşük pikselleri baştan geçersiz yapar: kod 10. bölümde StereoBM dokusuz bölgenin hemen hepsini geçersiz bırakır, kalan geçerli piksellerde hata %0'dır. `blockSize` 5-255 arası tek sayıdır.

**FPS'e etki.** Karmaşıklık *O*(*WHD*) ve yön sayısıyla orantılıdır. Kod 12. bölüm (aloe, 555×641, tek iş parçacığı): *D* 64'ten 128'e çıkınca StereoBM 1,5 kat, SGBM 1,3 kat, HH 1,9 kat yavaşlar. *D*'den bağımsız işler (ön süzme, son işleme) oranı 2'nin altında tutar. Blok boyunun etkisi küçüktür: toplama kayan toplamla yapılır. Yön sayısı belirleyicidir: HH, SGBM'den yaklaşık 2 kat yavaştır. Çözünürlüğü yarıya indirmek *W*, *H* ve *D*'yi birlikte yarıya indirir: süre 8 kat düşer (SGM §II-A, (10)'un gerekçesi). Gerçek zamanlı işte en büyük kazanç budur.

#### 13. Öğrenilmiş stereo yöntemleri

Bu dersin hattı el yapımıdır: maliyet, ceza ve filtreler elle seçilir. Öğrenilmiş yöntemler maliyeti öğrenilen özniteliklerden kurar, düzgünleştirmeyi ağa bırakır. RAFT-Stereo (2021) ve FoundationStereo (2025), RAFT'ın korelasyon hacmi ve yinelemeli güncellemesini stereoya uyarlar. Bunlar [Ders 0029](0029-raft-optik-akis.html)'da anlatılır. Kavramlar aynıdır: maliyet hacmi, düzgünlük, sol-sağ tutarlılığı.

### Elle örnek

Tek satır, 1×3 pencere. Sol satır *L* = (10, 20, 60, 30, 20, 50, 40, 10, 30, 70). Sağ satır, sola 2 kaydırılmış: *R*(*x*) = *L*(*x* + 2), yani *R* = (60, 30, 20, 50, 40, 10, 30, 70, 20, 60) (son iki değer dolgu). Gerçek disparite 2. Piksel *x* = 4. Sol pencere *L*[3..5] = (30, 20, 50).

#### Adım 1: dört maliyet, aynı ışık

Aday *d* için sağ pencere *R*[3 − *d*..5 − *d*].

- ***d* = 0:** (50, 40, 10). SAD = 20 + 20 + 40 = 80. SSD = 400 + 400 + 1600 = 2400. NCC: *ā* = 33,33, ortalamadan farklar (−3,33; −13,33; 16,67); *b̄* = 33,33, ortalamadan farklar (16,67; 6,67; −23,33). Pay −55,56 − 88,89 − 388,89 = −533,33. Kareler toplamı 466,67 ve 866,67; payda √(466,67·866,67) = 635,96. NCC = −0,8386. Census: sol merkez 20; komşular 30 ve 50, ikisi de 20'den küçük değil: (0, 0). Sağ merkez 40; 50 küçük değil, 10 küçük: (0, 1). Hamming 1.
- ***d* = 1:** (20, 50, 40). SAD 50, SSD 1100, NCC −0,1429. Sağ census: merkez 50; 20 ve 40 küçük: (1, 1); Hamming 2.
- ***d* = 2:** (30, 20, 50). Pencere soldakinin aynısıdır: SAD 0, SSD 0, NCC +1, Hamming 0.
- ***d* = 3:** (60, 30, 20). SAD 30 + 10 + 30 = 70, SSD 1900, NCC −0,4193. Census (0, 1); Hamming 1.

Dört maliyet de *d* = 2'yi seçer.

#### Adım 2: sağ kamera yarım pozlama

*R*′ = 0,5 *R* = (30, 15, 10, 25, 20, 5, 15, 35, 10, 30).

- **SAD:** *d* = 0: (25, 20, 5), 5 + 0 + 45 = 50. *d* = 1: (10, 25, 20), 20 + 5 + 30 = 55. *d* = 2: (15, 10, 25), 15 + 10 + 25 = 50. *d* = 3: (30, 15, 10), 0 + 5 + 40 = 45. En küçük *d* = 3: **yanlış**.
- **SSD:** 2050, 1325, 950, 1625. En küçük *d* = 2: bu örnekte doğru kalır, ama sıfırdan 950'ye çıktı; güvence azaldı.
- **NCC:** −0,8386; −0,1429; +1; −0,4193: değişmedi (Bölüm 2, ispat 2).
- **Census:** 1, 2, 0, 1: değişmedi (ispat 3).

#### Adım 3: parabol

*C*₋ = 9, *C*₀ = 2, *C*₊ = 5. *A* = (9 + 5 − 4)/2 = 5. *B* = (5 − 9)/2 = −2. *δ*\* = −*B*/(2*A*) = 2/10 = 0,2. Formülle: (9 − 5)/(2·10) = 0,2. Disparite *d*\* + 0,2. Maliyet sağ komşuda daha küçük; tepe sağa kayar.

#### Adım 4: SGM yolu, 4 piksel

*D* = 3 (*d* = 0, 1, 2), *P*₁ = 2, *P*₂ = 5. Gerçek disparite her yerde 1; *p*₂ gürültülüdür.

![Formül: C = \begin{pmatrix} 2 & 5 & 6 \\ 5 & 2 & 6 \\ 6 & 4 & 3 \\ 4 & 2 & 7 \end{pmatrix} \quad (\text{satır } p_j, \text{ sütun } d).](gorsel/k6-form-08.png)

- ***p*₀:** yolun başı. *L*(*p*₀) = *C*(*p*₀) = (2, 5, 6). *m*₀ = 2.
- ***p*₁:** *m*₀ + *P*₂ = 7. *d* = 0: min(2, 5 + 2, 7) = 2 ⇒ 5 + 2 − 2 = 5. *d* = 1: min(5, 2 + 2, 6 + 2, 7) = 4 ⇒ 2 + 4 − 2 = 4. *d* = 2: min(6, 5 + 2, 7) = 6 ⇒ 6 + 6 − 2 = 10. *L*(*p*₁) = (5, 4, 10), *m*₁ = 4.
- ***p*₂:** *m*₁ + *P*₂ = 9. *d* = 0: min(5, 4 + 2, 9) = 5 ⇒ 6 + 5 − 4 = 7. *d* = 1: min(4, 5 + 2, 10 + 2, 9) = 4 ⇒ 4 + 4 − 4 = 4. *d* = 2: min(10, 4 + 2, 9) = 6 ⇒ 3 + 6 − 4 = 5. *L*(*p*₂) = (7, 4, 5), *m*₂ = 4.
- ***p*₃:** *m*₂ + *P*₂ = 9. *d* = 0: min(7, 4 + 2, 9) = 6 ⇒ 4 + 6 − 4 = 6. *d* = 1: min(4, 7 + 2, 5 + 2, 9) = 4 ⇒ 2 + 4 − 4 = 2. *d* = 2: min(5, 4 + 2, 9) = 5 ⇒ 7 + 5 − 4 = 8. *L*(*p*₃) = (6, 2, 8).

Ham WTA (0, 1, 2, 1): *p*₂'de gürültü 2'yi seçtirir. Yol WTA'sı (0, 1, 1, 1): *p*₂ düzelir. *p*₀ düzelmez: yolun başında öncül yoktur ve *p*₀'ın kendi maliyeti 0'ı güçlü seçer. Ters yön (*p*₃ → *p*₀) de onu düzeltmez: ters yolda *L*(*p*₀) = (4, 5, 8); iki yönün toplamı (6, 10, 14) yine 0'ı seçer. Kaba kuvvet de bütün zincirin en ucuz dizisini (0, 1, 1, 1) bulur (enerji 12). Burada veri terimi düzgünlük cezasından güçlüdür. Çok yön, yolun başındaki pikselin öncülsüzlüğünü başka piksellerde giderir: her piksel en az bir yönde yolun içindedir.

**Normalleştirmesiz (12).** *L*′(*p*₁) = (7, 6, 12), *L*′(*p*₂) = (13, 10, 11), *L*′(*p*₃) = (16, 12, 18). *L*′ − *L* satırları 0, 2, 6, 10: her satırda sabit. Sabitler, çıkarılan en küçüklerin birikimidir: 2, 2 + 4, 2 + 4 + 4.

**Kaba kuvvet denetimi.** 3⁴ = 81 dizinin hepsinin enerjisi hesaplanır. Son disparitesi 1 olan en ucuz dizi (0, 1, 1, 1): 2 + 2 + 4 + 2 = 10, artı bir *P*₁ geçişi = 12. *L*′(*p*₃, 1) = 12 ile aynı. Kod üç son disparite için de (16, 12, 18) eşitliğini doğrular.

#### Adım 5: sol-sağ denetimi

Şekil 3'teki satır: `D_L = (2, 2, 2, 3, 2, 5, 5, 5, 2, 2, 2, 2)`, `D_R = (5, 5, 5, 2, 2, 2, 2, 2, 2, 2, 2, 2)`. `q = x − D_L = (−2, −1, 0, 0, 2, 0, 1, 2, 6, 7, 8, 9)`.

- *x* = 0, 1: *q* < 0; görüş dışı, geçersiz.
- *x* = 2: *q* = 0, `D_R = 5`, |2 − 5| = 3 > 1: geçersiz. *x* = 3: *q* = 0, |3 − 5| = 2: geçersiz. *x* = 4: *q* = 2, |2 − 5| = 3: geçersiz. Üçü de örtülüdür.
- *x* = 5, 6, 7: *q* = 0, 1, 2, `D_R = 5`: geçerli. *x* = 8..11: *q* = 6..9, `D_R = 2`: geçerli.

Sonuç (0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1). *x* = 3'teki yanlış disparite (3) de, örtülme de aynı denetimle yakalanır.

#### Adım 6: benzersizlik oranı

*S* = (9; 7; 3; 3,2; 8; 3,3). En küçük *d*\* = 2, *S* = 3. *d* = 3 komşudur, sayılmaz. |*d* − 2| > 1 olanlar: 9, 8, 3,3; en küçüğü 3,3. *u* = 5: 3,3·95 = 313,5 ≥ 300: geçerli. *u* = 10: 3,3 · 90 = 297 < 300: geçersiz. *d* = 5'teki ikinci çukur neredeyse aynı derinliktedir; sıkı *u* bu belirsizliği reddeder.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-4/kod/0019_stereo_eslesme.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0019_stereo_eslesme.py`. Yalnız CPU, yaklaşık 15 saniye. Tohum sabit (`default_rng(0)`, dokular için 1 ve 2). Ortam: Python 3.12, NumPy 2.5.5, OpenCV contrib 5.1.0, Matplotlib 3.11.2. Girdi: `asama-4/veri/opencv/aloeL.jpg`, `aloeR.jpg`; dosya yoksa kod indirme adresini yazar. Bu derste kamera karesi yerine OpenCV örnek görüntüsü kullanılır.

**Sentetik çift.** 200×320, *D* = 48. Arka plan eğik bir düzlemdir: *d* = 12 + 8*x*/320 (12,00-19,98, kesirli). Ön plan dikdörtgeni satır 50-149, sütun 140-219, *d* = 36. Arka planda dört özel bölge vardır: dokusuz kare (sabit 128), 10 piksel periyotlu şerit, iki görüntüde aynı yerde parlak leke (yansıma), ön planın solunda örtülü şerit. Sağ görüntü geriye eşlemeyle üretilir: arka planda `x_R = x_L − d(x_L)` ⇒ `x_L = (x_R + 12)/(1 − 8/320)`; doku `np.interp` ile örneklenir. Gürültü *σ* = 2. Değerlendirme ölçütü kötü piksel oranıdır: |*d* − *d*gerçek| > 1 olan piksellerin yüzdesi; geçersiz piksel kötü sayılır. Bölgeler Şekil 4'tedir; "dokulu" bölge özel bölgelerin ve kenar bandının (ön plan sınırına en çok 6 piksel) dışında kalan her yerdir.

**Yardımcı işlevler.**

- `kutu_ort(a, r)`: (2*r* + 1)² kutu ortalaması; iki `cumsum` ve dört dilim (integral görüntü, Ders 0005). 3B diziyi (her *d* dilimi) tek seferde süzer.
- `hacim_fark`, `hacim_ncc`, `hacim_census`: Bölüm 1'in maliyet hacimleri. Her biri *d* üzerinde döner; sağ görüntüyü `kaydir(R, d)` ile *d* sağa kaydırır (sonuç[*x*] = *R*[*x* − *d*]). *x* < *d* sütunlarına `BUYUK` yazılır. NCC, *ā*, *b̄*, `mean(ab)` kutu ortalamalarından (`mean(ab)` − *ā* *b̄*)/(*s**a* *s**b*) olarak bulunur.
- `census(I, r)`: 24 bit, `uint32`'ye `|= bit << i` ile paketlenir.
- `wta`, `parabol`: Bölüm 3 ve 5. Parabol sınır adayında ve *A* ≤ 0'da ofseti 0 alır; ofset [−0,5; 0,5]'e kırpılır.
- `yol_adimi(Cp, Lprev, P1, P2)`: SGM (13)'ün bir adımı; *N* pikselin (*N*, *D*) dizileri için. `aday[:, 1:]` satırı *d* − 1 komşusunu, `aday[:, :-1]` satırı *d* + 1 komşusunu ekler.
- `yol_yatay`, `yol_kosegen`, `yon_L`, `sgm`: Bölüm 7-8. `YONLER` sözlüğü 1, 2, 4, 8 yönün listesidir.
- `sag_disparite`, `sol_sag`: Bölüm 9, SGM (15).
- `benzersiz`, `benek_filtresi`, `bosluk_doldur`: Bölüm 10. Benek filtresi kuyrukla (`deque`) genişlik öncelikli bölge büyütmedir; yalnız öğretim için Python döngüsüdür.

**Bölümler.** 1. elle örnek (1a-1e); 2. sentetik çift; 3. dört maliyet ve ışık değişimi (sağ görüntü 1,25 *I* − 15); 4. pencere boyu; 5. parabol; 6. hata kaynakları; 7. SGM; 8. sol-sağ; 9. son işleme; 10. OpenCV sentetik çiftte; 11. aloe; 12. süre.

```
"""Ders 0019 — Stereo eşleme: blok eşleme ve SGM.

Bölümler:
  1. Elle örnek: 1x3 pencerede SAD, SSD, NCC, census; ışık değişimi; parabol; 4 piksellik SGM yolu
  2. Sentetik stereo çift: bilinen disparite, örtülme, dokusuz bölge, tekrarlı desen, yansıma
  3. Maliyet hacmi ve WTA: SAD, SSD, NCC, census; ışık değişimine dayanım
  4. Pencere boyu ödünleşimi: dokulu iç bölge ve süreksizlik bandı
  5. Alt piksel disparite: parabol uydurma; tamsayı WTA ile karşılaştırma
  6. Hata kaynakları: bölge bölge kötü piksel oranı
  7. SGM: yol yinelemesi (13), kaba kuvvetle denetim, (12)-(13) eşdeğerliği; 1, 2, 4, 8 yön; P1, P2
  8. Sol-sağ tutarlılık denetimi
  9. Benzersizlik oranı, benek filtresi (kendi ve cv2.filterSpeckles), boşluk doldurma
 10. OpenCV StereoBM ve StereoSGBM (+ WLS) sentetik çiftte
 11. aloeL/R: NumPy SGM ile StereoSGBM; kayıp bölge oranı; WLS
 12. StereoBM ve StereoSGBM parametrelerinin süreye (FPS) etkisi
Kamera yok: OpenCV örnek görüntüleri kullanılır (asama-4/veri/opencv/). Yalnız CPU. Tohum sabit.
"""
import itertools
import time
from collections import deque
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

KOK = Path(__file__).resolve().parent
VERI = KOK.parent / "veri" / "opencv"
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(0)
cv2.setRNGSeed(0)
BUYUK = np.float32(1e4)                    # geçersiz (x - d < 0) maliyet


def oku(ad, bayrak=cv2.IMREAD_GRAYSCALE):
    """Örnek görüntüyü oku; yoksa indirme adresini yazdır."""
    yol = VERI / ad
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{ad}")
    return cv2.imread(str(yol), bayrak)


def baslik(s):
    print(f"\n=== {s} ===")


def denetim(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")


def sure(fn, tekrar=5, isinma=1):
    """Isınma + tekrar; medyan (ms)."""
    for _ in range(isinma):
        fn()
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t))


# ---------------------------------------------------------------- maliyetler
def kutu_ort(a, r):
    """(2r+1)x(2r+1) kutu ortalaması; integral görüntü (cumsum), kenar tekrarı. a: (H,W) ya da (H,W,D)."""
    pad = ((r, r), (r, r)) + ((0, 0),) * (a.ndim - 2)
    p = np.pad(a.astype(np.float64), pad, mode="edge")
    s = p.cumsum(0).cumsum(1)
    s = np.pad(s, ((1, 0), (1, 0)) + ((0, 0),) * (a.ndim - 2))
    k = 2 * r + 1
    H, W = a.shape[:2]
    t = s[k:k + H, k:k + W] - s[:H, k:k + W] - s[k:k + H, :W] + s[:H, :W]
    return (t / k ** 2).astype(np.float32)


def kaydir(R, d):
    """R'yi d piksel sağa kaydır: sonuç[x] = R[x - d]; x < d geçersiz (nan)."""
    out = np.full_like(R, np.nan, dtype=np.float32)
    out[:, d:] = R[:, :R.shape[1] - d]
    return out


def hacim_fark(L, R, D, r, kare=False):
    """SAD (kare=False) ya da SSD maliyet hacmi C[y,x,d]: pencere ortalaması."""
    H, W = L.shape
    C = np.empty((H, W, D), np.float32)
    for d in range(D):
        Rk = kaydir(R, d)
        e = np.abs(L - Rk) if not kare else (L - Rk) ** 2
        e = np.nan_to_num(e, nan=BUYUK)
        C[:, :, d] = kutu_ort(e, r)
        C[:, :d, d] = BUYUK
    return C


def hacim_ncc(L, R, D, r):
    """1 - NCC maliyet hacmi (SZ 8.11): pencere içinde ortalama çıkarılır, std'ye bölünür."""
    H, W = L.shape
    mL = kutu_ort(L, r)
    sL = np.sqrt(np.maximum(kutu_ort(L * L, r) - mL ** 2, 0)) + 1e-3
    mR = kutu_ort(R, r)
    sR = np.sqrt(np.maximum(kutu_ort(R * R, r) - mR ** 2, 0)) + 1e-3
    C = np.empty((H, W, D), np.float32)
    for d in range(D):
        Rk = np.nan_to_num(kaydir(R, d))
        mLR = kutu_ort(L * Rk, r)
        mRk = np.nan_to_num(kaydir(mR, d))
        sRk = np.nan_to_num(kaydir(sR, d), nan=1.0)
        C[:, :, d] = 1.0 - (mLR - mL * mRk) / (sL * sRk)
        C[:, :d, d] = BUYUK
    return C


def census(I, r=2):
    """(2r+1)^2 - 1 bitlik census: bit = 1 eğer komşu < merkez (Zabih-Woodfill). uint32 paket."""
    H, W = I.shape
    P = np.pad(I, r, mode="edge")
    kod = np.zeros((H, W), np.uint32)
    bit = 0
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            komsu = P[r + dy:r + dy + H, r + dx:r + dx + W]
            kod |= (komsu < I).astype(np.uint32) << np.uint32(bit)
            bit += 1
    return kod


def hacim_census(L, R, D, r_pencere, r_census=2):
    """Census Hamming uzaklığı; r_pencere > 0 ise kutu ortalamasıyla toplanır."""
    cL, cR = census(L, r_census), census(R, r_census)
    H, W = L.shape
    C = np.empty((H, W, D), np.float32)
    for d in range(D):
        h = np.full((H, W), 24, np.float32)
        h[:, d:] = np.bitwise_count(cL[:, d:] ^ cR[:, :W - d])
        C[:, :, d] = kutu_ort(h, r_pencere) if r_pencere > 0 else h
        C[:, :d, d] = BUYUK
    return C


def wta(C):
    return C.argmin(axis=2).astype(np.float32)


def parabol(C, dint):
    """Parabol uydurma: d* = d + (C- - C+) / (2 (C- + C+ - 2 C0))."""
    H, W, D = C.shape
    d = dint.astype(np.int64)
    ic = (d > 0) & (d < D - 1)
    dm = np.clip(d - 1, 0, D - 1)
    dp = np.clip(d + 1, 0, D - 1)
    yy, xx = np.mgrid[:H, :W]
    c0 = C[yy, xx, d]
    cm = C[yy, xx, dm]
    cp = C[yy, xx, dp]
    pay = cm - cp
    payda = 2 * (cm + cp - 2 * c0)
    ofs = np.where(ic & (payda > 1e-9) & (cm < BUYUK) & (cp < BUYUK), pay / np.maximum(payda, 1e-9), 0.0)
    return dint + np.clip(ofs, -0.5, 0.5).astype(np.float32)


# ---------------------------------------------------------------- SGM
def yol_adimi(Cp, Lprev, P1, P2):
    """Hirschmüller (13): L(p,d) = C(p,d) + min(L(p-r,d), L(p-r,d±1)+P1, min_i L(p-r,i)+P2) - min_k L(p-r,k).
    Cp, Lprev: (N, D)."""
    m = Lprev.min(axis=1, keepdims=True)
    aday = Lprev.copy()
    aday[:, 1:] = np.minimum(aday[:, 1:], Lprev[:, :-1] + P1)     # d-1 komşusu
    aday[:, :-1] = np.minimum(aday[:, :-1], Lprev[:, 1:] + P1)    # d+1 komşusu
    aday = np.minimum(aday, m + P2)
    return Cp + aday - m


def yol_yatay(C, P1, P2):
    """Soldan sağa yön r = (0, 1): her satır bağımsız bir yol."""
    L = np.empty_like(C)
    L[:, 0] = C[:, 0]
    for x in range(1, C.shape[1]):
        L[:, x] = yol_adimi(C[:, x], L[:, x - 1], P1, P2)
    return L


def yol_kosegen(C, P1, P2):
    """Sol üstten sağ alta yön r = (1, 1): L[y,x] öncülü L[y-1,x-1]."""
    L = np.empty_like(C)
    L[:, 0] = C[:, 0]
    for x in range(1, C.shape[1]):
        L[0, x] = C[0, x]                                           # üst kenar: yol yeni başlar
        L[1:, x] = yol_adimi(C[1:, x], L[:-1, x - 1], P1, P2)
    return L


def yon_L(C, yon, P1, P2):
    """8 yönün her biri: çevirme / devriğe alma ile iki temel yöne indirgenir. yon = (dy, dx)."""
    dy, dx = yon
    if dy == 0:                                    # yatay
        return yol_yatay(C, P1, P2) if dx == 1 else yol_yatay(C[:, ::-1], P1, P2)[:, ::-1]
    if dx == 0:                                    # dikey: devriğe al, yatay yap
        Ct = C.transpose(1, 0, 2)
        Lt = yol_yatay(Ct, P1, P2) if dy == 1 else yol_yatay(Ct[:, ::-1], P1, P2)[:, ::-1]
        return Lt.transpose(1, 0, 2)
    Cc = C[::dy, ::dx]                             # köşegen: (1,1)'e çevir
    return yol_kosegen(Cc, P1, P2)[::dy, ::dx]


YONLER = {1: [(0, 1)], 2: [(0, 1), (0, -1)], 4: [(0, 1), (0, -1), (1, 0), (-1, 0)],
          8: [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]}


def sgm(C, P1, P2, n_yon=8):
    """S(p,d) = sum_r L_r(p,d)   (Hirschmüller 14)."""
    C = np.ascontiguousarray(C, dtype=np.float32)
    S = np.zeros_like(C)
    for yon in YONLER[n_yon]:
        S += yon_L(C, yon, P1, P2)
    return S


def sag_disparite(fn, L, R):
    """Sağ görüntü taban: görüntüler yatay çevrilip yer değiştirince aynı eşleme işlevi kullanılır."""
    return fn(R[:, ::-1].copy(), L[:, ::-1].copy())[:, ::-1]


def sol_sag(DL, DR, esik=1.0):
    """Hirschmüller (15): |D_b(p) - D_m(q)| <= 1, q = p - D_b(p); değilse geçersiz."""
    H, W = DL.shape
    xx = np.arange(W)[None, :] - np.round(DL).astype(np.int64)
    gecerli = (xx >= 0) & np.isfinite(DL)
    xr = np.clip(xx, 0, W - 1)
    DRq = np.take_along_axis(DR, xr, axis=1)
    return gecerli & (np.abs(DL - DRq) <= esik)


def benzersiz(C, u):
    """OpenCV kuralı: en iyi d dışında (|d - d*| > 1) her d için S(d)(100-u) >= S(d*)·100 olmalı."""
    d0 = C.argmin(axis=2)
    smin = C.min(axis=2)
    D = C.shape[2]
    dd = np.arange(D)[None, None, :]
    uzak = np.abs(dd - d0[..., None]) > 1
    ikinci = np.where(uzak, C, np.inf).min(axis=2)
    return ikinci * (100 - u) >= smin * 100


def benek_filtresi(Dm, yeni, max_boy, max_fark):
    """4-komşulukta |fark| <= max_fark ile bağlı bölgeler; boyu <= max_boy olanlar 'yeni' olur."""
    H, W = Dm.shape
    out = Dm.copy()
    etiket = np.zeros((H, W), bool)
    for y0 in range(H):
        for x0 in range(W):
            if etiket[y0, x0] or Dm[y0, x0] == yeni:
                continue
            q = deque([(y0, x0)])
            etiket[y0, x0] = True
            bolge = []
            while q:
                y, x = q.popleft()
                bolge.append((y, x))
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < H and 0 <= nx < W and not etiket[ny, nx] and Dm[ny, nx] != yeni \
                            and abs(int(Dm[ny, nx]) - int(Dm[y, x])) <= max_fark:
                        etiket[ny, nx] = True
                        q.append((ny, nx))
            if len(bolge) <= max_boy:
                for y, x in bolge:
                    out[y, x] = yeni
    return out


def bosluk_doldur(Dm, gecerli):
    """Satır boyunca en yakın geçerli sol ve sağ değerden küçüğü (arka plan) yazılır."""
    H, W = Dm.shape
    out = Dm.copy()
    idx = np.where(gecerli, np.arange(W)[None, :], -1)
    sol = np.maximum.accumulate(idx, axis=1)
    idx2 = np.where(gecerli, np.arange(W)[None, :], W)
    sag = np.minimum.accumulate(idx2[:, ::-1], axis=1)[:, ::-1]
    yy = np.arange(H)[:, None].repeat(W, 1)
    vs = np.where(sol >= 0, Dm[yy, np.clip(sol, 0, W - 1)], np.inf)
    vg = np.where(sag < W, Dm[yy, np.clip(sag, 0, W - 1)], np.inf)
    dolgu = np.minimum(vs, vg)
    out[~gecerli] = dolgu[~gecerli]
    return out


# =========================================================== 1. Elle örnek
baslik("1. Elle örnek: tek satır, 1x3 pencere, x = 4")
Lr = np.array([10, 20, 60, 30, 20, 50, 40, 10, 30, 70], np.float64)
Rr = np.concatenate([Lr[2:], [20, 60]])            # R(x) = L(x + 2): gerçek disparite 2
print("L =", Lr.astype(int), "\nR =", Rr.astype(int))
x0 = 4
wL = Lr[x0 - 1:x0 + 2]


def elle_maliyet(Rrow, ad):
    print(f"  {ad}: d | R penceresi | SAD | SSD | NCC | census(L) census(R) Hamming")
    for d in range(4):
        wR = Rrow[x0 - d - 1:x0 - d + 2]
        sad = np.abs(wL - wR).sum()
        ssd = ((wL - wR) ** 2).sum()
        a, b = wL - wL.mean(), wR - wR.mean()
        ncc = (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
        cL = [int(wL[0] < wL[1]), int(wL[2] < wL[1])]
        cR = [int(wR[0] < wR[1]), int(wR[2] < wR[1])]
        ham = sum(i != j for i, j in zip(cL, cR))
        print(f"     {d} | {wR.astype(int)} | {sad:5.0f} | {ssd:6.0f} | {ncc:+.4f} | {cL} {cR} {ham}")


elle_maliyet(Rr, "aynı ışık")
Rr2 = 0.5 * Rr                                       # sağ kamera yarım pozlama: kazanç 0,5
print("R' = 0.5 R =", Rr2.astype(int))
elle_maliyet(Rr2, "ışık değişimi")

baslik("1b. Parabol ile alt piksel")
cm, c0, cp = 9.0, 2.0, 5.0
ofs = (cm - cp) / (2 * (cm + cp - 2 * c0))
print(f"C(d-1)={cm}, C(d)={c0}, C(d+1)={cp} -> ofset = {ofs:.4f}")
a = (cm + cp - 2 * c0) / 2
b = (cp - cm) / 2
print(f"parabol: a = {a}, b = {b}, c = {c0}; tepe -b/(2a) = {-b / (2 * a):.4f}")

baslik("1c. SGM yolu: 4 piksel, D = 3, P1 = 2, P2 = 5")
Ce = np.array([[2, 5, 6], [5, 2, 6], [6, 4, 3], [4, 2, 7]], np.float64)
P1e, P2e = 2.0, 5.0
Le = [Ce[0]]
for i in range(1, 4):
    Le.append(yol_adimi(Ce[i][None], Le[-1][None], P1e, P2e)[0])
Le = np.array(Le)
print("C =\n", Ce)
print("L (13) =\n", Le)
print("WTA(C) =", Ce.argmin(1), " WTA(L) =", Le.argmin(1))
# (12): normalleştirmesiz
Lu = [Ce[0]]
for i in range(1, 4):
    p = Lu[-1]
    m = p.min()
    v = []
    for d in range(3):
        aday = [p[d], m + P2e]
        if d > 0:
            aday.append(p[d - 1] + P1e)
        if d < 2:
            aday.append(p[d + 1] + P1e)
        v.append(Ce[i, d] + min(aday))
    Lu.append(np.array(v))
Lu = np.array(Lu)
print("L' (12) =\n", Lu)
print("L' - L (her satırda sabit olmalı) =\n", Lu - Le)
# kaba kuvvet: sona d ile biten bütün diziler
kk = np.full(3, np.inf)
for dizi in itertools.product(range(3), repeat=4):
    E = sum(Ce[i, dizi[i]] for i in range(4))
    for i in range(1, 4):
        fark = abs(dizi[i] - dizi[i - 1])
        E += P1e if fark == 1 else (P2e if fark > 1 else 0)
    kk[dizi[-1]] = min(kk[dizi[-1]], E)
print("kaba kuvvet min E (son d'ye göre) =", kk, " L'(p3) =", Lu[-1])
denetim("L'(p3, d) = kaba kuvvet en küçük enerji (81 dizi)", np.allclose(kk, Lu[-1]))

baslik("1d. Sol-sağ denetimi: 12 piksellik satır")
DLe = np.array([[2, 2, 2, 3, 2, 5, 5, 5, 2, 2, 2, 2]], np.float32)
DRe = np.array([[5, 5, 5, 2, 2, 2, 2, 2, 2, 2, 2, 2]], np.float32)
print("D_L =", DLe[0].astype(int))
print("D_R =", DRe[0].astype(int))
print("q = x - D_L =", (np.arange(12) - DLe[0]).astype(int))
print("geçerli    =", sol_sag(DLe, DRe, 1.0)[0].astype(int))

baslik("1e. Benzersizlik oranı: S = [9, 7, 3, 3.2, 8, 3.3]")
Se = np.array([[[9, 7, 3, 3.2, 8, 3.3]]], np.float32)
for u in (5, 10):
    print(f"  u = {u}: ikinci (|d - d*| > 1) = 3.3; 3.3*(100-{u}) = {3.3 * (100 - u):.1f} >= 3*100 = 300 ? "
          f"-> {'geçerli' if benzersiz(Se, u)[0, 0] else 'geçersiz'}")

# =========================================================== 2. Sentetik çift
baslik("2. Sentetik stereo çift (bilinen disparite)")
H, W, D = 200, 320, 48
aG, bG = 12.0, 8.0 / W                              # arka plan düzlemi: d = 12 + 8 x / W
dF, fy0, fy1, fx0, fx1 = 36, 50, 150, 140, 220      # ön plan dikdörtgeni (sol görüntüde)


def doku(h, w, s, tohum):
    g = np.random.default_rng(tohum).uniform(0, 1, (h, w)).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), s)
    g = (g - g.min()) / (g.max() - g.min())
    return 40 + 175 * g


B = doku(H, W + 80, 1.2, 1)                          # arka plan dokusu (sol x koordinatında)
Fd = doku(H, fx1 - fx0, 1.2, 2)                      # ön plan dokusu
bolge_dokusuz = (slice(110, 190), slice(20, 100))
bolge_tekrar = (slice(10, 45), slice(225, 315))
B[bolge_dokusuz] = 128.0
xs = np.arange(W + 80)[None, :]
serit = 128 + 70 * np.sign(np.sin(2 * np.pi * xs / 10.0))      # 10 piksel periyotlu şerit
B[bolge_tekrar[0], 225:315] = serit[:, 225:315]

Lg = np.empty((H, W), np.float32)
Rg = np.empty((H, W), np.float32)
x = np.arange(W, dtype=np.float32)
for yy in range(H):
    Lg[yy] = B[yy, :W]
    xl = (x + aG) / (1 - bG)                                     # xr = xl - d(xl)  ->  xl
    Rg[yy] = np.interp(xl, np.arange(W + 80), B[yy])
    if fy0 <= yy < fy1:
        Lg[yy, fx0:fx1] = Fd[yy]
        Rg[yy, fx0 - dF:fx1 - dF] = Fd[yy]
# yansıma: iki görüntüde aynı yerde parlak leke (sonsuzdaki ışık kaynağı, d = 0)
yy_, xx_ = np.mgrid[:H, :W]
leke = 120 * np.exp(-((yy_ - 70) ** 2 + (xx_ - 70) ** 2) / (2 * 7.0 ** 2))
Lg += leke
Rg += leke
gt = np.where((yy_ >= fy0) & (yy_ < fy1) & (xx_ >= fx0) & (xx_ < fx1), float(dF), aG + bG * xx_)
on = (yy_ >= fy0) & (yy_ < fy1) & (xx_ >= fx0) & (xx_ < fx1)
xr_gt = xx_ - gt
ortulu = (~on) & (yy_ >= fy0) & (yy_ < fy1) & (xr_gt >= fx0 - dF) & (xr_gt < fx1 - dF)
disarida = xr_gt < 0
Lg = np.clip(Lg + rng.normal(0, 2.0, Lg.shape), 0, 255).astype(np.float32)
Rg = np.clip(Rg + rng.normal(0, 2.0, Rg.shape), 0, 255).astype(np.float32)

# bölgeler (değerlendirme maskeleri)
dokusuz = np.zeros((H, W), bool); dokusuz[bolge_dokusuz] = True
tekrar = np.zeros((H, W), bool); tekrar[bolge_tekrar[0], 225:315] = True
yansima = leke > 20
kenar_mesafe = cv2.distanceTransform((~(cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_GRADIENT,
                                      np.ones((3, 3), np.uint8)) > 0)).astype(np.uint8), cv2.DIST_L2, 3)
kenar = (kenar_mesafe <= 6) & ~ortulu & ~disarida
gecerli_gt = ~ortulu & ~disarida & (xx_ >= 10) & (xx_ < W - 10) & (yy_ >= 10) & (yy_ < H - 10)
dokulu = gecerli_gt & ~dokusuz & ~tekrar & ~yansima & ~kenar
BOLGELER = {"dokulu": dokulu, "kenar": kenar & gecerli_gt, "dokusuz": dokusuz & gecerli_gt,
            "tekrarli": tekrar & gecerli_gt, "yansima": yansima & gecerli_gt}
for ad, m in BOLGELER.items():
    print(f"  {ad:9s}: {m.sum():6d} piksel")
print(f"  örtülü   : {ortulu.sum():6d} piksel;  görüş dışı (x - d < 0): {disarida.sum()} piksel")
print(f"  disparite: arka plan {gt[~on].min():.2f}-{gt[~on].max():.2f}, ön plan {dF}; arama aralığı D = {D}")


def kotu(Dm, m, esik=1.0):
    """Kötü piksel oranı (%): |d - gt| > esik; geçersiz (nan) piksel kötü sayılır."""
    e = np.abs(Dm[m] - gt[m])
    return 100.0 * np.mean(~(e <= esik))


def satir(ad, Dm):
    return f"  {ad:22s}" + "".join(f"{kotu(Dm, m):8.2f}" for m in BOLGELER.values())


BAS = "  " + " " * 22 + "".join(f"{k:>8s}" for k in BOLGELER)

# =========================================================== 3. Maliyetler
baslik("3. Maliyet hacmi + WTA: dört maliyet, 7x7 pencere (kötü piksel %, |d - gt| > 1)")
Rg_isik = np.clip(1.25 * Rg - 15, 0, 255).astype(np.float32)    # kazanç 1,25, kayma -15
t0 = time.perf_counter()
C_sad = hacim_fark(Lg, Rg, D, 3)
print(f"  SAD hacmi {C_sad.shape}, {C_sad.nbytes / 1e6:.1f} MB, {1e3 * (time.perf_counter() - t0):.0f} ms")
sonuc3 = {}
print(BAS)
for isik, Rk in (("aynı ışık", Rg), ("ışık değişti", Rg_isik)):
    for ad, fn in (("SAD", lambda R_: hacim_fark(Lg, R_, D, 3)),
                   ("SSD", lambda R_: hacim_fark(Lg, R_, D, 3, kare=True)),
                   ("NCC", lambda R_: hacim_ncc(Lg, R_, D, 3)),
                   ("census", lambda R_: hacim_census(Lg, R_, D, 3))):
        Dm = wta(fn(Rk))
        sonuc3[(isik, ad)] = Dm
        print(satir(f"{ad} ({isik})", Dm))
denetim("ışık değişince dokulu bölgede SAD kötü % > 30, NCC ve census < 5",
        kotu(sonuc3[("ışık değişti", "SAD")], dokulu) > 30
        and kotu(sonuc3[("ışık değişti", "NCC")], dokulu) < 5
        and kotu(sonuc3[("ışık değişti", "census")], dokulu) < 5)

# =========================================================== 4. Pencere boyu
baslik("4. Pencere boyu ödünleşimi (SAD, aynı ışık)")
print(BAS + "   şişme")
pencere = {}
yakin = cv2.dilate(on.astype(np.uint8), np.ones((51, 51), np.uint8)) > 0
sisme_m = yakin & ~on & ~ortulu & ~disarida        # ön planın 25 piksel çevresindeki görünür arka plan
for k in (1, 3, 5, 9, 15, 21):
    Dm = wta(hacim_fark(Lg, Rg, D, k // 2))
    pencere[k] = Dm
    sisme = int((sisme_m & (np.abs(Dm - dF) <= 1)).sum())
    print(satir(f"SAD {k}x{k}", Dm) + f"{sisme:8d}")
print("  şişme: ön plan çevresindeki görünür arka planda ön plan disparitesi (36 ± 1) alan piksel sayısı")

# =========================================================== 5. Alt piksel
baslik("5. Alt piksel: parabol uydurma (SSD 7x7, dokulu bölge)")
C_ssd = hacim_fark(Lg, Rg, D, 3, kare=True)
Di = wta(C_ssd)
Dp = parabol(C_ssd, Di)
Di_sad = wta(C_sad)
m5 = dokulu & (np.abs(Di - gt) <= 1) & (np.abs(Di_sad - gt) <= 1)     # iki maliyette de tamsayı doğru
rms_i = np.sqrt(np.mean((Di[m5] - gt[m5]) ** 2))
rms_p = np.sqrt(np.mean((Dp[m5] - gt[m5]) ** 2))
print(f"  tamsayı WTA RMS hata : {rms_i:.4f} piksel (kuram, düzgün nicemleme: 1/sqrt(12) = {1 / np.sqrt(12):.4f})")
print(f"  parabol RMS hata     : {rms_p:.4f} piksel")
kesir = Dp[m5] - np.floor(Dp[m5])
hist, _ = np.histogram(kesir, bins=10, range=(0, 1))
print("  parabol kesirli kısım histogramı (10 kutu):", hist)
Dp_sad = parabol(C_sad, Di_sad)
rms_sad_i = np.sqrt(np.mean((Di_sad[m5] - gt[m5]) ** 2))
rms_sad = np.sqrt(np.mean((Dp_sad[m5] - gt[m5]) ** 2))
print(f"  SAD 7x7: tamsayı RMS {rms_sad_i:.4f}, parabol RMS {rms_sad:.4f} piksel")
hist_s, _ = np.histogram(Dp_sad[m5] - np.floor(Dp_sad[m5]), bins=10, range=(0, 1))
print("  SAD + parabol kesirli kısım histogramı:", hist_s)
denetim("parabol RMS < 0.5 x tamsayı RMS", rms_p < 0.5 * rms_i)

# =========================================================== 6. Hata kaynakları
baslik("6. Hata kaynakları: census 7x7 WTA, bölge bölge")
Dc = sonuc3[("aynı ışık", "census")]
for ad, m in BOLGELER.items():
    e = Dc[m] - gt[m]
    print(f"  {ad:9s}: kötü {kotu(Dc, m):6.2f}%   ortanca |hata| {np.median(np.abs(e)):6.2f}")
mt = tekrar & gecerli_gt
fark_t = np.round(Dc[mt] - gt[mt])
deg, say = np.unique(fark_t, return_counts=True)
en = np.argsort(-say)[:4]
print("  tekrarlı bölgede (d - gt) en sık değerler:", {int(deg[i]): int(say[i]) for i in en})
my = yansima & gecerli_gt & (leke > 80)
print(f"  leke merkezinde (leke > 80) WTA ortanca d = {np.median(Dc[my]):.1f} (gerçek {np.median(gt[my]):.1f})")

# =========================================================== 7. SGM
baslik("7. SGM: census (5x5, piksel bazlı) maliyet, P1 = 2, P2 = 24")
C_cen = hacim_census(Lg, Rg, D, 0)
P1, P2 = 2.0, 24.0
print(BAS)
print(satir("census piksel WTA", wta(C_cen)))
sgm_D = {}
for n in (1, 2, 4, 8):
    t0 = time.perf_counter()
    S = sgm(C_cen, P1, P2, n)
    ms = 1e3 * (time.perf_counter() - t0)
    sgm_D[n] = wta(S)
    print(satir(f"SGM {n} yön ({ms:.0f} ms)", sgm_D[n]))
L1 = yon_L(C_cen, (0, 1), P1, P2)
print(f"  sınır (13): L <= Cmax + P2 = {24 + P2:.0f};  gözlenen max L (x >= D, tek yön) = {L1[:, D:].max():.0f}")
denetim("L <= Cmax + P2", L1[:, D:].max() <= 24 + P2)
denetim("SGM 8 yön: dokulu kötü % < piksel WTA; kenar kötü % < census 7x7 WTA",
        kotu(sgm_D[8], dokulu) < kotu(wta(C_cen), dokulu)
        and kotu(sgm_D[8], BOLGELER["kenar"]) < kotu(Dc, BOLGELER["kenar"]))
denetim("SGM 8 yön dokusuz kötü % < 1 yön dokusuz kötü %",
        kotu(sgm_D[8], dokusuz & gecerli_gt) < kotu(sgm_D[1], dokusuz & gecerli_gt))
print("  P1, P2 taraması (8 yön): dokulu / kenar / dokusuz kötü %")
for p1, p2 in ((0, 0), (2, 8), (2, 24), (2, 64), (8, 24), (24, 24)):
    Dm = wta(sgm(C_cen, p1, p2, 8)) if (p1, p2) != (2, 24) else sgm_D[8]
    print(f"    P1={p1:3d} P2={p2:3d}: {kotu(Dm, dokulu):6.2f} {kotu(Dm, BOLGELER['kenar']):6.2f} "
          f"{kotu(Dm, BOLGELER['dokusuz']):6.2f}")
# satır denetimi: yatay tek yön = (12) kaba DP ile aynı argmin
y_t = 100
Lrow = yol_yatay(C_cen[y_t:y_t + 1], P1, P2)[0]
Lp = C_cen[y_t, 0].astype(np.float64)
ayni = True
for xx in range(1, W):
    m = Lp.min()
    a1 = np.minimum.reduce([Lp, np.r_[np.inf, Lp[:-1]] + P1, np.r_[Lp[1:], np.inf] + P1, np.full(D, m + P2)])
    Lp = C_cen[y_t, xx] + a1
    ayni &= Lrow[xx].argmin() == Lp.argmin()
denetim(f"satır {y_t}: (12) ve (13) her pikselde aynı argmin", bool(ayni))

# =========================================================== 8. Sol-sağ
baslik("8. Sol-sağ tutarlılık denetimi (SGM 8 yön)")
fn_sgm = lambda A, Bm: wta(sgm(hacim_census(A, Bm, D, 0), P1, P2, 8))
DL = sgm_D[8]
DR = sag_disparite(fn_sgm, Lg, Rg)
lr = sol_sag(DL, DR, 1.0)
ic = (xx_ >= 10) & (xx_ < W - 10) & (yy_ >= 10) & (yy_ < H - 10)
print(f"  geçersiz oranı: örtülü bölgede {100 * np.mean(~lr[ortulu & ic]):.1f}%, "
      f"görüş dışında {100 * np.mean(~lr[disarida & ic]):.1f}%, geçerli-gt bölgede {100 * np.mean(~lr[gecerli_gt]):.1f}%")
yanlis = gecerli_gt & (np.abs(DL - gt) > 1)
print(f"  geçerli-gt bölgede yanlış piksellerin {100 * np.mean(~lr[yanlis]):.1f}%'i, "
      f"doğru piksellerin {100 * np.mean(~lr[gecerli_gt & ~yanlis]):.2f}%'i elendi")
DLlr = np.where(lr, DL, np.nan)
print(f"  denetimden sonra kalan piksellerde kötü oranı (dokulu/kenar/dokusuz/tekrarli/yansima):")
print("   ", " ".join(f"{100 * np.mean(np.abs(DLlr[m & lr] - gt[m & lr]) > 1):.2f}" for m in BOLGELER.values()))
denetim("örtülü piksellerin > %80'i geçersiz", np.mean(~lr[ortulu & ic]) > 0.8)

# =========================================================== 9. Sonradan işleme
baslik("9. Benzersizlik oranı, benek filtresi, boşluk doldurma")
print("  SAD 7x7 WTA, benzersizlik oranı u: kalan oranı / kalanlarda kötü %")
for u in (0, 5, 10, 15, 25):
    ok = benzersiz(C_sad, u) & gecerli_gt
    Dm = wta(C_sad)
    print(f"    u={u:2d}: kalan {100 * ok.sum() / gecerli_gt.sum():6.2f}%   kötü {100 * np.mean(np.abs(Dm[ok] - gt[ok]) > 1):6.2f}%")
D16 = np.where(lr, DL * 16, -16).astype(np.int16)
t0 = time.perf_counter()
kendi = benek_filtresi(D16, -16, 50, 16)
t_kendi = 1e3 * (time.perf_counter() - t0)
ocv = D16.copy()
cv2.filterSpeckles(ocv, -16, 50, 16)
print(f"  benek filtresi (en çok 50 piksel, fark <= 1 disparite): kendi {t_kendi:.0f} ms; "
      f"silinen kendi {(kendi != D16).sum()}, OpenCV {(ocv != D16).sum()}; farklı piksel {(kendi != ocv).sum()}")
denetim("kendi benek filtresi = cv2.filterSpeckles", (kendi != ocv).sum() == 0)
gec = kendi != -16
dol = bosluk_doldur(kendi.astype(np.float32) / 16, gec)
print(f"  boşluk doldurma: geçersiz {100 * np.mean(~gec):.1f}%  ->  {100 * np.mean(np.isnan(dol)):.1f}%")
dol_max = -bosluk_doldur(-kendi.astype(np.float32) / 16, gec)      # karşılaştırma: büyüğü (ön plan) seçmek
print(f"  örtülü bölgede: min (arka plan) ile kötü {kotu(dol, ortulu & ic):.2f}%, max (ön plan) ile kötü {kotu(dol_max, ortulu & ic):.2f}%")
print(satir("SGM8 + LR + benek + dolgu", dol))

# =========================================================== 10. OpenCV
baslik("10. OpenCV StereoBM ve StereoSGBM (sentetik çift)")
L8, R8 = Lg.round().astype(np.uint8), Rg.round().astype(np.uint8)
for m in ("MODE_SGBM", "MODE_HH", "MODE_SGBM_3WAY", "MODE_HH4"):
    print(f"  cv2.STEREO_SGBM_{m} = {getattr(cv2, 'STEREO_SGBM_' + m)}")
bm = cv2.StereoBM_create(numDisparities=D, blockSize=9)
bm.setUniquenessRatio(10)
bm.setSpeckleWindowSize(50)
bm.setSpeckleRange(2)
d_bm = bm.compute(L8, R8)
print(f"  StereoBM çıktı türü {d_bm.dtype}, en küçük {d_bm.min()} (geçersiz = (minDisparity-1)*16)")
blok = 5
sg = cv2.StereoSGBM_create(minDisparity=0, numDisparities=D, blockSize=blok, P1=8 * blok ** 2, P2=32 * blok ** 2,
                           disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=50, speckleRange=2,
                           mode=cv2.STEREO_SGBM_MODE_HH)
d_sg = sg.compute(L8, R8)
sag_es = cv2.ximgproc.createRightMatcher(sg)
d_sg_R = sag_es.compute(R8, L8)
wls = cv2.ximgproc.createDisparityWLSFilter(sg)
wls.setLambda(8000.0)
wls.setSigmaColor(1.5)
d_wls = wls.filter(d_sg, L8, disparity_map_right=d_sg_R)


def cvd(d16):
    return np.where(d16 >= 0, d16.astype(np.float32) / 16.0, np.nan)


sagD = xx_ >= D                                     # OpenCV x < numDisparities sütunlarını hep geçersiz verir
print("  değerlendirme yalnız x >= D sütunlarında (adil karşılaştırma); geçersiz piksel kötü sayılır")
print(BAS)
for ad, Dm in (("StereoBM 9x9", cvd(d_bm)), ("StereoSGBM HH 5x5", cvd(d_sg)), ("SGBM + WLS", cvd(d_wls)),
               ("NumPy SGM8 + LR + dolgu", dol)):
    print(f"  {ad:22s}" + "".join(f"{kotu(Dm, m & sagD):8.2f}" for m in BOLGELER.values()))
print("  yalnız geçerli piksellerde kötü %:")
for ad, Dm in (("StereoBM 9x9", cvd(d_bm)), ("StereoSGBM HH 5x5", cvd(d_sg))):
    print(f"  {ad:22s}" + "".join(f"{100 * np.mean(np.abs(Dm[m & sagD & np.isfinite(Dm)] - gt[m & sagD & np.isfinite(Dm)]) > 1):8.2f}"
                                for m in BOLGELER.values()))
icD = ic & sagD
print(f"  geçersiz oranı (x >= D): BM {100 * np.mean(d_bm[icD] < 0):.1f}%, SGBM {100 * np.mean(d_sg[icD] < 0):.1f}%, "
      f"WLS {100 * np.mean(d_wls[icD] < 0):.1f}%")
ok = (d_sg >= 0) & gecerli_gt & dokulu
rms_sg = np.sqrt(np.mean((d_sg[ok] / 16 - gt[ok]) ** 2))
print(f"  SGBM dokulu bölgede RMS (geçerli piksel, 1/16 adım) = {rms_sg:.4f}")

# =========================================================== 11. aloe
baslik("11. aloeL/R (yarı çözünürlük): NumPy SGM ile StereoSGBM")
aL = oku("aloeL.jpg")
aR = oku("aloeR.jpg")
aL = cv2.resize(aL, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
aR = cv2.resize(aR, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
Da = 80
print(f"  boyut {aL.shape}, D = {Da}")
t0 = time.perf_counter()
Ca = hacim_census(aL.astype(np.float32), aR.astype(np.float32), Da, 1)
Sa = sgm(Ca, 2.0, 24.0, 8)
DaL = parabol(Sa, wta(Sa))
t_np = time.perf_counter() - t0
del Sa
fn_a = lambda A, Bm: wta(sgm(hacim_census(A, Bm, Da, 1), 2.0, 24.0, 8))
DaR = sag_disparite(fn_a, aL.astype(np.float32), aR.astype(np.float32))
lr_a = sol_sag(DaL, DaR, 1.0)
del Ca
sga = cv2.StereoSGBM_create(minDisparity=0, numDisparities=Da, blockSize=5, P1=8 * 25, P2=32 * 25,
                            disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                            mode=cv2.STEREO_SGBM_MODE_HH)
da_sg = sga.compute(aL, aR)
da_sgR = cv2.ximgproc.createRightMatcher(sga).compute(aR, aL)
wa = cv2.ximgproc.createDisparityWLSFilter(sga)
wa.setLambda(8000.0)
wa.setSigmaColor(1.5)
da_wls = wa.filter(da_sg, aL, disparity_map_right=da_sgR)
ica = np.zeros(aL.shape, bool)
ica[:, Da:] = True                                   # sol şerit (x < D) iki yöntemde de eşleşemez
k_np = 100 * np.mean(~lr_a[ica])
k_sg = 100 * np.mean(da_sg[ica] < 0)
k_wl = 100 * np.mean(da_wls[ica] < 0)
print(f"  NumPy SGM (census 5x5 + 3x3, 8 yön, parabol, LR): {t_np:.1f} s (sol görüntü), kayıp bölge {k_np:.1f}%")
print(f"  StereoSGBM HH 5x5 (uniq 10, speckle 100/2, disp12 1): kayıp bölge {k_sg:.1f}%")
print(f"  SGBM + WLS: kayıp bölge {k_wl:.1f}%")
ikisi = ica & lr_a & (da_sg >= 0)
fark = np.abs(DaL[ikisi] - da_sg[ikisi] / 16.0)
print(f"  ikisinin de geçerli olduğu {100 * ikisi.sum() / ica.sum():.1f}% pikselde |fark| <= 1: "
      f"{100 * np.mean(fark <= 1):.1f}%, ortanca |fark| {np.median(fark):.3f}")
print(f"  SGBM disparite aralığı (geçerli): {da_sg[da_sg >= 0].min() / 16:.2f}-{da_sg.max() / 16:.2f}")
denetim("ortak geçerli piksellerin > %90'ında |NumPy SGM - SGBM| <= 1", np.mean(fark <= 1) > 0.9)

# =========================================================== 12. FPS
baslik("12. Parametrelerin süreye etkisi (aloe yarı çözünürlük 555x641, medyan)")
cv2.setNumThreads(1)
print(f"  tek iş parçacığı (cv2.setNumThreads(1)); BM 20 tekrar, SGBM 5 tekrar")
print(f"  {'yöntem':34s} {'ms':>8s} {'FPS':>7s}")
satirlar = []
for nd in (64, 128):
    for bs in (9, 21):
        e = cv2.StereoBM_create(numDisparities=nd, blockSize=bs)
        satirlar.append((f"StereoBM D={nd} blok={bs}", sure(lambda: e.compute(aL, aR), tekrar=20)))
for nd in (64, 128):
    for mod in ("SGBM_3WAY", "SGBM", "HH4", "HH"):
        e = cv2.StereoSGBM_create(0, nd, 5, P1=200, P2=800, mode=getattr(cv2, "STEREO_SGBM_MODE_" + mod))
        satirlar.append((f"StereoSGBM D={nd} {mod}", sure(lambda: e.compute(aL, aR))))
e = cv2.StereoSGBM_create(0, 64, 11, P1=8 * 121, P2=32 * 121, mode=cv2.STEREO_SGBM_MODE_SGBM)
satirlar.append(("StereoSGBM D=64 SGBM blok=11", sure(lambda: e.compute(aL, aR))))
satirlar.append(("WLS filtresi (yalnız süzme)", sure(lambda: wa.filter(da_sg, aL, disparity_map_right=da_sgR))))
for ad, ms in satirlar:
    print(f"  {ad:34s} {ms:8.1f} {1000 / ms:7.1f}")
cv2.setNumThreads(-1)
print(f"  çok iş parçacığı ({cv2.getNumThreads()}):")
for ad, e, t in (("StereoBM D=64 blok=9", cv2.StereoBM_create(numDisparities=64, blockSize=9), 20),
                 ("StereoSGBM D=64 SGBM", cv2.StereoSGBM_create(0, 64, 5, P1=200, P2=800), 5),
                 ("StereoSGBM D=64 HH", cv2.StereoSGBM_create(0, 64, 5, P1=200, P2=800, mode=cv2.STEREO_SGBM_MODE_HH), 5)):
    ms = sure(lambda: e.compute(aL, aR), tekrar=t)
    print(f"  {ad:34s} {ms:8.1f} {1000 / ms:7.1f}")

# =========================================================== şekiller
v = dict(cmap="viridis", vmin=0, vmax=D)
fig, ax = plt.subplots(2, 3, figsize=(13, 6))
ax[0, 0].imshow(Lg, cmap="gray"); ax[0, 0].set_title("sol (sentetik)")
ax[0, 1].imshow(Rg, cmap="gray"); ax[0, 1].set_title("sağ")
ax[0, 2].imshow(gt, **v); ax[0, 2].set_title("gerçek disparite")
etk = np.full((H, W, 3), 0.35)    # koyu gri: değerlendirme dışı 10 piksellik kenar payı
etk[dokulu] = (0.85, 0.85, 0.85)
etk[BOLGELER["kenar"]] = (1, 0.6, 0)
etk[BOLGELER["dokusuz"]] = (0.3, 0.5, 1)
etk[BOLGELER["tekrarli"]] = (0.6, 0.2, 0.8)
etk[BOLGELER["yansima"]] = (1, 1, 0.2)
etk[ortulu] = (1, 0, 0)
etk[disarida] = (0, 0, 0)
ax[1, 0].imshow(etk); ax[1, 0].set_title("bölgeler: gri dokulu, turuncu kenar, mavi dokusuz,\nmor tekrarlı, sarı yansıma, kırmızı örtülü, siyah görüş dışı, koyu gri kenar payı", fontsize=8)
ax[1, 1].imshow(Dc, **v); ax[1, 1].set_title("census 7x7 WTA")
ax[1, 2].imshow(np.where(lr, DL, np.nan), **v); ax[1, 2].set_title("SGM 8 yön + sol-sağ (beyaz: geçersiz)")
for a_ in ax.ravel():
    a_.axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0019_sentetik.png", dpi=90); plt.close(fig)

fig, ax = plt.subplots(2, 4, figsize=(15, 5.6))
for j, ad in enumerate(("SAD", "SSD", "NCC", "census")):
    for i, isik in enumerate(("aynı ışık", "ışık değişti")):
        ax[i, j].imshow(sonuc3[(isik, ad)], **v)
        ax[i, j].set_title(f"{ad}, {isik}: dokulu kötü {kotu(sonuc3[(isik, ad)], dokulu):.1f}%", fontsize=9)
        ax[i, j].axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0019_maliyetler.png", dpi=90); plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(15, 3.2))
for j, k in enumerate((3, 9, 21)):
    ax[j].imshow(pencere[k], **v); ax[j].set_title(f"SAD {k}x{k}"); ax[j].axis("off")
ks = sorted(pencere)
ax[3].plot(ks, [kotu(pencere[k], dokulu) for k in ks], "o-", label="dokulu")
ax[3].plot(ks, [kotu(pencere[k], BOLGELER["kenar"]) for k in ks], "s-", label="kenar bandı")
ax[3].plot(ks, [kotu(pencere[k], BOLGELER["dokusuz"]) for k in ks], "^-", label="dokusuz")
ax[3].set_xlabel("pencere kenarı (piksel)"); ax[3].set_ylabel("kötü piksel %"); ax[3].legend(fontsize=8)
ax[3].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(CIKTI / "0019_pencere.png", dpi=90); plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(15, 3.2))
for j, n in enumerate((1, 2, 4, 8)):
    ax[j].imshow(sgm_D[n], **v)
    ax[j].set_title(f"SGM {n} yön: dokusuz kötü {kotu(sgm_D[n], BOLGELER['dokusuz']):.1f}%", fontsize=9)
    ax[j].axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0019_sgm_yonler.png", dpi=90); plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
ax[0].imshow(aL, cmap="gray"); ax[0].set_title("aloeL (yarı çözünürlük)")
va = dict(cmap="viridis", vmin=0, vmax=Da)
ax[1].imshow(np.where(lr_a, DaL, np.nan), **va); ax[1].set_title(f"NumPy SGM + LR: kayıp {k_np:.1f}%")
ax[2].imshow(cvd(da_sg), **va); ax[2].set_title(f"StereoSGBM: kayıp {k_sg:.1f}%")
ax[3].imshow(cvd(da_wls), **va); ax[3].set_title(f"SGBM + WLS: kayıp {k_wl:.1f}%")
for a_ in ax:
    a_.axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0019_aloe.png", dpi=90); plt.close(fig)

print("\nPNG:", ", ".join(p.name for p in sorted(CIKTI.glob("0019_*.png"))))
```

Gerçek çıktı (bu makinede çalıştırıldı):

```
=== 1. Elle örnek: tek satır, 1x3 pencere, x = 4 ===
L = [10 20 60 30 20 50 40 10 30 70] 
R = [60 30 20 50 40 10 30 70 20 60]
  aynı ışık: d | R penceresi | SAD | SSD | NCC | census(L) census(R) Hamming
     0 | [50 40 10] |    80 |   2400 | -0.8386 | [0, 0] [0, 1] 1
     1 | [20 50 40] |    50 |   1100 | -0.1429 | [0, 0] [1, 1] 2
     2 | [30 20 50] |     0 |      0 | +1.0000 | [0, 0] [0, 0] 0
     3 | [60 30 20] |    70 |   1900 | -0.4193 | [0, 0] [0, 1] 1
R' = 0.5 R = [30 15 10 25 20  5 15 35 10 30]
  ışık değişimi: d | R penceresi | SAD | SSD | NCC | census(L) census(R) Hamming
     0 | [25 20  5] |    50 |   2050 | -0.8386 | [0, 0] [0, 1] 1
     1 | [10 25 20] |    55 |   1325 | -0.1429 | [0, 0] [1, 1] 2
     2 | [15 10 25] |    50 |    950 | +1.0000 | [0, 0] [0, 0] 0
     3 | [30 15 10] |    45 |   1625 | -0.4193 | [0, 0] [0, 1] 1

=== 1b. Parabol ile alt piksel ===
C(d-1)=9.0, C(d)=2.0, C(d+1)=5.0 -> ofset = 0.2000
parabol: a = 5.0, b = -2.0, c = 2.0; tepe -b/(2a) = 0.2000

=== 1c. SGM yolu: 4 piksel, D = 3, P1 = 2, P2 = 5 ===
C =
 [[2. 5. 6.]
 [5. 2. 6.]
 [6. 4. 3.]
 [4. 2. 7.]]
L (13) =
 [[ 2.  5.  6.]
 [ 5.  4. 10.]
 [ 7.  4.  5.]
 [ 6.  2.  8.]]
WTA(C) = [0 1 2 1]  WTA(L) = [0 1 1 1]
L' (12) =
 [[ 2.  5.  6.]
 [ 7.  6. 12.]
 [13. 10. 11.]
 [16. 12. 18.]]
L' - L (her satırda sabit olmalı) =
 [[ 0.  0.  0.]
 [ 2.  2.  2.]
 [ 6.  6.  6.]
 [10. 10. 10.]]
kaba kuvvet min E (son d'ye göre) = [16. 12. 18.]  L'(p3) = [16. 12. 18.]
  [GEÇTİ] L'(p3, d) = kaba kuvvet en küçük enerji (81 dizi)

=== 1d. Sol-sağ denetimi: 12 piksellik satır ===
D_L = [2 2 2 3 2 5 5 5 2 2 2 2]
D_R = [5 5 5 2 2 2 2 2 2 2 2 2]
q = x - D_L = [-2 -1  0  0  2  0  1  2  6  7  8  9]
geçerli    = [0 0 0 0 0 1 1 1 1 1 1 1]

=== 1e. Benzersizlik oranı: S = [9, 7, 3, 3.2, 8, 3.3] ===
  u = 5: ikinci (|d - d*| > 1) = 3.3; 3.3*(100-5) = 313.5 >= 3*100 = 300 ? -> geçerli
  u = 10: ikinci (|d - d*| > 1) = 3.3; 3.3*(100-10) = 297.0 >= 3*100 = 300 ? -> geçersiz

=== 2. Sentetik stereo çift (bilinen disparite) ===
  dokulu   :  37156 piksel
  kenar    :   4276 piksel
  dokusuz  :   6400 piksel
  tekrarli :   2975 piksel
  yansima  :    553 piksel
  örtülü   :   2100 piksel;  görüş dışı (x - d < 0): 2600 piksel
  disparite: arka plan 12.00-19.98, ön plan 36; arama aralığı D = 48

=== 3. Maliyet hacmi + WTA: dört maliyet, 7x7 pencere (kötü piksel %, |d - gt| > 1) ===
  SAD hacmi (200, 320, 48), 12.3 MB, 87 ms
                          dokulu   kenar dokusuztekrarli yansima
  SAD (aynı ışık)           2.16    5.22   80.55   57.55   81.56
  SSD (aynı ışık)           2.42   10.17   80.22   58.69   79.93
  NCC (aynı ışık)           1.44   10.59   81.53   59.97   37.61
  census (aynı ışık)        0.31    3.62   82.64   55.56   13.38
  SAD (ışık değişti)       36.82   42.45   90.83   60.97   72.33
  SSD (ışık değişti)       19.58   30.12   88.53   59.97   70.16
  NCC (ışık değişti)        1.56   10.59   81.52   59.97   37.25
  census (ışık değişti)     0.48    3.62   82.64   55.56   17.00
  [GEÇTİ] ışık değişince dokulu bölgede SAD kötü % > 30, NCC ve census < 5

=== 4. Pencere boyu ödünleşimi (SAD, aynı ışık) ===
                          dokulu   kenar dokusuztekrarli yansima   şişme
  SAD 1x1                  73.05   73.08   94.41   89.82   94.39     425
  SAD 3x3                   3.67    9.26   90.62   76.10   88.79      88
  SAD 5x5                   1.84    5.92   85.81   66.42   85.17      77
  SAD 9x9                   2.55    4.89   75.73   47.36   82.10     102
  SAD 15x15                 3.82    5.89   63.95   20.20   82.46     119
  SAD 21x21                 4.76    6.76   56.78   14.59   82.64     108
  şişme: ön plan çevresindeki görünür arka planda ön plan disparitesi (36 ± 1) alan piksel sayısı

=== 5. Alt piksel: parabol uydurma (SSD 7x7, dokulu bölge) ===
  tamsayı WTA RMS hata : 0.2792 piksel (kuram, düzgün nicemleme: 1/sqrt(12) = 0.2887)
  parabol RMS hata     : 0.0993 piksel
  parabol kesirli kısım histogramı (10 kutu): [6209 3463 2655 2577 2662 2449 3385 3597 3220 6019]
  SAD 7x7: tamsayı RMS 0.2793, parabol RMS 0.1188 piksel
  SAD + parabol kesirli kısım histogramı: [8027 3458 2307 2098 1522 1629 2125 3318 4037 7715]
  [GEÇTİ] parabol RMS < 0.5 x tamsayı RMS

=== 6. Hata kaynakları: census 7x7 WTA, bölge bölge ===
  dokulu   : kötü   0.31%   ortanca |hata|   0.22
  kenar    : kötü   3.62%   ortanca |hata|   0.00
  dokusuz  : kötü  82.64%   ortanca |hata|   7.71
  tekrarli : kötü  55.56%   ortanca |hata|   8.95
  yansima  : kötü  13.38%   ortanca |hata|   0.32
  tekrarlı bölgede (d - gt) en sık değerler: {0: 926, -1: 289, 19: 279, 10: 262}
  leke merkezinde (leke > 80) WTA ortanca d = 14.0 (gerçek 13.8)

=== 7. SGM: census (5x5, piksel bazlı) maliyet, P1 = 2, P2 = 24 ===
                          dokulu   kenar dokusuztekrarli yansima
  census piksel WTA        19.10   27.34   91.58   85.45   55.70
  SGM 1 yön (29 ms)         2.59   18.31   82.77   54.89   20.25
  SGM 2 yön (57 ms)         0.63    2.17   79.73   42.82   20.07
  SGM 4 yön (85 ms)         0.41    1.08   75.66   28.87   19.53
  SGM 8 yön (203 ms)        0.39    1.40   70.19   20.84   17.18
  sınır (13): L <= Cmax + P2 = 48;  gözlenen max L (x >= D, tek yön) = 48
  [GEÇTİ] L <= Cmax + P2
  [GEÇTİ] SGM 8 yön: dokulu kötü % < piksel WTA; kenar kötü % < census 7x7 WTA
  [GEÇTİ] SGM 8 yön dokusuz kötü % < 1 yön dokusuz kötü %
  P1, P2 taraması (8 yön): dokulu / kenar / dokusuz kötü %
    P1=  0 P2=  0:  19.10  27.34  91.58
    P1=  2 P2=  8:   0.51   3.04  86.31
    P1=  2 P2= 24:   0.39   1.40  70.19
    P1=  2 P2= 64:   0.45   3.23  68.00
    P1=  8 P2= 24:   0.03   0.68  70.78
    P1= 24 P2= 24:   0.02   0.70  76.22
  [GEÇTİ] satır 100: (12) ve (13) her pikselde aynı argmin

=== 8. Sol-sağ tutarlılık denetimi (SGM 8 yön) ===
  geçersiz oranı: örtülü bölgede 96.6%, görüş dışında 55.4%, geçerli-gt bölgede 7.0%
  geçerli-gt bölgede yanlış piksellerin 52.2%'i, doğru piksellerin 1.68%'i elendi
  denetimden sonra kalan piksellerde kötü oranı (dokulu/kenar/dokusuz/tekrarli/yansima):
    0.34 0.83 60.98 12.25 13.23
  [GEÇTİ] örtülü piksellerin > %80'i geçersiz

=== 9. Benzersizlik oranı, benek filtresi, boşluk doldurma ===
  SAD 7x7 WTA, benzersizlik oranı u: kalan oranı / kalanlarda kötü %
    u= 0: kalan 100.00%   kötü  16.24%
    u= 5: kalan  91.78%   kötü   9.46%
    u=10: kalan  87.92%   kötü   6.05%
    u=15: kalan  86.09%   kötü   4.57%
    u=25: kalan  84.18%   kötü   3.55%
  benek filtresi (en çok 50 piksel, fark <= 1 disparite): kendi 91 ms; silinen kendi 2096, OpenCV 2096; farklı piksel 0
  [GEÇTİ] kendi benek filtresi = cv2.filterSpeckles
  boşluk doldurma: geçersiz 15.8%  ->  0.0%
  örtülü bölgede: min (arka plan) ile kötü 4.90%, max (ön plan) ile kötü 98.90%
  SGM8 + LR + benek + dolgu    0.35    1.43   66.94   11.80   13.02

=== 10. OpenCV StereoBM ve StereoSGBM (sentetik çift) ===
  cv2.STEREO_SGBM_MODE_SGBM = 0
  cv2.STEREO_SGBM_MODE_HH = 1
  cv2.STEREO_SGBM_MODE_SGBM_3WAY = 2
  cv2.STEREO_SGBM_MODE_HH4 = 3
  StereoBM çıktı türü int16, en küçük -16 (geçersiz = (minDisparity-1)*16)
  değerlendirme yalnız x >= D sütunlarında (adil karşılaştırma); geçersiz piksel kötü sayılır
                          dokulu   kenar dokusuztekrarli yansima
  StereoBM 9x9              1.39   11.62   84.88   53.65   40.51
  StereoSGBM HH 5x5         0.63    3.55   40.94    0.00   53.71
  SGBM + WLS                0.19   17.98   22.14    0.00   52.80
  NumPy SGM8 + LR + dolgu    0.34    1.43   74.21   11.80   13.02
  yalnız geçerli piksellerde kötü %:
  StereoBM 9x9              0.00    2.63    0.00   20.75    0.00
  StereoSGBM HH 5x5         0.00    3.06   33.05    0.00   45.65
  geçersiz oranı (x >= D): BM 16.4%, SGBM 5.8%, WLS 0.0%
  SGBM dokulu bölgede RMS (geçerli piksel, 1/16 adım) = 0.1521

=== 11. aloeL/R (yarı çözünürlük): NumPy SGM ile StereoSGBM ===
  boyut (555, 641), D = 80
  NumPy SGM (census 5x5 + 3x3, 8 yön, parabol, LR): 2.7 s (sol görüntü), kayıp bölge 12.2%
  StereoSGBM HH 5x5 (uniq 10, speckle 100/2, disp12 1): kayıp bölge 10.5%
  SGBM + WLS: kayıp bölge 0.3%
  ikisinin de geçerli olduğu 85.8% pikselde |fark| <= 1: 97.5%, ortanca |fark| 0.096
  SGBM disparite aralığı (geçerli): 0.00-79.00
  [GEÇTİ] ortak geçerli piksellerin > %90'ında |NumPy SGM - SGBM| <= 1

=== 12. Parametrelerin süreye etkisi (aloe yarı çözünürlük 555x641, medyan) ===
  tek iş parçacığı (cv2.setNumThreads(1)); BM 20 tekrar, SGBM 5 tekrar
  yöntem                                   ms     FPS
  StereoBM D=64 blok=9                   13.1    76.2
  StereoBM D=64 blok=21                  13.5    73.9
  StereoBM D=128 blok=9                  20.0    50.0
  StereoBM D=128 blok=21                 19.7    50.6
  StereoSGBM D=64 SGBM_3WAY              33.4    30.0
  StereoSGBM D=64 SGBM                   48.4    20.6
  StereoSGBM D=64 HH4                    76.6    13.1
  StereoSGBM D=64 HH                     89.3    11.2
  StereoSGBM D=128 SGBM_3WAY             51.3    19.5
  StereoSGBM D=128 SGBM                  63.7    15.7
  StereoSGBM D=128 HH4                  136.2     7.3
  StereoSGBM D=128 HH                   169.3     5.9
  StereoSGBM D=64 SGBM blok=11           41.9    23.9
  WLS filtresi (yalnız süzme)            16.6    60.2
  çok iş parçacığı (16):
  StereoBM D=64 blok=9                    5.7   177.0
  StereoSGBM D=64 SGBM                   42.9    23.3
  StereoSGBM D=64 HH                     94.7    10.6

PNG: 0019_aloe.png, 0019_maliyetler.png, 0019_pencere.png, 0019_sentetik.png, 0019_sgm_yonler.png
```

**Çıktıyı okuma.**

- **1. bölüm:** elle örneğin bütün sayıları. Kaba kuvvet, *L*′(*p*₃, ·) = (16, 12, 18) eşitliğini doğrular.
- **3. bölüm (eşik: ışık değişince SAD dokulu bölgede > %30, NCC ve census < %5):** aynı ışıkta census en iyisidir (dokulu %0,31, kenar %3,62). Işık değişince SAD %2,16'dan %36,82'ye, SSD %2,42'den %19,58'e çıkar; NCC (%1,56) ve census (%0,48) neredeyse değişmez. NCC kenar bandında census'tan kötüdür (%10,59). Olası neden: sınırda iki yüzeyi karıştıran pencerede ortalama ve std iki yüzeyden gelir; normalleştirme ayırt ediciliği azaltır. Bu derste ayrıca ölçülmedi.
- **4. bölüm:** dokulu bölgede en iyi 5×5 (%1,84); kenar bandında en iyi 9×9 (%4,89); daha büyük pencerede ikisi de artar. Dokusuz ve tekrarlı bölge pencere büyüdükçe düzelir (%90,62 → %56,78; %76,10 → %14,59). Şişme sütunu: 1×1'de 425 (gürültü), 5×5'te 77, 15×15'te 119 piksel. Şekil 6'da 21×21'de ön plan dikdörtgeninin genişlediği görülür.
- **5. bölüm (eşik: parabol RMS < 0,5 × tamsayı RMS):** tamsayı 0,2792 (kuram 0,2887); SSD + parabol 0,0993; SAD + parabol 0,1188. SAD'ın kesirli kısım histogramı uçlarda daha yığılıdır: piksel kilitlenmesi.
- **6. bölüm:** dokusuz %82,64 ve tekrarlı %55,56 kötü. Tekrarlı bölgede hatalar periyodun katlarında (10, 19). Leke merkezinde census ortanca 14,0 (gerçek 13,8): düzgün leke census'u yanıltmaz.
- **7. bölüm (eşikler: *L* ≤ *C*ₘₐₓ + *P*₂; SGM 8 yönün dokulu hatası piksel WTA'dan, kenar hatası census 7×7'den küçük; 8 yön dokusuzda 1 yönden iyi):** piksel bazlı census WTA %19,10 kötüdür; SGM 8 yön %0,39'a indirir. Kenar bandında SGM (%1,40) pencereli census'tan (%3,62) iyidir: pencere kullanmadığı için şişme yoktur. P1, P2 taraması: cezasız (0, 0) ham WTA'ya döner; dokulu bölgede büyük *P*₁ (8 ya da 24) en iyisidir (%0,03 ve %0,02); *P*₁ = *P*₂ = 24 dokusuz bölgeyi bozar (%76,22); *P*₂ büyüdükçe dokusuz bölge düzelir ama kenar bozulur. Seçtiğimiz *P*₁ = 2 en iyi değildir; ayarı veri belirler.
- **8. bölüm (eşik: örtülülerin > %80'i geçersiz):** %96,6. Görüş dışı pikseller ancak %55,4 elenir: sol kenarda sağ harita da kenar etkisi taşır; OpenCV bu sütunları baştan atar.
- **9. bölüm (eşik: kendi benek filtresi = OpenCV):** fark 0 piksel. Boşluk doldurmada küçüğü seçmek örtülü bölgede %4,90, büyüğü seçmek %98,90 kötü.
- **10. bölüm:** değerlendirme *x* ≥ *D* sütunlarında. SGBM tekrarlı deseni tümüyle çözer (%0); bizim SGM'miz %11,80. SGBM'nin yansıma bölgesindeki hatası yüksektir (geçerli piksellerde %45,65). Nedeni bu derste ayrıştırılmadı; olası neden, x-Sobel ön süzmesinin lekenin parlaklık eğimini sahne dokusu gibi eşlemesidir. StereoBM dokusuz bölgeyi hiç eşlemez (geçersiz), kalan geçerli piksellerde hata %0'dır: güvenli ama boşluklu.
- **11. bölüm (eşik: ortak geçerli piksellerin > %90'ında fark ≤ 1):** %97,5; ortanca fark 0,096 piksel. Kayıp bölge: NumPy SGM %12,2, SGBM %10,5, WLS %0,3. Kayıp bölgenin çoğu yaprakların sol yanındaki örtülü şeritlerdir (Şekil 8).
- **12. bölüm:** tek iş parçacığında StereoBM 76 FPS, SGBM 21 FPS, HH 11 FPS (*D* = 64). 16 iş parçacığında StereoBM 2,3 kat hızlanır (177 FPS); bu sürüm ve makinede SGBM ve HH belirgin hızlanmadı. Süreler çalıştırmadan çalıştırmaya %10-50 oynar (ilk denemelerde aynı ayarda 40-66 ms görüldü); oranlara bak.

![Sentetik stereo çift, gerçek disparite, bölgeler, census WTA ve SGM sonucu](gorsel/k6-sek-04.png)

*Şekil 4. Üstte sol ve sağ görüntü ile gerçek disparite. Altta solda değerlendirme bölgeleri: kırmızı örtülü şerit ön planın solundadır; siyah görüş dışı şerit görüntünün sol kenarındadır; koyu gri çerçeve değerlendirme dışı 10 piksellik kenar payıdır. Ortada census 7×7 WTA: dokusuz karede ve şeritte gürültü; örtülü şeritte rastgele değerler. Sağda SGM 8 yön ve sol-sağ denetimi: örtülü şerit beyaz (geçersiz), dokusuz karede dağınık delikler.*

![SAD, SSD, NCC ve census ile disparite: aynı ışık ve ışık değişimi](gorsel/k6-sek-05.png)

*Şekil 5. Üst sıra aynı ışık, alt sıra sağ görüntü 1,25 *I* − 15. SAD ve SSD alt sırada dokulu bölgede de bozulur; NCC ve census iki sırada aynı görünür.*

![SAD blok eşlemede pencere boyunun etkisi](gorsel/k6-sek-06.png)

*Şekil 6. SAD 3×3, 9×9, 21×21 ve kötü piksel oranı. Küçük pencere gürültülüdür; büyük pencerede dokusuz kare düzelir, ama ön plan dikdörtgeni şişer ve ince yapılar silinir. Dokulu bölgenin ve kenar bandının eğrisi 5-9 civarında en küçüktür.*

![SGM 1, 2, 4 ve 8 yön](gorsel/k6-sek-07.png)

*Şekil 7. SGM, aynı piksel bazlı census maliyetiyle. Tek yönde yatay çizgiler (streaking) ve ön planın sağında sürüklenme var. İki yön çizgileri kısaltır; dört ve sekiz yön dikey bağı kurar, dokusuz karedeki hata dağınık noktalara döner.*

![aloe çiftinde NumPy SGM, StereoSGBM ve WLS](gorsel/k6-sek-08.png)

*Şekil 8. `aloeL/R`, yarı çözünürlük. NumPy SGM ve StereoSGBM neredeyse aynı haritayı verir (ortak geçerli piksellerin %97,5'inde fark ≤ 1). Beyaz şeritler yaprakların sol yanındaki örtülmelerdir; solda *x* < *D* şeridi hep geçersizdir. WLS bütün delikleri doldurur ve kenarları görüntü kenarına yapıştırır; sağ üstteki yaprak ucunda doldurmanın yanlış değer ürettiği görülür.*

### Sık yapılan hatalar

**Hata 1: SGBM çıktısını 16'ya bölmemek.** Belirti: derinlik 16 kat küçük çıkar; disparite haritası 0-1000 aralığında görünür. Neden: `StereoBM` ve `StereoSGBM` `int16` döndürür ve disparite 16 ile çarpılmıştır (4 kesir biti). Düzeltme: `d = disp.astype(np.float32) / 16`; geçersiz değeri (−16) önce maskele, sonra *Z* = *fB*/*d* hesapla. Negatif değeri bölmeye sokma.

**Hata 2: Işık farkı olan kamerada SAD.** Belirti: aynı sahnede bir kamerada iyi, öbür çiftte kötü harita; dokulu yüzeyde bile parçalı disparite. Neden: kazanç ya da kayma farkı SAD ve SSD'yi bozar (Bölüm 2; kod: %2,16 → %36,82). Düzeltme: census ya da NCC kullan; OpenCV'de x-Sobel ön süzmesi (`preFilterCap`) kaymayı siler. Kameralarda otomatik pozlamayı kilitle ya da iki kamerayı aynı değere ayarla.

**Hata 3: P\_2 \lt P\_1 ya da cezaları blok boyuyla ölçeklememek.** Belirti: SGBM'de harita ya hiç düzgünleşmez ya da kenarları erir; OpenCV belgesi *P*₂ > *P*₁ ister, ama 5.1.0 sürümü bu koşulu denetlemez; yanlış değerle sessizce çalışır. Neden: türetme *P*₂ ≥ *P*₁ ister (Bölüm 7, 5. adım). SGBM'nin maliyeti blok toplamıdır; *b* = 9'da maliyetler *b* = 3'tekinin yaklaşık 9 katıdır. Düzeltme: *P*₁ = 8*c*ₙ*b*², *P*₂ = 32*c*ₙ*b*² ile başla; sonra veride ayarla (kod 7. bölüm: en iyi *P*₁ varsayılandan farklı çıktı).

**Hata 4: numDisparities'i yanlış seçmek.** Belirti: yakın nesneler gürültülü ya da yanlış derinlikte; ya da sol kenarda geniş geçersiz şerit ve gereksiz yavaşlık. Neden: gerçek disparite *d*ₘᵢₙ + *D*'yi aşarsa doğru aday hiç denenmez; WTA yanlış bir adayı seçer. *D* çok büyükse ilk *D* sütun boşa gider ve süre *D* ile artar. Düzeltme: en yakın çalışma uzaklığından *d*ₘₐₓ = *fB*/*Z*ₘᵢₙ hesapla (Ders 0018), 16'nın katına yuvarla; yakın nesne yoksa *d*ₘᵢₙ'i yükselt.

**Hata 5: Geçersiz pikselleri gerçek derinlik saymak.** Belirti: nokta bulutunda kameraya yapışık ya da sonsuza giden noktalar; ortalama uzaklık saçma. Neden: örtülü, dokusuz ve görüş dışı piksellerde WTA her zaman bir sayı döndürür (kod 6. bölüm: dokusuz %82 kötü). Düzeltme: sol-sağ denetimi (`disp12MaxDiff = 1`), benzersizlik oranı ve benek filtresini aç; geçersiz maskesini hattın sonuna kadar taşı. Doldurma (WLS dahil) yaptıysan doldurulmuş pikselleri ayrı işaretle.

**Hata 6: Örtülmeyi büyük disparite ile doldurmak.** Belirti: nesneler sol yanlarına doğru şişer; ön planın "gölgesi" ön plan derinliğinde görünür. Neden: örtülen bölge arkadadır; komşu ön plan değerini yaymak fiziksel olarak yanlıştır. Düzeltme: örtülü pikseli küçük disparite (arka plan) ile doldur (SGM 18; kod 9. bölüm: %4,90'a karşı %98,90).

**Hata 7: FPS'i tek ayarla ölçüp genellemek.** Belirti: masaüstünde 25 FPS ölçülen hat hedef cihazda 5 FPS'e düşer. Neden: süre *W*·*H*·*D* ve yön sayısıyla ölçeklenir; çok iş parçacığı kazancı yönteme göre değişir (kod 12. bölüm: StereoBM 2,3 kat hızlandı, SGBM belirgin hızlanmadı). Düzeltme: hedef çözünürlük, *D* ve mod ile ısınma + tekrar + medyan ölç; önce çözünürlüğü yarıya indirmeyi dene (8 kat kazanç).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Sağ kameranın kazancı soldakinin yarısı (`I_R′ = 0,5 I_R`). Hangi maliyetlerin değeri, doğru eşte ve gürültüsüz durumda, ışık farkı yokmuş gibi kalır?

a) SAD ve SSD

b) Yalnız SSD

c) NCC ve census

d) Hiçbiri; kazanç farkı her maliyeti değiştirir

**Soru 2.** SGM (13), (12)'den farklı olarak her adımda minₖ *L*ᵣ(*p* − *r*, *k*)'yı çıkarır. Bu çıkarmanın sonucu nedir?

a) Daha az yanlış eşleşme verir, çünkü büyük maliyetler bastırılır

b) Argmin değişmez; değerler *C*ₘₐₓ + *P*₂ ile sınırlı kalır ve sabit bitlik tamsayıya sığar

c) Yolun başındaki piksellerin de düzgünleşmesini sağlar

d) *P*₂ ≥ *P*₁ koşulunu gereksiz yapar

**Soru 3.** Eğik bir zeminde disparite her 4 pikselde 1 artıyor. SGM'de bu yüzeyi ucuz tutan hangisidir?

a) Küçük *P*₁: 1 piksellik değişimler az ceza alır

b) Büyük *P*₂: büyük sıçramalar engellenir

c) *P*₁ = *P*₂ seçmek

d) Cezaları sıfır yapmak

**Soru 4.** Ön planın solundaki örtülü bir piksel sol-sağ denetiminde neden çoğunlukla elenir?

a) Maliyeti her zaman `BUYUK` olduğu için

b) Disparitesi her zaman sıfır çıktığı için

c) Benzersizlik oranı onu zaten atmış olduğu için

d) Gerçek eşi sağda ön plan tarafından kapatılmıştır; `q = x − D_L` noktasındaki sağ disparite ön planındır ve `D_L`'den 1'den fazla farklıdır

**Soru 5.** Tamsayı en küçüğün çevresinde *C*(*d* − 1) = 10, *C*(*d*) = 4, *C*(*d* + 1) = 6. Parabolün verdiği alt piksel disparite nedir?

a) *d* − 0,25

b) *d* + 0,25

c) *d* + 0,5

d) *d* + 0,1

### Kendin yap

1. **NCC ile normalleştirilmiş SSD.** Elle örneğin *d* = 0 penceresi için *â* ve *b̂*'yi (ortalaması çıkarılmış, birim boylu) hesapla. ‖*â* − *b̂*‖²'yi doğrudan bul ve 2(1 − NCC) ile karşılaştır. Sonra kazanç-kayma altında normalleştirilmiş SSD'nin neden değişmediğini tek cümleyle açıkla. **Cevap:**  *a* − *ā* = (−3,33; −13,33; 16,67), ‖·‖ = √(466,67) = 21,60 ⇒ *â* = (−0,154; −0,617; 0,772). *b* − *b̄* = (16,67; 6,67; −23,33), ‖·‖ = √(866,67) = 29,44 ⇒ *b̂* = (0,566; 0,226; −0,793). Fark (−0,720; −0,844; 1,564); kareler toplamı 0,519 + 0,712 + 2,446 = 3,677. 2(1 − (−0,8386)) = 3,677. İkisi eşittir (Bölüm 2, 5. adım). Kazanç-kayma *b* − *b̄*'yi yalnız *α* ile çarpar; birim boya getirme bu çarpanı siler, *b̂* aynı kalır. Denetim: `a = np.array([30., 20, 50]); b = np.array([50., 40, 10]); ah = (a - a.mean()) / np.linalg.norm(a - a.mean()); bh = (b - b.mean()) / np.linalg.norm(b - b.mean()); print(((ah - bh) ** 2).sum())` → 3,677.
2. **Gradyana uyarlanan *P*₂.** SGM §II-B'nin önerisini uygula: `P_2 (p) = max(P_1, P_2′/max(|I_L (p) − I_L (p − r)|, 1))`. `yol_adimi`'na piksel başına *P*₂ ver; her yön için `|I_L (p) − I_L (p − r)|`'yi o yönün öncülünden hesapla. Sentetik çiftte *P*₁ = 2 ve *P*₂′ ∈ {96, 192, 384} için 8 yönlü SGM'nin kötü piksel oranını bölge bölge ölç; sabit *P*₂ = 24 ile karşılaştır. Sonucu açıkla. **Cevap:**  Bu makinede ölçüldü (dokulu / kenar / dokusuz / tekrarlı / yansıma, %): sabit *P*₂ = 24: 0,39 / 1,40 / 70,19 / 20,84 / 17,18. *P*₂′ = 96: 0,55 / 3,51 / 77,95 / 72,61 / 26,22. *P*₂′ = 192: 0,45 / 2,10 / 70,89 / 69,41 / 21,70. *P*₂′ = 384: 0,41 / 1,45 / 68,58 / 62,96 / 18,63. **Okuma.** Uyarlama bu çiftte yardım etmez, tekrarlı bölgeyi çok bozar. Neden: sentetik doku her yerde güçlü gradyanlıdır; dokulu yüzeyin içinde de *P*₂ küçülür ve sıçramalar ucuzlar. Şeritte 140 DN'lik kenarlar her 5 pikselde bir gelir; *P*₂ orada *P*₁'e iner ve periyodik çukurlar arasında geçiş serbest kalır. Dokusuz karede gradyan küçüktür; *P*₂ büyür (384'te tavanı yoktur) ve hata 70,19'dan 68,58'e iner. Uyarlamanın varsayımı "derinlik kenarı = parlaklık kenarı, iç bölge düz"dür (SGM §II-E.2'deki varsayımlar). Gerçek iç mekân sahnelerinde (düz duvar önünde nesne) bu varsayım daha geçerlidir. Uygulamada *P*₂'ye bir tavan ve taban konur; OpenCV `StereoSGBM` sabit *P*₂ kullanır.
3. **Tam çözünürlükte bellek.** `aloeL/R` tam çözünürlükte 1282×1110'dur. Yarı çözünürlükte SGBM'nin en büyük disparitesi 79 çıktı. Tam çözünürlükte *D*'yi seç. Maliyet hacminin ve toplam hacmin (*S*) belleğini `uint16` ve `float32` için hesapla. Bu derste yazdığımız NumPy SGM tam çözünürlükte bu makinede çalıştırılmalı mı? İki çözüm öner. **Cevap:**  Tam çözünürlükte disparite iki katıdır: ≈ 158. 16'nın katına yuvarla: *D* = 160. Eleman sayısı 1282·1110·160 = 227.683.200. `uint16`: 455 MB; `float32`: 911 MB. Hem *C* hem *S* gerekir; NumPy sürümünde ayrıca her yön için bir *L*ᵣ ve ara diziler vardır. `float32` ile tepe bellek 3-4 GB'a çıkar. Bu makinede canlı bir hizmet de çalışır; bellek kapısı tutulmalıdır: ağır işten önce boş commit en az 8 GB olmalı. Çözüm 1: yarı çözünürlükte eşle, disparite haritasını büyüt ve 2 ile çarp (8 kat daha az iş; SGM §II-A'nın hiyerarşik fikri). Çözüm 2: görüntüyü örtüşen karolara böl (SGM §II-F); her karoyu ayrı eşle, örtüşen bölgede ağırlıklı ortalamayla birleştir. Üçüncü yol `StereoSGBM`'yi `MODE_SGBM` ile kullanmaktır: tek geçişli olduğu için *W*·*H*·*D* boyunda *S* tutmaz.

**Medium yazısı fikri.** Başlık: "Bir piksel nereye kaydı? SAD'dan SGM'ye stereo eşleme". Üç şekil: (1) elle örnekte yarım pozlamayla SAD'ın yanlış adayı seçtiği tablo ve census'un değişmeyen bitleri; (2) Şekil 7'nin 1-2-4-8 yön dizisi; (3) Şekil 8'de NumPy SGM ile OpenCV'nin aynı haritayı vermesi ve WLS'nin delikleri doldurması.

## Konu 7: Proje: kendi kamera çiftinde stereo derinlik

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0018).** Düzeltilmiş bir çiftte *f* = 500 px, *B* = 0,10 m. Bir noktanın disparitesi *d* = 25 px. Derinlik kaçtır? Disparite 1 px yanlış ölçülürse derinlik ne kadar değişir?

**Soru 2 (Ders 0013).** Zhang yöntemi son adımda neyi en küçükler? `calibrateCamera`'nın döndürdüğü RMS bu toplamdan nasıl çıkar?

**Soru 3 (Ders 0019).** `StereoSGBM.compute` hangi türde ve hangi ölçekte disparite döndürür? `numDisparities` neden 16'nın katıdır?

### Neden gerekli

Modül 4'ün parçaları ayrı ayrı çalışır: kalibrasyon (Ders 0013), epipolar geometri (Ders 0014-0016), üçgenleme (Ders 0017), düzeltme (Ders 0018), eşleme (Ders 0019). Gerçek bir derinlik sistemi bu parçaları tek hatta bağlar. Hatanın çoğu parçaların içinde değil, aralarındaki kararlarda doğar:

- **Taban çizgisi.** Kısa taban çizgisi uzakta derinliği bozar. Uzun taban çizgisi yakında disparite arama aralığını taşırır ve ortak görüşü daraltır.
- **Montaj.** Kalibrasyondan sonra kameralardan biri 0,1 derece dönerse 3 m'deki derinlik %5 kayar (*f* = 500 px, *B* = 10 cm için).
- **Eş zaman.** 10 ms'lik zaman farkı yürüyen bir insanın derinliğini %15'ten fazla bozar (*B* = 10 cm, *v* = 1,5 m/s için). Kare hızını artırmak en kötü zaman farkını küçültür ama sıfırlamaz.
- **Ölçüm.** "Çalışıyor" demek yetmez. Üç sayı raporlanır: kalibrasyon RMS hatası, uçtan uca FPS ve aşama süreleri, geçersiz disparite oranı ve bilinen uzaklıkta yüzde hata.

Bu derste bütün hattı kurup ölçüyoruz. **Bu makinede kamera yok.** Bu derste kamera karesi yerine OpenCV örnek görüntüsü kullanılır: `left01..14.jpg` / `right01..14.jpg` (aynı stereo kameranın satranç tahtası çekimleri; `left10` ve `right10` yok, 13 çift) ve `aloeL/R.jpg` (düzeltilmiş çift). Canlı yakalama betiği tam olarak verilir; gerçek kamerayla çalıştırılmadı, aynı fonksiyon kamera yerine görüntü dizisiyle denendi. FPS kayıtlı karelerle ölçülür. Bilinen uzaklık satranç tahtasının kare boyuyla tanımlanır (birim: bir kare).

### Sezgi

İki gözünü sırayla kapatıp parmağına bak. Yakın parmak çok kayar, uzak ağaç az kayar. Kayma miktarı disparitedir (disparity); derinlikle ters orantılıdır. Göz bebeklerin arası taban çizgisidir (baseline). Taban çizgisi büyüdükçe kayma büyür; uzak nesneyi de ayırt edersin. Ama çok yakın nesne bir gözde görüş alanının dışına düşer.

Şekil 1 düzeltilmiş (rectified) iki kamerayı üstten gösterir. İki görüntü düzlemi aynı doğrudadır; eş nokta aynı satıra düşer. Kayma yalnız yataydır.

![Düzeltilmiş stereo çiftin üstten görünüşü: taban çizgisi, odak uzaklığı, derinlik ve disparite](gorsel/k7-sek-01.png)

*Şekil 1. Düzeltilmiş stereo çift, üstten görünüş. İki kamera aynı yöne bakar; sağ kamera sol kameradan *B* kadar sağdadır. *P* noktası iki görüntü düzlemine farklı sütunda düşer. Sütun farkı disparitedir: *d* = *fB*/*Z*. Sağdaki kutu ortak görüş koşulunu gösterir: sol görüntüde `x_L < d` olan sütunun eşi sağ görüntünün dışındadır.*

Projeyi iki zaman ölçeğinde düşün. **Kurulum** bir kez yapılır: montaj, taban çizgisi seçimi, kalibrasyon, düzeltme haritası. **Canlı döngü** her karede döner: yakalama, düzeltme, eşleme, derinlik. Kurulumun her adımı bir sayı üretir ve kaydedilir. Canlı döngünün her aşaması ayrı süre ölçer. Şekil 2 hattı ve ölçülecek üç çıktıyı gösterir.

![Stereo derinlik projesinin hattı: kurulum ve canlı döngü, ölçülecek üç çıktı](gorsel/k7-sek-02.png)

*Şekil 2. Projenin hattı. Üst sıra bir kez çalışır ve sonucu dosyaya yazar. Alt sıra her karede çalışır; her aşamanın süresi ayrı ölçülür. Yeşil kutular raporlanacak üç çıktıdır.*

Üçüncü sezgi zamanla ilgilidir. İki kamera bağımsız saatle çekiyorsa, aynı "çift" aslında iki farklı anı gösterir. Nesne o arada yürüdüyse sağ görüntüde fazladan kayar. Bu kayma disparitenin içine karışır ve derinliği bozar. Şekil 3 serbest koşan iki kameranın zaman çizgisini gösterir.

![Serbest koşan iki kameranın kare zamanları ve en yakın eşleme](gorsel/k7-sek-03.png)

*Şekil 3. Serbest koşan (free-running) iki kamera aynı kare hızında ama farklı evrede çeker. Her sol kare en yakın sağ kareyle eşlenir. Aradaki Δ*t* evreye bağlıdır ve en çok *T*/2 olabilir. Saatler yavaşça kaydığında evre bütün değerleri tarar (Şekil 4).*

### Matematik: adım adım

**Gösterim.** *f*: düzeltilmiş görüntüde odak uzaklığı (piksel). `c_x, c_y`: ana nokta (piksel). *B*: taban çizgisi (metre ya da "kare"). *Z*: derinlik, sol kamera ekseni boyunca. *d*: disparite (piksel), `d = x_L − x_R`. Δ*d*: disparite belirsizliği. *W*, *H*: görüntü genişliği ve yüksekliği (piksel). *D*: `numDisparities`, *d*₀: `minDisparity`. **k**: bozulma katsayıları (OpenCV'de `distCoeffs`). *R*ᵢ, *t*ᵢ: tahtanın *i*. görüntüdeki pozu; *R*, **T**: sağ kameranın sol kameraya göre dönmesi ve ötelemesi; *R*₁ʳᵉᶜᵗ, *R*₂ʳᵉᶜᵗ: düzeltme dönmeleri. *w*: homojen bileşen. *e*: kabul edilen göreli derinlik hatası. *T*: kare aralığı (ms). `Δt = t_sağ − t_sol`. *v*: nesnenin yatay hızı. *N*: kamera başına köşe sayısı. Metinde ondalık ayırıcı virgüldür; kod çıktısında noktadır.

#### 1. Derinlik ve disparite: *Z* = *fB*/*d*

Varsayımlar: iki kamera düzeltilmiştir; aynı iç parametreyi (*f*, *c*ₓ, `c_y`) paylaşır; dönmeleri aynıdır; sağ kameranın merkezi sol kamera çerçevesinde (*B*, 0, 0) noktasındadır (Ders 0018).

![Türetme kartı: 1. Derinlik ve disparite: Z = fB/d](gorsel/k7-tur-01.png)

*Türetme kartı: Derinlik ve disparite: Z = fB/d (adımlar numaralı).*

#### 2. Derinlik hatası

![Türetme kartı: 2. Derinlik hatası](gorsel/k7-tur-02.png)

*Türetme kartı: Derinlik hatası (adımlar numaralı).*

Mutlak hata *Z*² ile büyür. Bu, kaynak notundaki Δ*Z* ≈ *Z*²Δ*d*/(*fB*) formülüdür. Δ*d* alt piksel (sub-pixel) kestirimin kalitesine bağlıdır. SZ §11.4.1 (s. 550) alt piksel kestirim yöntemlerini anlatır ve dokulu bölgede güvenin yüksek, dokusuz bölgede düşük olduğunu söyler (Şekil 11.10, s. 551); sayısal bir Δ*d* vermez. Bu projede Δ*d* = 0,25 px varsayıldı. Kodun ölçümü bu varsayımla uyumludur: köşe disparitesinde |*h*| medyanı %0,10 (Bölüm 9).

#### 3. Hedef derinlik aralığına göre taban çizgisi seçimi

Proje bir derinlik aralığı [*Z*ₘᵢₙ, *Z*ₘₐₓ] ve bir doğruluk hedefi *e* ile başlar. Kamera (*f*, *W*) ve eşleyici (*D*, Δ*d*) belli. Bilinmeyen *B*'dir.

![Türetme kartı: 3. Hedef derinlik aralığına göre taban çizgisi seçimi](gorsel/k7-tur-03.png)

*Türetme kartı: Hedef derinlik aralığına göre taban çizgisi seçimi (adımlar numaralı).*

#### 4. Sabit montaj: küçük dönmenin etkisi

Kalibrasyon *R* ve *T*'yi bir anda ölçer. Montaj gevşerse ölçü eskir. Sağ kamera kalibrasyondan sonra kendi dikey ekseni etrafında küçük bir *δ* açısıyla (sapma, yaw) dönsün.

![Türetme kartı: 4. Sabit montaj: küçük dönmenin etkisi](gorsel/k7-tur-04.png)

*Türetme kartı: Sabit montaj: küçük dönmenin etkisi (adımlar numaralı).*

Pratik kurallar: iki kamerayı tek, rijit bir çubuğa vida ve kilit pulu ile bağla; otomatik odak ve yakınlaştırmayı kapat (*K* değişir); kalibrasyondan sonra montaja dokunma; her açılışta satır hizasını (Bölüm 7) bir kez denetle.

#### 5. Eş zamanlı yakalama ve zaman damgası

Varsayım: nesne sol kameranın çekim anında (*X*, *Y*, *Z*)'dedir ve yatayda sabit *v* hızıyla gider. Sağ kare Δ*t* sonra çekilir. *Z* değişmez (yalnız yatay hareket).

![Türetme kartı: 5. Eş zamanlı yakalama ve zaman damgası](gorsel/k7-tur-05.png)

*Türetme kartı: Eş zamanlı yakalama ve zaman damgası (adımlar numaralı).*

**En yakın eşlemenin sınırı.** İki kamera aynı *T* ile ama bağımsız saatle çeksin. Sağ kareler *s*ₖ = *φ* + *kT* anlarındadır. Bir sol kare *t* anında gelsin.

![Türetme kartı: 5. Eş zamanlı yakalama ve zaman damgası](gorsel/k7-tur-06.png)

*Türetme kartı: Eş zamanlı yakalama ve zaman damgası (adımlar numaralı).*

**Kabul oranı.** Bir çift |Δ*t*| ≤ *τ* ise derinliğe girsin. Yukarıdaki sonuçtan, hata en çok *e* olsun istersek *τ* = *eB*/*v*ₘₐₓ. Saatler arasında *ρ* kadar hız farkı (kayma, drift) varsa evre her karede *ρT* kayar ve *T*/*ρ* sürede bir tam tur atar. Gözlem süresi tam sayıda tur ise evre [−*T*/2, *T*/2) aralığında düzgün dağılır ve

![Formül: P(|\Delta t| \le \tau) = \frac{2\tau}{T}.](gorsel/k7-form-01.png)

*e* = 0,02, *B* = 0,1 m, *v* = 1,5 m/s: *τ* = 1,333 ms; *T* = 40 ms ile kabul oranı 0,0667. Serbest koşan iki kameranın çiftlerinin yalnız %6,7'si hareketli insan için yeterince eş zamanlıdır. Kodda 100 ppm kayma ve 0,5 ms titreme ile 800 s benzetildi (iki tam tur); kabul oranı 0,0654 çıktı.

**Çözüm yolları.** (1) Donanım tetikleme (hardware trigger): iki sensör aynı tetik hattıyla pozlanır; Δ*t* mikrosaniye düzeyine iner. (2) Yazılımda `grab()` ile iki kareyi art arda kilitle, sonra `retrieve()` ile çöz. OpenCV belgesi (videoio, `VideoCapture::grab`) bu kalıbı donanım eşzamanı olmayan çok kameralı düzen için önerir: çözme süresi iki grab arasına girmez. Ama pozlama evresini değiştirmez. (3) IP kamerada iki kamerayı aynı NTP sunucusuna bağla, RTP zaman damgasını kullan, her çifti damga farkına göre seç. (4) Her durumda her çift için *t*ₛₒₗ, `t_sağ`, Δ*t* ve kabul bayrağını kaydet. Kayıt olmadan derinlikteki ani sıçramanın zaman farkından mı, eşlemeden mi geldiği ayrılamaz.

**Dikkat: damga ile pozlama anı.** `grab()`'dan sonra okunan `perf_counter` karenin sürücüden geldiği anı gösterir, pozlama anını değil. İki kameranın iletim gecikmesi farklıysa sabit bir kayma kalır. Bunu ölçmenin basit yolu: iki kameraya aynı anda milisaniye sayan bir ekran ya da yanıp sönen LED göster; iki karedeki sayının farkı gerçek Δ*t*'dir.

#### 6. Tek tek ve stereo kalibrasyon; RMS hatasının tanımı

![Türetme kartı: 6. Tek tek ve stereo kalibrasyon; RMS hatasının tanımı](gorsel/k7-tur-07.png)

*Türetme kartı: Tek tek ve stereo kalibrasyon; RMS hatasının tanımı (adımlar numaralı).*

**Eşik.** RMS için evrensel bir eşik yoktur; köşe kestiriminin kalitesine, çözünürlüğe ve lense bağlıdır. Bu projede 640×480 ve alt piksel köşe ile **RMS < 0,5 px** kabul ölçütü seçildi. Görüntü başına hata da okunur: bir görüntünün hatası diğerlerinin birkaç katıysa (bu veride çift 02: 1,23 px) o görüntü şüphelidir (Alıştırma 2).

#### 7. Düzeltme haritaları: bir kez hesapla, kaydet

![Türetme kartı: 7. Düzeltme haritaları: bir kez hesapla, kaydet](gorsel/k7-tur-08.png)

*Türetme kartı: Düzeltme haritaları: bir kez hesapla, kaydet (adımlar numaralı).*

#### 8. Disparite, derinlik ve *Q* matrisi

![Türetme kartı: 8. Disparite, derinlik ve Q matrisi](gorsel/k7-tur-09.png)

*Türetme kartı: Disparite, derinlik ve Q matrisi (adımlar numaralı).*

#### 9. Bilinen uzaklıkta derinlik doğrulaması

Gerçek projede metreyle ölçülmüş bir hedef kullanılır. Bu derste hedef satranç tahtasıdır: kare boyu biliniyor (birim: 1 kare).

![Türetme kartı: 9. Bilinen uzaklıkta derinlik doğrulaması](gorsel/k7-tur-10.png)

*Türetme kartı: Bilinen uzaklıkta derinlik doğrulaması (adımlar numaralı).*

Kare boyu: `left_intrinsics.yml` dosyası aynı tahta için `square_size = 0,025` yazar. Bu derste mm değerleri bu varsayıma dayanır; asıl birim "kare"dir.

#### 10. Uçtan uca FPS ve aşama süreleri

![Türetme kartı: 10. Uçtan uca FPS ve aşama süreleri](gorsel/k7-tur-11.png)

*Türetme kartı: Uçtan uca FPS ve aşama süreleri (adımlar numaralı).*

#### 11. Çözünürlük ve disparite aralığının FPS'e etkisi

![Türetme kartı: 11. Çözünürlük ve disparite aralığının FPS'e etkisi](gorsel/k7-tur-12.png)

*Türetme kartı: Çözünürlük ve disparite aralığının FPS'e etkisi (adımlar numaralı).*

Kodun aloe ölçümünde 1282×1110, *D* = 128 ile 641×555, *D* = 64 arasındaki oran 87,53/13,62 = 6,4 çıktı; kuram 8 der. Fark sabit maliyetten (*a*) ve önbellek etkisinden gelir.

#### 12. Sonuçların README'ye ve Medium yazısına aktarılması

Ölçüm koşulu yazılmayan sayı başkası için anlamsızdır. README'de şu sırayı izle:

1. **Kurulum.** Kamera modeli, çözünürlük, *B*, montaj biçimi, eşzaman yöntemi (tetik mi, yazılım mı), *d*₀ ve *D*.
2. **Çıktı 1.** RMS: sol, sağ, stereo ayrı; görüntü sayısı ve tahta boyu; eşik.
3. **Çıktı 2.** Aşama tablosu (medyan ve p95, ms), uçtan uca FPS; işlemci, iş parçacığı sayısı, OpenCV sürümü; ısınma ve tekrar sayısı.
4. **Çıktı 3.** Geçersiz oran (hangi bölgede), bilinen uzaklıkta yüzde hata (hedef, uzaklık, kaç nokta).
5. **Çözünürlük ve *D* tablosu.** Kod bu tabloyu Markdown olarak `cikti/0020_olcum_tablosu.md` dosyasına yazar; README'ye kopyalanır.
6. **Sınırlar.** Ne denenmedi (burada: gerçek kamera, donanım tetikleme), hangi varsayım kullanıldı (kare = 25 mm).

Medium yazısı README'nin hikâyeleştirilmiş hâlidir: bir soru, bir şekil, bir sayı. Taslak dersin sonunda (Kendin yap).

### Elle örnek

Her ara sonucu yaz. Kodun 1. bölümü aynı sayıları basar. Değerler: *f* = 500 px, *B* = 0,10 m, *W* = 640.

#### Adım 1: derinlik ve hatası

1. *Z* = 2 m: *d* = *fB*/*Z* = 500·0,10/2 = 50/2 = 25 px. Kod: `25.000 px`.
2. Δ*d* = 0,25: Δ*Z* ≈ *Z*²Δ*d*/(*fB*) = 4·0,25/50 = 1/50 = 0,02 m, yani %1. Kod: `0.0200 m (1.00 %)`.
3. Tam: 50/24,75 = 2,0202 m; 50/25,25 = 1,9802 m. Hata +0,0202 ve −0,0198: simetrik değil.

#### Adım 2: taban çizgisi aralığı

*Z*ₘᵢₙ = 0,5 m, *Z*ₘₐₓ = 3 m, *e* = 0,02, Δ*d* = 0,25, *D* = 128.

1. *B*ₘᵢₙ = *Z*ₘₐₓΔ*d*/(*fe*) = 3·0,25/(500·0,02) = 0,75/10 = 0,075 m.
2. *B*ₘₐₓ = *DZ*ₘᵢₙ/*f* = 128·0,5/500 = 64/500 = 0,128 m.
3. Bağdaşma: *Z*ₘₐₓ/*Z*ₘᵢₙ = 6 ≤ *De*/Δ*d* = 128·0,02/0,25 = 10,24. Uygun.
4. *B* = 0,10 seç. *d*ₘᵢₙ = 50/3 = 16,667, *d*ₘₐₓ = 50/0,5 = 100 px. *D* = 16⌈101/16⌉ = 16·7 = 112.
5. Ortak görüş *Z*ₘᵢₙ'de: (640 − 100)/640 = 540/640 = 0,8438.

Kod: `B_min = 0.0750`, `B_max = 0.1280`, `numDisparities = 112`, `0.8438`.

#### Adım 3: montajda 0,1° sapma

1. *δ* = 0,1·*π*/180 = 0,0017453 rad. *fδ* = 500·0,0017453 = 0,8727 px.
2. *Z* = 3: *d* = 16,667; *Z*′ = 50/(16,667 + 0,8727) = 50/17,539 = 2,8507 m; hata (2,8507 − 3)/3 = −0,0498: −%4,98.
3. *Z* = 0,5: *d* = 100; *Z*′ = 50/100,8727 = 0,4957 m; hata −%0,87.

#### Adım 4: eş zaman hatası ve kabul eşiği

1. *v* = 1,5 m/s, Δ*t* = 0,010 s: *v*Δ*t* = 0,015 m; *v*Δ*t*/*B* = 0,15.
2. *Z*′/*Z* = 1/(1 − 0,15) = 1/0,85 = 1,1765.
3. Sentetik doğrulama: *X* = 0,3, *Z* = 2. `x_L − c_x = 500·0,3/2 = 75`. `x_R − c_x = 500(0,3 + 0,015 − 0,1)/2 = 500·0,215/2 = 53,75`. *d* = 21,25. *Z*′ = 50/21,25 = 2,3529 = 2·1,1765. Kod: `Z' = 2.3529 (formül 2.3529)`.
4. *τ* = *eB*/*v* = 0,02·0,1/1,5 = 0,0013333 s = 1,333 ms. Kabul oranı 2*τ*/*T* = 2,667/40 = 0,0667.

#### Adım 5: RMS'nin böleni

İki nokta, artıklar (0,3; −0,4) ve (0,0; 0,5).

1. Kareler toplamı: 0,09 + 0,16 + 0 + 0,25 = 0,50.
2. OpenCV tanımı (nokta başına): √(0,50/2) = √(0,25) = 0,5 px.
3. Koordinat başına: √(0,50/4) = 0,3536 px. Oran √2.

#### Adım 6: *Q* ile bir piksel

*c*ₓ = 320, `c_y = 240`, *f* = 500, *T*ₓ = −0,1. Piksel (420, 240), *d* = 25.

1. *Q*[420 240 25 1]ᵀ = [420 − 320, 240 − 240, 500, 25/0,1]ᵀ = [100, 0, 500, 250]ᵀ.
2. *w* = 250 ile böl: (0,4; 0; 2,0) m. Denetim: *X* = (*x* − *c*ₓ)*Z*/*f* = 100·2/500 = 0,4.
3. SGBM ham değeri 400 ise *d* = 400/16 = 25 px.

#### Adım 7: harita belleği ve FPS

1. 640×480: iki `float32` harita 640·480·4·2 = 2 457 600 B. Sabit noktalı: 640·480·4 + 640·480·2 = 1 228 800 + 614 400 = 1 843 200 B.
2. Aşamalar 4; 1; 12; 0,5 ms. Toplam 17,5 ms. Sıralı FPS 1000/17,5 = 57,14. Hatlı üst sınır 1000/12 = 83,33. Gecikme yine en az 17,5 ms.

### Kod: kalibrasyon, düzeltme, derinlik ve ölçüm

Dosya: `asama-4/kod/0020_stereo_derinlik_projesi.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0020_stereo_derinlik_projesi.py`. Süre yaklaşık 13 saniye. Tohum sabit (`default_rng(0)`); süreler dışındaki bütün sayılar her çalıştırmada aynıdır. Ortam: Python 3.12.10, NumPy 2.5.5, OpenCV contrib 5.1.0, Windows 11, AMD Ryzen 7 9700X (8 çekirdek, 16 mantıksal), yalnız CPU. Ölçüm sırasında makinede başka işler çalışıyordu; p95 değerleri bu yükü yansıtır. Girdi: `asama-4/veri/opencv/`; dosya yoksa kod indirme adresini yazar. Gerçek kamera çifti için: `python 0020_stereo_derinlik_projesi.py --canli 0 1` (çalıştırılmadı; bu makinede kamera yok).

**Tek dosyada iki betik.** Müfredat "kalibrasyon, düzeltme ve canlı derinlik betiği" ile "ölçüm tablosunu üreten betik" ister. İkisi aynı dosyadadır: `main()` kalibrasyon, düzeltme ve ölçüm tablosunu üretir; `canli_derinlik()` canlı betiktir ve `--canli` bayrağıyla tek başına çalışır.

**Yardımcı fonksiyonlar.**

- `olc(f, isinma, tekrar)` ve `ozet(t)`: ısınma, tekrarlı `perf_counter_ns` ölçümü; medyan ve p95 (Ders 0008).
- `tahta_noktalari()`: 9×6 köşenin 3B koordinatı, *Z* = 0 düzleminde, birim bir kare. `np.mgrid` önce sütunu, sonra satırı sayar; `findChessboardCorners`'ın sırasıyla aynı.
- `kose_bul(gri)`: köşe bulma ve `cornerSubPix` (11×11 pencere, 30 yineleme ya da 0,01 px). OpenCV 5.1.0 köşeleri (*N*, 2) döndürdü; fonksiyon OpenCV 4 ile uyumlu (*N*, 1, 2) biçimine çevirir.
- `sgbm_kur(D, blok, d0)`: *P*₁ = 8 blok², *P*₂ = 32 blok² (gri görüntü, OpenCV örneğindeki değerler; SGM (11)'de *P*₂ ≥ *P*₁); sol-sağ denetimi `disp12MaxDiff=1` (SGM (15a)); benzersizlik oranı 10; benek penceresi 100, aralığı 2; `MODE_SGBM_3WAY`.
- `derinlik(disp16, f, B)`: 16'ya bölme, *d* > 0 maskesi, *Z* = *fB*/*d*; geçersiz piksel NaN. Bu maske *d*₀ = 0 içindir (Hata 3).
- `canli_derinlik(...)`: Şekil 2'nin alt sırası. Haritaları `.npz`'den yükler; iki `grab()`'ı art arda çağırır ve her birinin anını kaydeder; sonra `retrieve()`. Boyut kalibrasyonla uyuşmazsa durur. `remap` önceden ayrılmış tampona yazar (`dst=`, Ders 0008). Her kare için Δ*t*, kabul bayrağı (|Δ*t*| ≤ `tolerans_ms`), dört aşama süresi, toplam süre, geçersiz oran ve görüntü ortasındaki derinlik CSV'ye yazılır. Derinlik her karede hesaplanır (süreler karşılaştırılabilir kalsın); kabul edilmeyen çiftte orta derinlik NaN yazılır. Yakalama süresi döngü başından ölçülür: `grab()` beklemesi, `retrieve()` ve gri dönüşüm buna girer.

**Bölümler.**

1. Elle örneğin bütün sayıları; eş zaman formülünün sentetik izdüşümle sınanması.
2. Dört hedef aralık için *B*ₘᵢₙ, *B*ₘₐₓ tablosu.
3. 800 s'lik iki serbest kamera benzetimi: `searchsorted` ile her sol karenin sağdaki komşusu bulunur, iki adaydan yakın olan seçilir; |Δ*t*| sınırı ve kabul oranı denetlenir; kayıt `0020_zaman_damgalari.csv`.
4. 13 çiftte köşe; iki `calibrateCamera`; RMS'nin elle hesabı (`projectPoints` ile artık); `stereoCalibrateExtended` (`CALIB_FIX_INTRINSIC`) görüntü başına pozları da döndürür, böylece stereo RMS de elle hesaplanır; karşılaştırma için bütün parametrelerin birlikte iyileştirildiği `CALIB_USE_INTRINSIC_GUESS`; *F* ile epipolar uzaklık.
5. `stereoRectify` (`alpha=0`: yalnız geçerli pikseller); harita hesaplama ve yükleme süresi; kaydedilen ve yüklenen haritanın aynı çıktısı; iki harita biçimi; satır hizası üç yolla: ham köşe, düzeltilmiş nokta (`undistortPoints` + *R*ᵢʳᵉᶜᵗ, *P*ᵢ), düzeltilmiş görüntüde yeniden bulunan köşe.
6. Köşe dispariteleri ile *D* seçimi; SGBM; `reprojectImageTo3D` karşılaştırması; geçersiz oran iki bölgede.
7. 13 çiftte `solvePnP` referansı; köşe disparitesi ve SGBM ile yüzde hata; komşu köşe uzaklığı.
8. 130 karelik uçtan uca döngü ve aşama süreleri.
9. aloe çiftinde 3 çözünürlük × 3 *D*; iki süre modeli; README tablosu.
10. `canli_derinlik`'in kuru denemesi: kaynak olarak `left%02d.jpg` deseni. OpenCV görüntü dizisini bir video gibi açar; dizi `left10` eksik olduğu için 9 karede biter.

```
"""Ders 0020 — Proje: kendi kamera çiftinde stereo derinlik.

Bölümler:
  1. Elle örnek: Z = fB/d, derinlik hatası, taban çizgisi aralığı, montaj ve eş zaman hatası,
     RMS tanımı, Q matrisi, SGBM'in 16 katlı çıktısı, harita belleği, FPS
  2. Taban çizgisi seçimi tablosu (hedef derinlik aralığına göre)
  3. Eş zamanlı yakalama: zaman damgası kaydı ve en yakın eşleme benzetimi
  4. Tek tek kalibrasyon ve stereo kalibrasyon; RMS'nin elle yeniden hesabı
  5. Düzeltme: stereoRectify, haritaların bir kez hesaplanıp kaydedilmesi, satır hizası
  6. SGBM ile disparite ve derinlik; reprojectImageTo3D ile karşılaştırma
  7. Bilinen uzaklıkta derinlik doğrulaması (satranç tahtası, birim: kare)
  8. Uçtan uca FPS ve aşama süreleri (kayıtlı karelerle)
  9. Çözünürlük ve disparite aralığının FPS'e etkisi; README tablosu
 10. Canlı derinlik betiğinin kuru denemesi (kamera yerine görüntü dizisi)

Bu makinede kamera yok. Bu derste kamera karesi yerine OpenCV örnek görüntüleri kullanılır:
left01..14.jpg / right01..14.jpg (satranç tahtası, 9x6 iç köşe) ve aloeL/R.jpg.
canli_derinlik() gerçek kamera içindir; "--canli" bayrağıyla çalışır. Burada çalıştırılmadı.
Süreler bu makineye özgüdür. Yalnız CPU.
"""
import csv
import math
import platform
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "opencv"
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
TAHTA = (9, 6)                             # iç köşe sayısı (sütun, satır)
CIFTLER = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]   # left10/right10 yok
HARITA_DOSYASI = CIKTI / "0020_duzeltme_haritalari.npz"
np.set_printoptions(precision=4, suppress=True)
sys.stdout.reconfigure(encoding="utf-8")     # Windows konsolunda Türkçe harf
rng = np.random.default_rng(0)             # tohum sabit


def baslik(s):
    print()
    print(f"== {s} ==")


def olc(f, isinma=3, tekrar=30):
    """Isınma, sonra tekrarlı ölçüm; ms dizisi döndürür."""
    for _ in range(isinma):
        f()
    t = np.empty(tekrar)
    for i in range(tekrar):
        b = time.perf_counter_ns()
        f()
        t[i] = (time.perf_counter_ns() - b) / 1e6
    return t


def ozet(t):
    return float(np.median(t)), float(np.percentile(t, 95))


def dosya_denetle(adlar):
    eksik = [a for a in adlar if not (VERI / a).exists()]
    if eksik:
        print("Eksik dosya. İndir ve", VERI, "altına koy:")
        for a in eksik:
            print("  ", ADRES + a)
        sys.exit(1)


def gri_oku(ad):
    return cv2.imread(str(VERI / ad), cv2.IMREAD_GRAYSCALE)


def tahta_noktalari():
    """Satranç tahtası köşelerinin 3B koordinatı; birim: bir kare."""
    p = np.zeros((TAHTA[0] * TAHTA[1], 3), np.float32)
    p[:, :2] = np.mgrid[0:TAHTA[0], 0:TAHTA[1]].T.reshape(-1, 2)
    return p


def kose_bul(gri):
    ok, k = cv2.findChessboardCorners(gri, TAHTA,
                                      cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    olcut = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    k = cv2.cornerSubPix(gri, k, (11, 11), (-1, -1), olcut)
    return k.reshape(-1, 1, 2).astype(np.float32)   # OpenCV 5 (N, 2) döndürür; (N, 1, 2) yap


def sgbm_kur(num_disp, blok=5, min_disp=0):
    """SGBM; P1, P2 OpenCV örneğindeki gibi 8·cn·blok² ve 32·cn·blok² (cn = 1, gri)."""
    return cv2.StereoSGBM_create(
        minDisparity=min_disp, numDisparities=num_disp, blockSize=blok,
        P1=8 * blok * blok, P2=32 * blok * blok,
        disp12MaxDiff=1, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def derinlik(disp16, f, B):
    """SGBM çıktısı (int16, 16 kat) → derinlik. Geçersiz piksel NaN."""
    d = disp16.astype(np.float32) / 16.0
    Z = np.full(d.shape, np.nan, np.float32)
    gecerli = d > 0                           # geçersiz kod -1; d = 0 sonsuz derinlik
    Z[gecerli] = (f * B) / d[gecerli]
    return Z, gecerli


# ---------------------------------------------------------------------------
# Canlı derinlik betiği (gerçek kamera çifti için). Bu makinede kamera yok:
# 10. bölüm aynı fonksiyonu kamera yerine görüntü dizisiyle kuru dener.
# ---------------------------------------------------------------------------
def canli_derinlik(kaynak_sol, kaynak_sag, harita_yolu, kayit_yolu, en_cok_kare=None,
                   goster=True, num_disp=64, tolerans_ms=5.0):
    """İki VideoCapture'dan eş zamanlı kare al, düzelt, SGBM, derinlik; zaman damgası kaydet.

    kaynak_sol/kaynak_sag: kamera numarası (0, 1), RTSP adresi ya da görüntü dizisi deseni.
    tolerans_ms: |t_sol - t_sag| bundan büyükse çift kabul edilmez: derinlik yine hesaplanır
    (süreler karşılaştırılabilir kalsın), ama orta_Z alanına NaN yazılır; kabul bayrağı 0.
    yakalama_ms grab beklemesini, retrieve'i ve gri dönüşümü kapsar; toplam_ms döngü başından
    derinliğin sonuna kadardır.
    """
    h = np.load(harita_yolu)
    m1x, m1y, m2x, m2y = h["m1x"], h["m1y"], h["m2x"], h["m2y"]
    f, B = float(h["f"]), float(h["B"])
    boyut = tuple(int(v) for v in h["boyut"])          # (W, H)
    sol, sag = cv2.VideoCapture(kaynak_sol), cv2.VideoCapture(kaynak_sag)
    for cap in (sol, sag):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)            # destekleyen arka uçta eski kare birikmez
    sgbm = sgbm_kur(num_disp)
    dL = np.empty((boyut[1], boyut[0]), np.uint8)     # tamponlar bir kez ayrılır
    dR = np.empty_like(dL)
    satirlar, n = [], 0
    try:
        while en_cok_kare is None or n < en_cok_kare:
            # 1) yakalama: önce ikisine de grab (yalnız kareyi kilitler, çözmez), sonra retrieve
            t0 = time.perf_counter_ns()                  # grab kameranın sonraki karesini bekler
            ok1 = sol.grab()
            t_sol = time.perf_counter_ns()
            ok2 = sag.grab()
            t_sag = time.perf_counter_ns()
            if not (ok1 and ok2):
                break
            _, kL = sol.retrieve()
            _, kR = sag.retrieve()
            gL = cv2.cvtColor(kL, cv2.COLOR_BGR2GRAY) if kL.ndim == 3 else kL
            gR = cv2.cvtColor(kR, cv2.COLOR_BGR2GRAY) if kR.ndim == 3 else kR
            t1 = time.perf_counter_ns()
            if gL.shape[::-1] != boyut or gR.shape[::-1] != boyut:
                raise ValueError(f"kare boyu {gL.shape[::-1]}, kalibrasyon boyu {boyut}")
            dt_ms = (t_sag - t_sol) / 1e6
            # 2) düzeltme: haritalar diskten geldi; her karede yalnız remap
            cv2.remap(gL, m1x, m1y, cv2.INTER_LINEAR, dst=dL)
            cv2.remap(gR, m2x, m2y, cv2.INTER_LINEAR, dst=dR)
            t2 = time.perf_counter_ns()
            # 3) eşleme
            disp16 = sgbm.compute(dL, dR)
            t3 = time.perf_counter_ns()
            # 4) derinlik
            Z, gecerli = derinlik(disp16, f, B)
            t4 = time.perf_counter_ns()
            kabul = abs(dt_ms) <= tolerans_ms
            orta = Z[boyut[1] // 2, boyut[0] // 2] if kabul else np.nan   # kabul yoksa derinlik kullanılmaz
            satirlar.append([n, t_sol, t_sag, f"{dt_ms:.3f}", int(kabul),
                             f"{(t1 - t0) / 1e6:.3f}", f"{(t2 - t1) / 1e6:.3f}",
                             f"{(t3 - t2) / 1e6:.3f}", f"{(t4 - t3) / 1e6:.3f}",
                             f"{1 - gecerli.mean():.4f}", f"{orta:.3f}", f"{(t4 - t0) / 1e6:.3f}"])
            if goster:
                g = cv2.normalize(disp16, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
                cv2.imshow("disparite", cv2.applyColorMap(g, cv2.COLORMAP_TURBO))
                if cv2.waitKey(1) == 27:                     # Esc ile çık
                    break
            n += 1
    finally:
        sol.release()
        sag.release()
        if goster:
            cv2.destroyAllWindows()
    with open(kayit_yolu, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["kare", "t_sol_ns", "t_sag_ns", "dt_ms", "kabul", "yakalama_ms",
                    "duzeltme_ms", "esleme_ms", "derinlik_ms", "gecersiz_oran", "orta_Z", "toplam_ms"])
        w.writerows(satirlar)
    return satirlar


def main():
    dosya_denetle([f"left{i:02d}.jpg" for i in CIFTLER] + [f"right{i:02d}.jpg" for i in CIFTLER]
                  + ["aloeL.jpg", "aloeR.jpg", "left_intrinsics.yml"])
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, OpenCV {cv2.__version__}, "
          f"OpenCV iş parçacığı {cv2.getNumThreads()}")

    # ------------------------------------------------------------------
    baslik("1. Elle örnek")
    f, B, Z = 500.0, 0.10, 2.0
    d = f * B / Z
    print(f"d = fB/Z = {f}*{B}/{Z} = {d:.3f} px")
    dd = 0.25
    print(f"dZ ~ Z^2*dd/(fB) = {Z**2 * dd / (f * B):.4f} m ({100 * Z * dd / (f * B):.2f} %); "
          f"tam: fB/(d-0.25) = {f*B/(d-dd):.4f}, fB/(d+0.25) = {f*B/(d+dd):.4f}")
    Zmin, Zmax, e, W = 0.5, 3.0, 0.02, 640
    Bmin = Zmax * dd / (f * e)
    Bmax = 128 * Zmin / f
    print(f"B_min = Zmax*dd/(f*e) = {Bmin:.4f} m; B_max = 128*Zmin/f = {Bmax:.4f} m")
    dmin, dmax = f * 0.1 / Zmax, f * 0.1 / Zmin
    nd = int(math.ceil((dmax + 1) / 16) * 16)
    print(f"B = 0.10: d aralığı [{dmin:.3f}, {dmax:.3f}] px; numDisparities = {nd}; "
          f"Zmin'de ortak görüş (W-d)/W = {(W - dmax) / W:.4f}")
    delta = math.radians(0.1)
    fd = f * delta
    for Zt in (3.0, 0.5):
        dt = f * 0.1 / Zt
        Zp = f * 0.1 / (dt + fd)
        print(f"sapma 0.1 derece: f*delta = {fd:.4f} px; Z = {Zt}: d = {dt:.3f}, "
              f"Z' = {Zp:.4f} m, hata = {100 * (Zp - Zt) / Zt:.2f} %")
    v, dtt = 1.5, 0.010
    print(f"eş zaman: v*dt/B = {v * dtt / 0.1:.4f}; Z'/Z = 1/(1 - v*dt/B) = {1 / (1 - v * dtt / 0.1):.4f}")
    # Eş zaman formülünü sentetik izdüşümle doğrula
    X0, Zn = 0.3, 2.0
    xL = f * X0 / Zn
    xR = f * (X0 + v * dtt - 0.1) / Zn       # sağ kamera +B'de; nesne dt sonra v*dt ilerlemiş
    Zh = f * 0.1 / (xL - xR)
    print(f"  sentetik: xL = {xL:.3f}, xR = {xR:.3f}, d = {xL - xR:.3f}, Z' = {Zh:.4f} "
          f"(formül {Zn / (1 - v * dtt / 0.1):.4f})")
    tau = e * 0.1 / v
    print(f"tolerans tau = e*B/v = {1000 * tau:.4f} ms; serbest koşan kamerada kabul oranı 2*tau/T = "
          f"{2 * tau / 0.040:.4f}")
    r = np.array([[0.3, -0.4], [0.0, 0.5]])
    print(f"RMS (OpenCV, nokta başına) = {np.sqrt((r**2).sum() / 2):.4f}; "
          f"koordinat başına = {np.sqrt((r**2).sum() / 4):.4f}")
    Q = np.array([[1, 0, 0, -320], [0, 1, 0, -240], [0, 0, 0, 500], [0, 0, 1 / 0.1, 0]], float)
    h4 = Q @ np.array([420, 240, 25, 1.0])
    print(f"Q*[420,240,25,1] = {h4}; /w = {h4[:3] / h4[3]}")
    print(f"SGBM ham 400 -> {400 / 16} px")
    print(f"harita belleği 640x480: 32FC1 iki dizi {640*480*4*2} B; 16SC2+16UC1 {640*480*4 + 640*480*2} B")
    asama = [4.0, 1.0, 12.0, 0.5]
    print(f"aşamalar {asama} ms: toplam {sum(asama)} ms, sıralı FPS {1000 / sum(asama):.2f}, "
          f"hatlı FPS {1000 / max(asama):.2f}")

    # ------------------------------------------------------------------
    baslik("2. Taban çizgisi seçimi (f = 500 px, W = 640, dd = 0.25 px, e = %2)")
    print(" Zmin  Zmax   B_min(m)  B_max(m; D=128)  uygun")
    for zmin, zmax in [(0.5, 3.0), (1.0, 5.0), (2.0, 10.0), (0.3, 1.5)]:
        bmin = zmax * dd / (f * e)
        bmax = 128 * zmin / f
        print(f" {zmin:4.1f} {zmax:5.1f}   {bmin:7.4f}   {bmax:7.4f}          "
              f"{'evet' if bmin <= bmax else 'hayır: D büyüt ya da Zmax/Zmin oranını küçült'}")

    # ------------------------------------------------------------------
    baslik("3. Eş zamanlı yakalama: zaman damgası benzetimi")
    T = 40.0                                   # ms, 25 FPS
    sure_ms = 800_000.0                        # 13,3 dakika: kayma tam iki periyot (2 x 400 s)
    faz, kayma_ppm, titreme = 13.0, 100.0, 0.5
    tL = np.arange(0, sure_ms, T) + rng.normal(0, titreme, int(sure_ms / T))
    tR = faz + np.arange(0, sure_ms, T * (1 + kayma_ppm * 1e-6))
    tR = tR + rng.normal(0, titreme, tR.size)
    j = np.searchsorted(tR, tL)                # en yakın sağ kareyi bul
    j = np.clip(j, 1, tR.size - 1)
    sec = np.where(np.abs(tR[j] - tL) < np.abs(tR[j - 1] - tL), j, j - 1)
    dts = tR[sec] - tL
    print(f"çift sayısı {dts.size}; |dt| en büyük {np.abs(dts).max():.3f} ms "
          f"(sınır T/2 = {T/2} ms + titreme); medyan |dt| {np.median(np.abs(dts)):.3f} ms")
    print(f"denetim |dt| <= T/2 + 4*titreme: {np.abs(dts).max() <= T / 2 + 4 * titreme}")
    tau_ms = 1000 * tau
    kabul = np.abs(dts) <= tau_ms
    print(f"tau = {tau_ms:.3f} ms ile kabul oranı {kabul.mean():.4f} (kuram 2*tau/T = {2 * tau_ms / T:.4f})")
    with open(CIKTI / "0020_zaman_damgalari.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["kare", "t_sol_ms", "t_sag_ms", "dt_ms", "kabul"])
        for i in range(dts.size):
            w.writerow([i, f"{tL[i]:.3f}", f"{tR[sec[i]]:.3f}", f"{dts[i]:.3f}", int(kabul[i])])
    print("ilk 3 kayıt (kare, t_sol, t_sag, dt):")
    for i in range(3):
        print(f"  {i}, {tL[i]:.3f}, {tR[sec[i]]:.3f}, {dts[i]:.3f}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    dak = tL / 60000
    ax[0].plot(dak, dts, ".", ms=1, color="tab:blue")
    ax[0].axhspan(-tau_ms, tau_ms, color="tab:green", alpha=0.3, label=f"|Δt| ≤ τ = {tau_ms:.2f} ms")
    ax[0].set_xlabel("zaman (dakika)")
    ax[0].set_ylabel("Δt = t_sağ − t_sol (ms)")
    ax[0].set_title("Serbest koşan iki kamera: en yakın eşleme")
    ax[0].legend(loc="upper right", fontsize=8)
    dtg = np.linspace(0, 19, 200)
    for vv in (0.5, 1.5, 5.0):
        ax[1].plot(dtg, 100 * (1 / (1 - vv * dtg / 1000 / 0.1) - 1), label=f"v = {vv} m/s")
    ax[1].axhline(2, color="gray", ls="--", lw=1)
    ax[1].set_xlabel("Δt (ms)")
    ax[1].set_ylabel("derinlik hatası (%)")
    ax[1].set_ylim(0, 60)
    ax[1].set_title("B = 0,10 m: hata = vΔt/(B − vΔt)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0020_eszaman.png", dpi=110)
    plt.close(fig)

    # ------------------------------------------------------------------
    baslik("4. Kalibrasyon")
    objp = tahta_noktalari()
    nesne, kL, kR, ciftler = [], [], [], []
    for i in CIFTLER:
        gL, gR = gri_oku(f"left{i:02d}.jpg"), gri_oku(f"right{i:02d}.jpg")
        a, b = kose_bul(gL), kose_bul(gR)
        if a is None or b is None:
            print(f"  çift {i:02d}: köşe bulunamadı, atlandı")
            continue
        nesne.append(objp)
        kL.append(a)
        kR.append(b)
        ciftler.append(i)
    boyut = (gL.shape[1], gL.shape[0])
    N = len(nesne) * objp.shape[0]
    print(f"kullanılan çift: {len(ciftler)} {ciftler}; nokta sayısı kamera başına N = {N}; boyut {boyut}")
    rmsL, K1, D1, rL, tLv = cv2.calibrateCamera(nesne, kL, boyut, None, None)
    rmsR, K2, D2, rR, tRv = cv2.calibrateCamera(nesne, kR, boyut, None, None)

    def elle_rms(kose, rv, tv, K, D):
        top = 0.0
        for o, k, r_, t_ in zip(nesne, kose, rv, tv):
            p, _ = cv2.projectPoints(o, r_, t_, K, D)
            top += float(((p.reshape(-1, 2) - k.reshape(-1, 2)) ** 2).sum())
        return top

    eL, eR = elle_rms(kL, rL, tLv, K1, D1), elle_rms(kR, rR, tRv, K2, D2)
    print(f"RMS sol  = {rmsL:.4f} px; elle sqrt(toplam/N) = {math.sqrt(eL / N):.4f}; "
          f"sqrt(toplam/2N) = {math.sqrt(eL / (2 * N)):.4f}")
    print(f"RMS sağ  = {rmsR:.4f} px; elle sqrt(toplam/N) = {math.sqrt(eR / N):.4f}")
    print(f"denetim |RMS - elle| < 1e-6: {abs(rmsL - math.sqrt(eL / N)) < 1e-6 and abs(rmsR - math.sqrt(eR / N)) < 1e-6}")
    print(f"K_sol:\n{K1}\nD_sol: {D1.ravel()}")
    print(f"K_sağ:\n{K2}\nD_sağ: {D2.ravel()}")
    fs = cv2.FileStorage(str(VERI / "left_intrinsics.yml"), cv2.FILE_STORAGE_READ)
    Kref = fs.getNode("camera_matrix").mat()
    kare_m = fs.getNode("square_size").real()
    fs.release()
    print(f"left_intrinsics.yml fx = {Kref[0, 0]:.2f}, bizim fx = {K1[0, 0]:.2f}; dosyadaki kare boyu {kare_m} m")
    olcut = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-6)
    out = cv2.stereoCalibrateExtended(nesne, kL, kR, K1, D1, K2, D2, boyut, None, None,
                                      flags=cv2.CALIB_FIX_INTRINSIC, criteria=olcut)
    rmsS, _, _, _, _, R, Tv, E, F, rvS, tvS, pve = out
    top = 0.0
    for o, a, b, r_, t_ in zip(nesne, kL, kR, rvS, tvS):
        p1, _ = cv2.projectPoints(o, r_, t_, K1, D1)
        Ri = R @ cv2.Rodrigues(r_)[0]                     # sağ kamera pozu: R*R_i, R*t_i + T
        p2, _ = cv2.projectPoints(o, cv2.Rodrigues(Ri)[0], R @ t_.reshape(3, 1) + Tv, K2, D2)
        top += float(((p1.reshape(-1, 2) - a.reshape(-1, 2)) ** 2).sum()
                     + ((p2.reshape(-1, 2) - b.reshape(-1, 2)) ** 2).sum())
    print(f"RMS stereo (FIX_INTRINSIC) = {rmsS:.4f} px; elle sqrt(toplam/(2N)) = {math.sqrt(top / (2 * N)):.4f}")
    print(f"denetim |RMS - elle| < 1e-6: {abs(rmsS - math.sqrt(top / (2 * N))) < 1e-6}")
    rmsS2 = cv2.stereoCalibrate(nesne, kL, kR, K1.copy(), D1.copy(), K2.copy(), D2.copy(), boyut,
                                flags=cv2.CALIB_USE_INTRINSIC_GUESS, criteria=olcut)[0]
    print(f"RMS stereo (USE_INTRINSIC_GUESS, hepsi birlikte) = {rmsS2:.4f} px")
    print(f"görüntü başına stereo hata (sol, sağ):\n{pve.T}")
    Bk = float(np.linalg.norm(Tv))
    print(f"R (açı {np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])):.3f} derece), T = {Tv.ravel()}")
    print(f"taban çizgisi |T| = {Bk:.4f} kare = {1000 * Bk * kare_m:.2f} mm (kare = {1000*kare_m:.1f} mm varsayımıyla)")
    esik_rms = 0.5
    print(f"eşik RMS < {esik_rms} px: sol {rmsL < esik_rms}, sağ {rmsR < esik_rms}, stereo {rmsS < esik_rms}")
    # E ve F tutarlılığı: x_R^T F x_L = 0 (düzeltmeden önce, bozulması giderilmiş noktada)
    uL = cv2.undistortPoints(np.vstack(kL), K1, D1, P=K1).reshape(-1, 2)
    uR = cv2.undistortPoints(np.vstack(kR), K2, D2, P=K2).reshape(-1, 2)
    lines = (F @ np.c_[uL, np.ones(len(uL))].T).T
    ep = np.abs((lines * np.c_[uR, np.ones(len(uR))]).sum(1)) / np.hypot(lines[:, 0], lines[:, 1])
    print(f"epipolar uzaklık (sağda, px): medyan {np.median(ep):.4f}, en büyük {ep.max():.4f}")

    # ------------------------------------------------------------------
    baslik("5. Düzeltme ve haritalar")
    R1, R2, P1, P2, Qm, roi1, roi2 = cv2.stereoRectify(K1, D1, K2, D2, boyut, R, Tv,
                                                       flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    fr = float(P1[0, 0])
    Br = float(-P2[0, 3] / P2[0, 0])
    print(f"P1:\n{P1}\nP2:\n{P2}\nQ:\n{Qm}")
    print(f"f = {fr:.3f} px, B = -P2[0,3]/f = {Br:.4f} kare, roi1 = {roi1}, roi2 = {roi2}")
    print(f"denetim B = |T|: {abs(Br - Bk) < 1e-6}")
    t_hesap = olc(lambda: (cv2.initUndistortRectifyMap(K1, D1, R1, P1, boyut, cv2.CV_32FC1),
                           cv2.initUndistortRectifyMap(K2, D2, R2, P2, boyut, cv2.CV_32FC1)), 2, 20)
    m1x, m1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, boyut, cv2.CV_16SC2)
    m2x, m2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, boyut, cv2.CV_16SC2)
    f1x, f1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, boyut, cv2.CV_32FC1)
    np.savez(HARITA_DOSYASI, m1x=m1x, m1y=m1y, m2x=m2x, m2y=m2y, f=fr, B=Br,
             boyut=np.array(boyut), Q=Qm, P1=P1, P2=P2)

    def harita_yukle():                              # npz tembel okunur: dört diziyi de oku
        with np.load(HARITA_DOSYASI) as z:
            return [z[k] for k in ("m1x", "m1y", "m2x", "m2y")]

    t_yukle = olc(harita_yukle, 2, 20)
    h = np.load(HARITA_DOSYASI)
    print(f"dosya {HARITA_DOSYASI.name}: {HARITA_DOSYASI.stat().st_size} bayt")
    print(f"harita türleri: m1x {m1x.dtype}{m1x.shape}, m1y {m1y.dtype}{m1y.shape}; "
          f"bellek 16SC2+16UC1 = {m1x.nbytes + m1y.nbytes} B, 32FC1 = {f1x.nbytes + f1y.nbytes} B")
    print(f"iki kameranın haritasını hesaplama (32FC1) medyan {ozet(t_hesap)[0]:.3f} ms; "
          f"dört diziyi (16SC2+16UC1) diskten yükleme medyan {ozet(t_yukle)[0]:.3f} ms")
    gL1, gR1 = gri_oku("left01.jpg"), gri_oku("right01.jpg")
    a = cv2.remap(gL1, m1x, m1y, cv2.INTER_LINEAR)
    b = cv2.remap(gL1, h["m1x"], h["m1y"], cv2.INTER_LINEAR)
    c = cv2.remap(gL1, f1x, f1y, cv2.INTER_LINEAR)
    print(f"denetim kaydedilen ve yüklenen harita aynı sonuç: farklı piksel {int((a != b).sum())}")
    print(f"16SC2 ile 32FC1 remap farkı: en büyük {int(np.abs(a.astype(int) - c).max())} DN")
    t_r16 = olc(lambda: cv2.remap(gL1, m1x, m1y, cv2.INTER_LINEAR), 20, 300)
    t_r32 = olc(lambda: cv2.remap(gL1, f1x, f1y, cv2.INTER_LINEAR), 20, 300)
    print(f"remap tek görüntü: 16SC2 {ozet(t_r16)[0]:.3f} ms, 32FC1 {ozet(t_r32)[0]:.3f} ms (medyan)")
    # Satır hizası: noktalarla ve düzeltilmiş görüntüde yeniden köşe bularak
    dy_once, dy_nokta, dy_goruntu = [], [], []
    duz = {}
    for i, a_, b_ in zip(ciftler, kL, kR):
        dy_once.append((a_[:, 0, 1] - b_[:, 0, 1]))
        pa = cv2.undistortPoints(a_, K1, D1, R=R1, P=P1)
        pb = cv2.undistortPoints(b_, K2, D2, R=R2, P=P2)
        dy_nokta.append(pa[:, 0, 1] - pb[:, 0, 1])
        rl = cv2.remap(gri_oku(f"left{i:02d}.jpg"), m1x, m1y, cv2.INTER_LINEAR)
        rr = cv2.remap(gri_oku(f"right{i:02d}.jpg"), m2x, m2y, cv2.INTER_LINEAR)
        ka, kb = kose_bul(rl), kose_bul(rr)
        if ka is not None and kb is not None:
            dy_goruntu.append(ka[:, 0, 1] - kb[:, 0, 1])
            duz[i] = (rl, rr, ka, kb)
    for ad, v_ in [("düzeltmeden önce", dy_once), ("düzeltme (nokta)", dy_nokta),
                   ("düzeltme (görüntü)", dy_goruntu)]:
        v_ = np.abs(np.concatenate(v_))
        print(f"|dy| {ad:20s}: medyan {np.median(v_):.4f}, p95 {np.percentile(v_, 95):.4f}, "
              f"en büyük {v_.max():.4f} px")
    vg = np.abs(np.concatenate(dy_goruntu))
    print(f"düzeltilmiş görüntüde köşesi bulunan çift: {len(duz)}; "
          f"denetim medyan |dy| < 0.5 px: {np.median(vg) < 0.5}")
    fig, ax = plt.subplots(2, 1, figsize=(10, 7.2))
    for k_, (L_, R_, bas) in enumerate([(gL1, gR1, "Ham çift (left01 / right01)"),
                                        (duz[1][0], duz[1][1], "Düzeltilmiş çift: eş köşe aynı satırda")]):
        ax[k_].imshow(np.hstack([L_, R_]), cmap="gray")
        for yy in range(40, 480, 40):
            ax[k_].axhline(yy, color="lime", lw=0.6)
        ax[k_].set_title(bas)
        ax[k_].axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0020_duzeltme.png", dpi=100)
    plt.close(fig)

    # ------------------------------------------------------------------
    baslik("6. SGBM ile disparite ve derinlik")
    # En büyük disparite: tahtanın en yakın köşesi (düzeltilmiş görüntüdeki köşelerden)
    dmaks = max(float((ka[:, 0, 0] - kb[:, 0, 0]).max()) for (_, _, ka, kb) in duz.values())
    dminn = min(float((ka[:, 0, 0] - kb[:, 0, 0]).min()) for (_, _, ka, kb) in duz.values())
    ND = int(math.ceil((dmaks * 1.1 + 1) / 16) * 16)
    print(f"köşe disparitesi aralığı [{dminn:.2f}, {dmaks:.2f}] px; Z aralığı "
          f"[{fr*Br/dmaks:.2f}, {fr*Br/dminn:.2f}] kare; numDisparities = {ND} (%10 pay, 16'nın katı)")
    sgbm = sgbm_kur(ND)
    rl, rr = duz[1][0], duz[1][1]
    disp16 = sgbm.compute(rl, rr)
    print(f"çıktı türü {disp16.dtype}, en küçük {disp16.min()} (geçersiz = (minDisparity-1)*16 = -16), "
          f"en büyük {disp16.max()} -> {disp16.max() / 16:.3f} px")
    Zs, gec = derinlik(disp16, fr, Br)
    xyz = cv2.reprojectImageTo3D(disp16.astype(np.float32) / 16.0, Qm)
    fark = np.nanmax(np.abs(xyz[..., 2][gec] - Zs[gec]) / Zs[gec])
    print(f"reprojectImageTo3D Z ile fB/d en büyük göreli fark: {fark:.2e} (eşik 1e-5: {fark < 1e-5})")
    x0, y0, w0, h0 = roi1
    bolge = np.zeros_like(gec)
    bolge[y0:y0 + h0, max(x0, ND):x0 + w0] = True    # geçerli ROI ve arama bandının sağı
    print(f"geçersiz disparite oranı: bütün görüntü {1 - gec.mean():.4f}; "
          f"ROI ve x >= numDisparities bölgesi {1 - gec[bolge].mean():.4f}; "
          f"sol bant genişliği {ND} px = W'nin {ND / boyut[0]:.4f}'i")

    # ------------------------------------------------------------------
    baslik("7. Bilinen uzaklıkta derinlik doğrulaması (birim: kare)")
    Kr = P1[:3, :3]
    hata_sgbm, hata_kose, aralik, satir = [], [], [], []
    gecersiz_cift = []
    for i, (rl_, rr_, ka, kb) in duz.items():
        ok, rv, tv = cv2.solvePnP(objp, ka, Kr, None)
        Rb = cv2.Rodrigues(rv)[0]
        Zref = (objp @ Rb.T + tv.ravel())[:, 2]            # her köşenin bilinen derinliği
        dk = ka[:, 0, 0] - kb[:, 0, 0]                     # köşelerin alt piksel disparitesi
        Zk = fr * Br / dk
        d16 = sgbm.compute(rl_, rr_)
        Zg, gg = derinlik(d16, fr, Br)
        u = np.rint(ka[:, 0, 0]).astype(int)
        v = np.rint(ka[:, 0, 1]).astype(int)
        Zsg = Zg[v, u]
        gecerli = gg[v, u]
        gecersiz_cift.append(1 - gecerli.mean())
        hs = 100 * (Zsg[gecerli] - Zref[gecerli]) / Zref[gecerli]
        hk = 100 * (Zk - Zref) / Zref
        hata_sgbm.append(hs)
        hata_kose.append(hk)
        # köşeden 3B nokta, komşu köşe uzaklığı: 1 kare olmalı
        X = np.c_[(ka[:, 0, 0] - P1[0, 2]) * Zk / fr, (ka[:, 0, 1] - P1[1, 2]) * Zk / fr, Zk]
        G = X.reshape(TAHTA[1], TAHTA[0], 3)
        aralik.append(np.r_[np.linalg.norm(np.diff(G, axis=1), axis=2).ravel(),
                            np.linalg.norm(np.diff(G, axis=0), axis=2).ravel()])
        satir.append((i, float(np.median(Zref)), float(np.median(np.abs(hk))),
                      float(np.median(np.abs(hs))) if hs.size else float("nan"), 1 - gecerli.mean()))
    print(" çift  Z_ref medyan  |hata| köşe %  |hata| SGBM %  köşede geçersiz")
    for s in satir:
        print(f"  {s[0]:02d}    {s[1]:7.3f}      {s[2]:7.3f}        {s[3]:7.3f}        {s[4]:.3f}")
    HS, HK, AR = np.concatenate(hata_sgbm), np.concatenate(hata_kose), np.concatenate(aralik)
    print(f"SGBM derinliği: {HS.size} köşe; hata medyan {np.median(HS):.3f} %, |hata| medyan "
          f"{np.median(np.abs(HS)):.3f} %, |hata| p95 {np.percentile(np.abs(HS), 95):.3f} %")
    print(f"aykırı köşe (|hata| > 5 %): SGBM {int((np.abs(HS) > 5).sum())}, en büyük |hata| {np.abs(HS).max():.1f} %; "
          f"köşe disparitesi {int((np.abs(HK) > 5).sum())}")
    print(f"köşe disparitesi: |hata| medyan {np.median(np.abs(HK)):.3f} %, p95 {np.percentile(np.abs(HK), 95):.3f} %")
    print(f"köşede geçersiz SGBM oranı: {np.mean(gecersiz_cift):.4f}")
    print(f"komşu köşe uzaklığı (1 kare olmalı): ortalama {AR.mean():.4f}, std {AR.std():.4f}")
    esik_h = 2.0
    print(f"eşik |hata| medyan < {esik_h} %: SGBM {np.median(np.abs(HS)) < esik_h}, "
          f"köşe {np.median(np.abs(HK)) < esik_h}")
    print(f"mm ile (kare = {1000*kare_m:.0f} mm varsayımı): çift 01 Z_ref medyan "
          f"{satir[0][1] * kare_m * 1000:.0f} mm")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    ax[0].imshow(rl, cmap="gray")
    ax[0].set_title("Düzeltilmiş sol (left01)")
    ax[0].axis("off")
    dg = np.where(gec, disp16 / 16.0, np.nan)
    im = ax[1].imshow(dg, cmap="turbo")
    ax[1].set_title(f"SGBM disparite (px), D = {ND}")
    ax[1].axis("off")
    fig.colorbar(im, ax=ax[1], fraction=0.035)
    kutu = np.linspace(-1.5, 1.5, 61)
    ax[2].hist(np.clip(HS, -1.5, 1.5), bins=kutu, color="tab:blue", alpha=0.6, label="SGBM, köşe pikselinde")
    ax[2].hist(np.clip(HK, -1.5, 1.5), bins=kutu, color="tab:orange", alpha=0.6, label="alt piksel köşe disparitesi")
    ax[2].text(0.98, 0.60, f"|hata| > 5 %:\n{int((np.abs(HS) > 5).sum())} SGBM köşesi\n(uçta toplandı)",
               transform=ax[2].transAxes, va="top", ha="right", fontsize=8)
    ax[2].set_xlabel("derinlik hatası (%), ±1,5 dışı uçta")
    ax[2].set_ylabel("köşe sayısı")
    ax[2].set_title("Bilinen derinliğe göre hata")
    ax[2].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0020_disparite_derinlik.png", dpi=105)
    plt.close(fig)

    # ------------------------------------------------------------------
    baslik("8. Uçtan uca FPS ve aşama süreleri (kayıtlı kareler, 640x480)")
    sgbm = sgbm_kur(ND)
    dL = np.empty((boyut[1], boyut[0]), np.uint8)
    dR = np.empty_like(dL)
    yol = [(str(VERI / f"left{i:02d}.jpg"), str(VERI / f"right{i:02d}.jpg")) for i in ciftler]
    kayit = {"yakalama": [], "düzeltme": [], "eşleme": [], "derinlik": [], "toplam": []}
    for n in range(5 + 130):                              # 5 ısınma + 130 kare (13 çift x 10 tur)
        a_, b_ = yol[n % len(yol)]
        t0 = time.perf_counter_ns()
        L_ = cv2.imread(a_, cv2.IMREAD_GRAYSCALE)          # yakalama yerine: diskten oku ve çöz
        R_ = cv2.imread(b_, cv2.IMREAD_GRAYSCALE)
        t1 = time.perf_counter_ns()
        cv2.remap(L_, m1x, m1y, cv2.INTER_LINEAR, dst=dL)
        cv2.remap(R_, m2x, m2y, cv2.INTER_LINEAR, dst=dR)
        t2 = time.perf_counter_ns()
        d16 = sgbm.compute(dL, dR)
        t3 = time.perf_counter_ns()
        Zz, _ = derinlik(d16, fr, Br)
        t4 = time.perf_counter_ns()
        if n >= 5:
            for k_, (u_, w_) in zip(kayit, [(t0, t1), (t1, t2), (t2, t3), (t3, t4), (t0, t4)]):
                kayit[k_].append((w_ - u_) / 1e6)
    print(" aşama       medyan ms   p95 ms")
    med = {}
    for k_, t_ in kayit.items():
        m_, p_ = ozet(np.array(t_))
        med[k_] = m_
        print(f" {k_:10s}  {m_:8.3f}   {p_:8.3f}")
    print(f"aşama medyanları toplamı {sum(med[k] for k in list(med)[:4]):.3f} ms; toplam medyanı {med['toplam']:.3f} ms")
    print(f"sıralı FPS = 1000/toplam = {1000 / med['toplam']:.1f}; hatlı (aşama başına iş parçacığı) "
          f"üst sınır = 1000/en uzun aşama = {1000 / max(med[k] for k in list(med)[:4]):.1f}")
    print(f"canlı kamera 25 FPS (40 ms) bütçesi: {'sığar' if med['toplam'] < 40 else 'sığmaz'}")

    # ------------------------------------------------------------------
    baslik("9. Çözünürlük ve disparite aralığının etkisi (aloe, SGBM 3WAY, blok 5)")
    aL, aR = gri_oku("aloeL.jpg"), gri_oku("aloeR.jpg")
    tablo = []
    for olcek in (1.0, 0.5, 0.25):
        if olcek == 1.0:
            L_, R_ = aL, aR
        else:
            L_ = cv2.resize(aL, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
            R_ = cv2.resize(aR, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
        hh, ww = L_.shape
        for D in (64, 128, 256):
            s_ = sgbm_kur(D)
            t_ = olc(lambda: s_.compute(L_, R_), 1, 7 if olcek == 1.0 else 15)
            d16 = s_.compute(L_, R_)
            gec_ = d16 > 0
            gecersiz_tum = 1 - gec_.mean()
            gecersiz_sag = 1 - gec_[:, D:].mean() if D < ww else float("nan")
            m_, p_ = ozet(t_)
            tablo.append((ww, hh, D, m_, p_, 1000 / m_, gecersiz_tum, gecersiz_sag, ww * hh * D))
            if olcek == 0.5 and D == 128:
                aloe_gorsel = (L_, d16, D)
    print("   W x H      D   medyan ms   p95 ms    FPS   geçersiz(tüm)  geçersiz(x>=D)")
    for r_ in tablo:
        print(f" {r_[0]:4d}x{r_[1]:<4d}  {r_[2]:4d}  {r_[3]:9.2f}  {r_[4]:7.2f}  {r_[5]:6.1f}     "
              f"{r_[6]:.4f}         {r_[7]:.4f}")
    tt = np.array([r_[3] for r_ in tablo])
    for ad_, x_ in [("W*H*D", [r_[8] for r_ in tablo]),
                    ("H*(W-D)*D", [r_[1] * max(r_[0] - r_[2], 0) * r_[2] for r_ in tablo])]:
        x_ = np.array(x_, float)
        A = np.c_[np.ones_like(x_), x_]
        katsayi, *_ = np.linalg.lstsq(A, tt, rcond=None)
        tahmin = A @ katsayi
        R2 = 1 - ((tt - tahmin) ** 2).sum() / ((tt - tt.mean()) ** 2).sum()
        print(f"model t = a + b*{ad_}: a = {katsayi[0]:.3f} ms, b = {katsayi[1] * 1e9:.3f} ms/Gpx-disp; "
              f"R^2 = {R2:.4f} (eşik 0.9: {R2 > 0.9})")
    md = ["| Çözünürlük | D | medyan ms | p95 ms | FPS | geçersiz (x ≥ D) |",
          "|---|---|---|---|---|---|"]
    for r_ in tablo:
        md.append(f"| {r_[0]}×{r_[1]} | {r_[2]} | {r_[3]:.1f} | {r_[4]:.1f} | {r_[5]:.1f} | {100 * r_[7]:.1f} % |")
    md += ["", f"Kalibrasyon RMS: sol {rmsL:.3f} px, sağ {rmsR:.3f} px, stereo {rmsS:.3f} px "
           f"({len(ciftler)} çift, 9×6 tahta).",
           f"640×480 uçtan uca: {med['toplam']:.1f} ms ({1000 / med['toplam']:.1f} FPS); "
           f"yakalama {med['yakalama']:.1f}, düzeltme {med['düzeltme']:.2f}, eşleme {med['eşleme']:.1f}, "
           f"derinlik {med['derinlik']:.2f} ms.",
           f"Bilinen derinlikte SGBM |hata| medyan {np.median(np.abs(HS)):.2f} %, "
           f"p95 {np.percentile(np.abs(HS), 95):.2f} %."]
    (CIKTI / "0020_olcum_tablosu.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("README tablosu: 0020_olcum_tablosu.md")
    print("\n".join(md[:3]) + "\n...")
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
    ad = ["yakalama", "düzeltme", "eşleme", "derinlik"]
    ax[0].barh(ad[::-1], [med[k] for k in ad[::-1]], color=["tab:gray", "tab:green", "tab:orange", "tab:blue"])
    ax[0].set_xlabel("medyan ms / kare")
    ax[0].set_title(f"640×480 aşamalar: toplam {med['toplam']:.1f} ms")
    for D, renk in zip((64, 128, 256), ("tab:blue", "tab:orange", "tab:red")):
        sat = [r_ for r_ in tablo if r_[2] == D]
        ax[1].plot([r_[0] * r_[1] / 1e6 for r_ in sat], [r_[5] for r_ in sat], "o-", color=renk, label=f"D = {D}")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("megapiksel")
    ax[1].set_ylabel("FPS (yalnız SGBM)")
    ax[1].set_title("Çözünürlük ve D'nin etkisi (aloe)")
    ax[1].legend(fontsize=8)
    L_, d16, D = aloe_gorsel
    im = ax[2].imshow(np.where(d16 > 0, d16 / 16.0, np.nan), cmap="turbo")
    ax[2].set_title(f"aloe {L_.shape[1]}×{L_.shape[0]}, D = {D}")
    ax[2].axis("off")
    fig.colorbar(im, ax=ax[2], fraction=0.04)
    fig.tight_layout()
    fig.savefig(CIKTI / "0020_fps_tablosu.png", dpi=105)
    plt.close(fig)

    # ------------------------------------------------------------------
    baslik("10. Canlı derinlik betiği: kuru deneme")
    print("bu makinede kamera yok; canli_derinlik() kamera yerine left%02d.jpg / right%02d.jpg "
          "görüntü dizisiyle (VideoCapture) çalıştırıldı")
    sat = canli_derinlik(str(VERI / "left%02d.jpg"), str(VERI / "right%02d.jpg"), HARITA_DOSYASI,
                         CIKTI / "0020_canli_kayit.csv", goster=False, num_disp=ND)
    print(f"okunan çift {len(sat)} (dizi left10'da kesilir); CSV: 0020_canli_kayit.csv")
    print("kare  dt_ms  kabul  yakalama  düzeltme  eşleme  derinlik  toplam  geçersiz")
    for s in sat[:3]:
        print(f"  {s[0]}   {s[3]}  {s[4]}     {s[5]}   {s[6]}    {s[7]}  {s[8]}   {s[11]}  {s[9]}")
    print("PNG: 0020_eszaman.png, 0020_duzeltme.png, 0020_disparite_derinlik.png, 0020_fps_tablosu.png")


if __name__ == "__main__":
    if "--canli" in sys.argv:                 # gerçek kamera çifti: python 0020_... --canli 0 1
        a = sys.argv[sys.argv.index("--canli") + 1:]
        kaynak = [int(x) if x.isdigit() else x for x in a[:2]] if len(a) >= 2 else [0, 1]
        canli_derinlik(kaynak[0], kaynak[1], HARITA_DOSYASI, CIKTI / "0020_canli_kayit.csv")
    else:
        main()
```

**Çıktı** (bu makinede tek çalıştırma; süreler her çalıştırmada biraz değişir):

```
Python 3.12.10, NumPy 2.5.5, OpenCV 5.1.0, OpenCV iş parçacığı 16

== 1. Elle örnek ==
d = fB/Z = 500.0*0.1/2.0 = 25.000 px
dZ ~ Z^2*dd/(fB) = 0.0200 m (1.00 %); tam: fB/(d-0.25) = 2.0202, fB/(d+0.25) = 1.9802
B_min = Zmax*dd/(f*e) = 0.0750 m; B_max = 128*Zmin/f = 0.1280 m
B = 0.10: d aralığı [16.667, 100.000] px; numDisparities = 112; Zmin'de ortak görüş (W-d)/W = 0.8438
sapma 0.1 derece: f*delta = 0.8727 px; Z = 3.0: d = 16.667, Z' = 2.8507 m, hata = -4.98 %
sapma 0.1 derece: f*delta = 0.8727 px; Z = 0.5: d = 100.000, Z' = 0.4957 m, hata = -0.87 %
eş zaman: v*dt/B = 0.1500; Z'/Z = 1/(1 - v*dt/B) = 1.1765
  sentetik: xL = 75.000, xR = 53.750, d = 21.250, Z' = 2.3529 (formül 2.3529)
tolerans tau = e*B/v = 1.3333 ms; serbest koşan kamerada kabul oranı 2*tau/T = 0.0667
RMS (OpenCV, nokta başına) = 0.5000; koordinat başına = 0.3536
Q*[420,240,25,1] = [100.   0. 500. 250.]; /w = [0.4 0.  2. ]
SGBM ham 400 -> 25.0 px
harita belleği 640x480: 32FC1 iki dizi 2457600 B; 16SC2+16UC1 1843200 B
aşamalar [4.0, 1.0, 12.0, 0.5] ms: toplam 17.5 ms, sıralı FPS 57.14, hatlı FPS 83.33

== 2. Taban çizgisi seçimi (f = 500 px, W = 640, dd = 0.25 px, e = %2) ==
 Zmin  Zmax   B_min(m)  B_max(m; D=128)  uygun
  0.5   3.0    0.0750    0.1280          evet
  1.0   5.0    0.1250    0.2560          evet
  2.0  10.0    0.2500    0.5120          evet
  0.3   1.5    0.0375    0.0768          evet

== 3. Eş zamanlı yakalama: zaman damgası benzetimi ==
çift sayısı 20000; |dt| en büyük 20.668 ms (sınır T/2 = 20.0 ms + titreme); medyan |dt| 10.021 ms
denetim |dt| <= T/2 + 4*titreme: True
tau = 1.333 ms ile kabul oranı 0.0654 (kuram 2*tau/T = 0.0667)
ilk 3 kayıt (kare, t_sol, t_sag, dt):
  0, 0.063, 13.162, 13.099
  1, 39.934, 53.567, 13.633
  2, 80.320, 93.077, 12.756

== 4. Kalibrasyon ==
kullanılan çift: 13 [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]; nokta sayısı kamera başına N = 702; boyut (640, 480)
RMS sol  = 0.4080 px; elle sqrt(toplam/N) = 0.4080; sqrt(toplam/2N) = 0.2885
RMS sağ  = 0.4578 px; elle sqrt(toplam/N) = 0.4578
denetim |RMS - elle| < 1e-6: True
K_sol:
[[536.0654   0.     342.3704]
 [  0.     536.0082 235.5324]
 [  0.       0.       1.    ]]
D_sol: [-0.2651 -0.0466  0.0018 -0.0003  0.2522]
K_sağ:
[[542.3411   0.     328.3264]
 [  0.     541.602  246.9551]
 [  0.       0.       1.    ]]
D_sağ: [-0.2806  0.1044 -0.0006  0.0013 -0.0238]
left_intrinsics.yml fx = 535.92, bizim fx = 536.07; dosyadaki kare boyu 0.02500000037252903 m
RMS stereo (FIX_INTRINSIC) = 0.4470 px; elle sqrt(toplam/(2N)) = 0.4470
denetim |RMS - elle| < 1e-6: True
RMS stereo (USE_INTRINSIC_GUESS, hepsi birlikte) = 0.4439 px
görüntü başına stereo hata (sol, sağ):
[[0.2172 1.2276 0.2025 0.2026 0.204  0.223  0.2543 0.3026 0.3049 0.178
  0.2134 0.4651 0.1838]
 [0.4594 1.2126 0.2163 0.2344 0.6451 0.2456 0.302  0.264  0.2342 0.17
  0.2363 0.551  0.1624]]
R (açı 0.311 derece), T = [-3.3442  0.0417  0.0528]
taban çizgisi |T| = 3.3449 kare = 83.62 mm (kare = 25.0 mm varsayımıyla)
eşik RMS < 0.5 px: sol True, sağ True, stereo True
epipolar uzaklık (sağda, px): medyan 0.1027, en büyük 3.7433

== 5. Düzeltme ve haritalar ==
P1:
[[520.7765   0.     350.5769   0.    ]
 [  0.     520.7765 243.0563   0.    ]
 [  0.       0.       1.       0.    ]]
P2:
[[  520.7765     0.       350.5769 -1741.9395]
 [    0.       520.7765   243.0563     0.    ]
 [    0.         0.         1.         0.    ]]
Q:
[[   1.        0.        0.     -350.5769]
 [   0.        1.        0.     -243.0563]
 [   0.        0.        0.      520.7765]
 [   0.        0.        0.299    -0.    ]]
f = 520.776 px, B = -P2[0,3]/f = 3.3449 kare, roi1 = (0, 0, 640, 480), roi2 = (0, 0, 640, 479)
denetim B = |T|: True
dosya 0020_duzeltme_haritalari.npz: 3689142 bayt
harita türleri: m1x int16(480, 640, 2), m1y uint16(480, 640); bellek 16SC2+16UC1 = 1843200 B, 32FC1 = 2457600 B
iki kameranın haritasını hesaplama (32FC1) medyan 0.862 ms; dört diziyi (16SC2+16UC1) diskten yükleme medyan 3.264 ms
denetim kaydedilen ve yüklenen harita aynı sonuç: farklı piksel 0
16SC2 ile 32FC1 remap farkı: en büyük 3 DN
remap tek görüntü: 16SC2 0.185 ms, 32FC1 0.075 ms (medyan)
|dy| düzeltmeden önce    : medyan 12.7824, p95 17.2601, en büyük 22.9760 px
|dy| düzeltme (nokta)    : medyan 0.0990, p95 0.3522, en büyük 3.6253 px
|dy| düzeltme (görüntü)  : medyan 0.0878, p95 0.3463, en büyük 1.6679 px
düzeltilmiş görüntüde köşesi bulunan çift: 13; denetim medyan |dy| < 0.5 px: True

== 6. SGBM ile disparite ve derinlik ==
köşe disparitesi aralığı [101.07, 203.19] px; Z aralığı [8.57, 17.23] kare; numDisparities = 240 (%10 pay, 16'nın katı)
çıktı türü int16, en küçük -16 (geçersiz = (minDisparity-1)*16 = -16), en büyük 3824 -> 239.000 px
reprojectImageTo3D Z ile fB/d en büyük göreli fark: 1.19e-07 (eşik 1e-5: True)
geçersiz disparite oranı: bütün görüntü 0.5626; ROI ve x >= numDisparities bölgesi 0.3002; sol bant genişliği 240 px = W'nin 0.3750'i

== 7. Bilinen uzaklıkta derinlik doğrulaması (birim: kare) ==
 çift  Z_ref medyan  |hata| köşe %  |hata| SGBM %  köşede geçersiz
  01     15.342        0.144          0.173        0.056
  02     11.354        0.110          0.150        0.093
  03     11.248        0.075          0.147        0.148
  04     12.013        0.102          0.148        0.278
  05     10.935        0.137          0.137        0.056
  06     14.927        0.130          0.188        0.000
  07     16.171        0.106          0.099        0.407
  08     12.076        0.217          0.159        0.130
  09     13.241        0.067          0.094        0.167
  11     12.549        0.105          0.210        0.074
  12     11.583        0.103          0.134        0.241
  13     13.928        0.060          0.167        0.056
  14     12.459        0.106          0.211        0.111
SGBM derinliği: 604 köşe; hata medyan -0.060 %, |hata| medyan 0.149 %, |hata| p95 0.539 %
aykırı köşe (|hata| > 5 %): SGBM 13, en büyük |hata| 1242.1 %; köşe disparitesi 0
köşe disparitesi: |hata| medyan 0.103 %, p95 0.371 %
köşede geçersiz SGBM oranı: 0.1396
komşu köşe uzaklığı (1 kare olmalı): ortalama 1.0012, std 0.0123
eşik |hata| medyan < 2.0 %: SGBM True, köşe True
mm ile (kare = 25 mm varsayımı): çift 01 Z_ref medyan 384 mm

== 8. Uçtan uca FPS ve aşama süreleri (kayıtlı kareler, 640x480) ==
 aşama       medyan ms   p95 ms
 yakalama       1.315      1.885
 düzeltme       0.578      1.533
 eşleme        20.695     25.119
 derinlik       1.375      2.195
 toplam        24.401     29.987
aşama medyanları toplamı 23.963 ms; toplam medyanı 24.401 ms
sıralı FPS = 1000/toplam = 41.0; hatlı (aşama başına iş parçacığı) üst sınır = 1000/en uzun aşama = 48.3
canlı kamera 25 FPS (40 ms) bütçesi: sığar

== 9. Çözünürlük ve disparite aralığının etkisi (aloe, SGBM 3WAY, blok 5) ==
   W x H      D   medyan ms   p95 ms    FPS   geçersiz(tüm)  geçersiz(x>=D)
 1282x1110    64      60.72    75.35    16.5     0.3746         0.3417
 1282x1110   128      87.53    98.20    11.4     0.2129         0.1256
 1282x1110   256     134.48   148.59     7.4     0.3011         0.1267
  641x555     64      13.62    18.47    73.4     0.2023         0.1138
  641x555    128      21.12    29.80    47.4     0.2944         0.1184
  641x555    256      24.98    26.85    40.0     0.4744         0.1250
  320x278     64       3.39     4.48   295.1     0.2888         0.1110
  320x278    128       3.86     4.92   258.9     0.4661         0.1101
  320x278    256       2.62     3.38   382.1     0.8158         0.0791
model t = a + b*W*H*D: a = 3.511 ms, b = 383.278 ms/Gpx-disp; R^2 = 0.9368 (eşik 0.9: True)
model t = a + b*H*(W-D)*D: a = 4.066 ms, b = 471.481 ms/Gpx-disp; R^2 = 0.9766 (eşik 0.9: True)
README tablosu: 0020_olcum_tablosu.md
| Çözünürlük | D | medyan ms | p95 ms | FPS | geçersiz (x ≥ D) |
|---|---|---|---|---|---|
| 1282×1110 | 64 | 60.7 | 75.3 | 16.5 | 34.2 % |
...

== 10. Canlı derinlik betiği: kuru deneme ==
bu makinede kamera yok; canli_derinlik() kamera yerine left%02d.jpg / right%02d.jpg görüntü dizisiyle (VideoCapture) çalıştırıldı
okunan çift 9 (dizi left10'da kesilir); CSV: 0020_canli_kayit.csv
kare  dt_ms  kabul  yakalama  düzeltme  eşleme  derinlik  toplam  geçersiz
  0   0.445  1     23.065   0.541    18.701  1.760   44.068  0.5628
  1   0.396  1     2.043   0.871    21.522  1.568   26.004  0.6179
  2   0.411  1     1.990   1.962    20.885  1.626   26.464  0.6059
PNG: 0020_eszaman.png, 0020_duzeltme.png, 0020_disparite_derinlik.png, 0020_fps_tablosu.png
```

**Doğrulama özeti.**

- **1. bölüm:** elle örneğin bütün sayıları: 25 px, 0,02 m, 0,075 ve 0,128 m, 112, 0,8438, −%4,98 ve −%0,87, 1,1765, sentetik *Z*′ = 2,3529 formülle aynı, 1,333 ms ve 0,0667, RMS 0,5 ve 0,3536, *Q* ile (0,4; 0; 2,0).
- **3. bölüm:** en büyük |Δ*t*| 20,668 ms; eşik *T*/2 + 4*σ*ⱼ = 22 ms (*σ*ⱼ = 0,5 ms titreme): geçti. Kabul oranı 0,0654; kuram 0,0667.
- **4. bölüm:** RMS sol 0,4080, sağ 0,4578, stereo 0,4470 px; elle hesap üçünde de 10⁻⁶ içinde aynı. Bölen tek kamerada *N*, stereoda 2*N*. Eşik 0,5 px: üçü de geçti.
- **5. bölüm:** *B* = −*P*₂[0, 3]/*f* = |*T*| = 3,3449 kare; kaydedilen ve yüklenen harita 0 farklı piksel; satır hizası |Δ*y*| medyanı 12,78 px'ten 0,0878 px'e indi (eşik 0,5 px: geçti).
- **6. bölüm:** `reprojectImageTo3D` ile *fB*/*d* farkı 1,19·10⁻⁷ (eşik 10⁻⁵).
- **7. bölüm:** SGBM |*h*| medyanı %0,149, köşe disparitesi %0,103 (eşik %2: geçti); komşu köşe uzaklığı 1,0012 kare.
- **9. bölüm:** *H*(*W* − *D*)*D* modeli *R*² = 0,9766 (eşik 0,9: geçti).
- **10. bölüm:** canlı betik görüntü dizisinde hatasız 9 kare işledi ve CSV yazdı.

#### Proje raporu: üç ölçülen çıktı

![Tablo](gorsel/k7-tab-01.png)

**Okuma.** Hattın darboğazı eşlemedir: sürenin %85'i. Satranç tahtası çok yakındır (*Z* ≈ 8,6-17,2 kare, yani 21-43 cm); disparite 101-203 px'tir ve *D* = 240 gerekir. Bu büyük *D* hem süreyi hem sol bandı (%37,5) büyütür. Bölüm 3'ün kuralı *d*₀ = ⌊*fB*/*Z*ₘₐₓ⌋ = ⌊101,07⌋ = 101 verir; 5 px pay bırakılıp *d*₀ = 96 seçildi. O zaman *D* = 16⌈(203,2 − 96 + 1)/16⌉ = 112. Bu seçim daha iyidir (Alıştırma 1). Derinlik aşaması (1,38 ms) düzeltmeden (0,58 ms) uzundur: maskeli indeksleme ve `float32` dönüşümü yavaştır (Alıştırma 3).

![Serbest koşan iki kameranın zaman farkı ve zaman farkına göre derinlik hatası](gorsel/k7-sek-04.png)

*Şekil 4. Solda 800 s'lik benzetim: 100 ppm saat kayması evreyi 400 s'de bir tam tur kaydırır; Δ*t* ±20 ms aralığını tarar. Yeşil şerit |Δ*t*| ≤ *τ* = 1,33 ms'dir; çiftlerin yalnız %6,5'i içine düşer. Sağda *B* = 0,10 m için derinlik hatası *v*Δ*t*/(*B* − *v*Δ*t*); kesikli çizgi %2.*

![Ham ve düzeltilmiş stereo çift, yatay çizgilerle](gorsel/k7-sek-05.png)

*Şekil 5. Üstte ham çift: aynı köşe iki görüntüde farklı satırdadır (medyan 12,8 px). Altta düzeltilmiş çift: yatay çizgi bir görüntüdeki köşeden geçiyorsa diğerindeki eşinden de geçer (medyan 0,09 px). Düzeltme kenarlarda görüntüyü büker; `alpha=0` siyah kenarı kırpar.*

![Düzeltilmiş sol görüntü, SGBM disparitesi ve bilinen derinliğe göre hata histogramı](gorsel/k7-sek-06.png)

*Şekil 6. Ortada SGBM disparitesi (beyaz: geçersiz). Soldaki 240 px'lik bant aranamaz. Tahta yeşil (yaklaşık 110-130 px). Tahtanın altındaki gövde açık mavi (yaklaşık 95 px); sağ kenardaki uzak arka plan koyu lacivert (yaklaşık 30 px). Tahtanın satırlarında beyaz şeritler var: tekrarlı desende benzersizlik denetimi pikselleri eler. Sağda köşelerdeki yüzde hata: çoğu ±0,5 içinde; ±1,5 dışındaki değerler uca toplandı (13 SGBM köşesi |*h*| > 5; sağdaki yazı).*

![Aşama süreleri, çözünürlük ve D'ye göre FPS, aloe disparitesi](gorsel/k7-sek-07.png)

*Şekil 7. Solda 640×480 hattın aşama medyanları: eşleme baskındır. Ortada aloe çiftinde yalnız SGBM'in FPS'i, log-log eksende. Çözünürlük arttıkça FPS düşer; *D* büyüdükçe de düşer. En küçük çözünürlükte *D* = 256 eğrisinin yükselmesi *W* − *D*'nin küçülmesinden gelir (Bölüm 11). Sağda 641×555, *D* = 128 disparitesi.*

#### README taslağı

Kodun yazdığı tablo README'ye bu iskeletle girer. Köşeli ayraçlı yerleri kendi düzeneğinle doldur.

```
## Stereo derinlik — ölçümler

**Kurulum.** [kamera modeli] × 2, 640×480, B = [mm], rijit alüminyum çubuk.
Eş zaman: [donanım tetik / yazılım grab-retrieve], kabul |Δt| ≤ [τ] ms.
SGBM: minDisparity [d0], numDisparities [D], blockSize 5, MODE_SGBM_3WAY.
Ölçüm: OpenCV [sürüm], [işlemci], 16 iş parçacığı; 5 ısınma, 130 kare, medyan ve p95.

**1. Kalibrasyon RMS (px):** sol [..], sağ [..], stereo [..] ([n] çift, 9×6 tahta).
**2. Aşamalar (ms, medyan / p95):** yakalama [..], düzeltme [..], eşleme [..], derinlik [..];
uçtan uca [..] ms = [..] FPS.
**3. Geçersiz disparite:** [..] % (ROI ∩ x ≥ D). Bilinen uzaklık [..] m'de hata [..] %.

| Çözünürlük | D | medyan ms | p95 ms | FPS | geçersiz (x ≥ D) |
|---|---|---|---|---|---|
| ... (cikti/0020_olcum_tablosu.md) |

**Sınırlar.** [denenmeyenler, varsayımlar]
```

### Sık yapılan hatalar

**Hata 1: RMS'yi koordinat başına sanmak.** Belirti: iki rapor aynı kalibrasyon için 0,41 ve 0,29 px yazar; ya da tek kamera ve stereo RMS'si karşılaştırılırken yanlış sonuç çıkar. Neden: OpenCV tek kamerada √(*E*/*N*) (nokta başına), bazı araçlar √(*E*/(2*N*)) (koordinat başına) raporlar; oran √2. Stereoda bölen 2*N*'dir ama burada iki kameranın noktasıdır (Bölüm 6). Düzeltme: tanımı raporda yaz; kendi kodunla bir kez elle hesaplayıp OpenCV ile karşılaştır (kod 4. bölüm).

**Hata 2: Kameralar eş zamanlı sanılır.** Belirti: duran nesnede derinlik doğru; yürüyen insanda derinlik karede kareye %10-20 sıçrar. Neden: serbest koşan kameralarda Δ*t* ±*T*/2'ye kadar çıkar; hata *v*Δ*t*/*B* (Bölüm 5). Düzeltme: donanım tetikleme; yoksa art arda `grab()`, zaman damgası kaydı ve |Δ*t*| ≤ *eB*/*v* kabul eşiği. Zaman farkını ölçmeden derinlik sıçramasını eşleyiciye yükleme.

**Hata 3: minDisparity > 0 iken geçerliliği d > 0 ile denetlemek.** Belirti: geçersiz oran 0 çıkar; derinlik haritasında sahte bir "duvar" belirir. Neden: geçersiz kod (*d*₀ − 1)·16'dır. *d*₀ = 96 ise geçersiz piksel ham 1520 değerini alır; *d* > 0 denetimini geçer ve *Z* = *fB*/95 gibi bir derinlik üretir. Bu derste denendi: *d*₀ = 96, *D* = 112 ile *d* > 0 maskesi geçersiz oranı 0,0 verdi; doğru maske (ham ≥ 16*d*₀) 0,5883. Düzeltme: maske hep ham ≥ 16 *d*₀ olsun.

**Hata 4: Dispariteyi 16'ya bölmeyi unutmak.** Belirti: derinlik 16 kat küçük çıkar; 2 m'deki duvar 12,5 cm görünür. Neden: SGBM çıktısı `int16` ve 16 katlıdır. Düzeltme: `d = disp.astype(np.float32) / 16`; `reprojectImageTo3D`'ye de bölünmüş disparite ver.

**Hata 5: numDisparities'i ölçmeden seçmek.** Belirti: yakın nesne geçersiz ya da yanlış (çok uzak) çıkar; ya da hat gereksiz yavaştır. Neden: *d*ₘₐₓ > *d*₀ + *D* − 1 ise doğru disparite taranmaz. aloe tam çözünürlükte *D* = 64 ile *x* ≥ *D* bölgesinde %34,2 geçersiz; *D* = 128 ile %12,6. Tersine *D* gereğinden büyükse süre ve sol bant büyür. Düzeltme: en yakın hedefin disparitesini kalibrasyondan sonra ölç; *D* = 16⌈(*d*ₘₐₓ − *d*₀ + 1)/16⌉ ve küçük bir pay; uzak uç sonlu ise *d*₀'ı yükselt (Bölüm 3).

**Hata 6: Kalibrasyondan sonra montaja ya da odağa dokunmak.** Belirti: dün doğru olan derinlik bugün uzakta %5 kısa; satır hizası denetimi 1 px'i aşar. Neden: 0,1° sapma *fδ* ≈ 0,9 px disparite kayması yapar (Bölüm 4); otomatik odak *K*'yı değiştirir. Düzeltme: rijit çubuk, kilitli vida, otomatik odak kapalı; her açılışta bir tahta karesinde |Δ*y*| ve bilinen uzaklık denetimi; eşik aşılırsa yeniden kalibre et.

**Hata 7: Haritayı başka çözünürlükte kullanmak.** Belirti: düzeltilmiş görüntü kaymış ya da kesik; disparite gürültüye döner; hata mesajı yok. Neden: harita 640×480 için hesaplandı; kamera 1280×720 veriyor. `remap` haritanın boyunda çıktı üretir ve şikâyet etmez. Düzeltme: `.npz`'ye boyutu yaz ve yüklemede denetle (`canli_derinlik` bunu yapar). Çözünürlük değişirse *K*'yı ölçekle ya da yeniden kalibre et.

**Hata 8: Ortak kalibrasyonla yapılan testi bağımsız sanmak.** Belirti: "bilinen uzaklıkta %0,15 hata" raporlanır; sahada metreyle ölçülen hedefte %3 çıkar. Neden: PnP referansı ve stereo derinlik aynı *f*'yi kullanır; *f* hatası sadeleşir (Bölüm 9). Düzeltme: bağımsız bir uzaklık (metre, lazer ölçer) kullan; raporda referansın nereden geldiğini yaz.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *B* = 0,2 m, nesne yatayda *v* = 2 m/s gidiyor, iki kare arasında Δ*t* = 5 ms var. Birinci dereceden göreli derinlik hatası kaçtır?

a) %0,5

b) %2,5

c) %5

d) Bilinemez; *f* ve *Z* gerekir

**Soru 2.** Tek kamera kalibrasyonunda 10 görüntü × 54 köşe var. Yeniden projeksiyon hatalarının kareleri toplamı 135 px². `calibrateCamera` hangi RMS'yi döndürür?

a) 0,354 px

b) 0,5 px

c) 0,25 px

d) 11,6 px

**Soru 3.** *f* = 800 px, Δ*d* = 0,2 px. 6 m'de göreli hata en çok %2 olmalı. Taban çizgisi en az kaç olmalı?

a) 0,0375 m

b) 0,045 m

c) 0,060 m

d) 0,075 m

**Soru 4.** Aşama medyanları: yakalama 2 ms, düzeltme 1 ms, eşleme 20 ms, derinlik 2 ms. Her aşamayı ayrı iş parçacığına koyarsan kare hızının üst sınırı ve bir karenin gecikmesinin alt sınırı nedir?

a) 50 FPS; 25 ms

b) 40 FPS; 20 ms

c) 50 FPS; 20 ms

d) 200 FPS; 25 ms

**Soru 5.** 1280×720'de SGBM *D* = 128 ile 80 ms sürüyor. 640×360'a inip *D* = 64 seçersen, *O*(*WHD*) modeline göre süre ve aynı *Z*'deki derinlik hatası ne olur?

a) 40 ms; hata aynı

b) 20 ms; hata yarıya iner

c) 10 ms; hata iki katına çıkar

d) 10 ms; hata aynı

### Kendin yap

1. **Arama aralığını kaydır.** Tahta çiftlerinde köşe disparitesi 101-203 px arasındaydı. `sgbm_kur(112, min_disp=96)` ile left01 çiftinde süreyi ve geçersiz oranı ölç; *d*₀ = 0, *D* = 240 ile karşılaştır. Geçerlilik maskesini nasıl yazarsın? Sol bant daralır mı?

**Cevap:**

Bu makinede (40 tekrar, medyan): *d*₀ = 0, *D* = 240: 27,4 ms; *d*₀ = 96, *D* = 112: 19,0 ms. Taranan disparite sayısı 240'tan 112'ye indi; süre yaklaşık %31 kısaldı (sabit maliyet ve sol bant yüzünden oran 112/240 değil). Maske ham ≥ 16·96 = 1536 olmalı: geçersiz piksel ham 1520 alır. Doğru maskeyle geçersiz oran 0,5883 (*d*₀ = 0: 0,5586, ham ≥ 0 maskesiyle; *d* > 0 maskesiyle 0,5626, Bölüm 6 çıktısındaki değer); *d*₀ = 96 iken *d* > 0 maskesiyle yanlışlıkla 0,0. Geçerli bölge yaklaşık *x* ≥ *d*₀ + *D*'den başlar. Sol bant 240 px'ten 96 + 112 = 208 px'e daralır, ama fiziksel sınırın (*d*ₘₐₓ ≈ 203 px) altına inemez: `x_L < d` olan noktayı sağ kamera görmez (Şekil 1).

```
s = sgbm_kur(112, min_disp=96)
d16 = s.compute(rl, rr)
gecerli = d16 >= 96 * 16          # d > 0 değil!
Z = np.where(gecerli, f * B / (d16 / 16.0), np.nan)
```

1. **Şüpheli görüntüyü çıkar.** Görüntü başına stereo hatada çift 02 iki kamerada da 1,2 px'in üstünde, diğerleri çoğunlukla 0,2-0,6 px. Çift 02'yi çıkarıp kalibrasyonu yinele. RMS, |*T*|, *f*ₓ ve satır hizası nasıl değişir? RMS'nin düşmesi kalibrasyonun iyileştiğini kanıtlar mı? **Cevap:**  Bu makinede: 13 çift ile RMS sol 0,4080, sağ 0,4578, stereo 0,4470 px; |*T*| = 3,3449 kare; *f*ₓ = 536,07. Çift 02 çıkınca (12 çift): sol 0,2339, sağ 0,3243, stereo 0,3017 px; |*T*| = 3,3407; *f*ₓ = 534,13. Düzeltilmiş noktalarda |Δ*y*| medyanı 0,0990'dan 0,0972'ye indi; en büyük değer 3,63 px'te kaldı (o aykırı köşe başka bir görüntüdedir). RMS'nin düşmesi tek başına kanıt değildir: kötü görüntüyü atmak artığı her zaman küçültür, iyi bir görüntüyü atmak da küçültebilir. Kanıt bağımsız ölçümdür: kalibrasyona girmeyen görüntülerde yeniden projeksiyon hatası, satır hizası ve bilinen uzaklıkta derinlik. Tabandaki değişim (‰1,3) ve *f*ₓ'teki değişim (%0,36) derinliği bu oranlarda kaydırır.
2. **Derinlik aşamasını hızlandır.** Derinlik aşaması (1,38 ms) düzeltmeden (0,58 ms) uzun. `derinlik()`'i maskeli indeksleme olmadan yaz: (a) `np.divide(..., where=...)`, (b) `cv2.divide`. Sonuçları karşılaştır ve süreyi ölç. `cv2.divide`'ın geçersiz pikseldeki çıktısı nedir?

**Cevap:**

Bu makinede (200 tekrar, medyan, left01): `derinlik()` 1,253 ms; `np.divide(where=)` 0,837 ms; `cv2.divide` 0,546 ms. Geçerli piksellerde üç sonuç aynı (en büyük fark 0). Hile: *fB*/(ham/16) = 16*fB*/ham; sabit 16*fB* bir kez hesaplanır, bölme tek geçişte yapılır. `cv2.divide`'a `float32` girdi verilince sıfıra bölme IEEE kuralıyla `inf` verir (OpenCV 5.1.0'da denendi); geçersiz ham değer −16 ise negatif derinlik verir. Ardından gelen `Z[ham <= 0] = nan` (ya da 0) satırı ikisini de düzeltir.

```
fB16 = np.float32(16 * f * B)
d = d16.astype(np.float32)
Z = cv2.divide(fB16, d)            # sıfıra bölme inf verir
Z[d16 <= 0] = np.nan               # inf (ham 0) ve negatif derinlik (ham -16) temizlenir
```

**Medium yazısı fikri.** Başlık: "İki kamerayla derinlik: hata algoritmada değil, saatte ve vidada". Üç şekil: (1) Şekil 1'in geometrisi ve *Z* = *fB*/*d* ile taban çizgisi seçimi (*Z*ₘₐₓ/*Z*ₘᵢₙ ≤ *De*/Δ*d*); (2) Şekil 4: serbest koşan iki kameranın Δ*t* taraması ve "yürüyen insanda %17" sonucu; (3) Proje raporu tablosu ve Şekil 7: eşleme sürenin %85'i, yarım çözünürlük 6 kat hız ama iki kat hata.

## Cevaplar

### Konu 1: Epipolar geometri ve temel matris

#### Önce hatırla

**Soru 1.** Kamera merkezi kamera koordinatında orijindir: *RC* + *t* = 0. Buradan *C* = −*R*ᵀ*t*. İzdüşüm `x ∼ K[R| t] (X_w, 1)^T`, yani *P* = *K*[*R*| *t*]. Bu derste "dünya" birinci kameranın koordinat sistemidir. İkinci kamera için *X*′ = *RX* + *t* yazılır; ikinci kameranın merkezi birinci kamerada *C*′ = −*R*ᵀ*t* olur.

**Soru 2.** Birinci durum: sahne bir düzlemdir. İkinci durum: kamera yalnız döner, merkezi yerinde kalır. Saf dönmede *x*′ ∼ *K*′*RK*⁻¹*x* olur (SZ (2.72)). Bu derste saf dönmenin epipolar geometriyi neden yok ettiğini göreceksin.

**Soru 3.** SVD *A* = *U*Σ*V*ᵀ yazılır. Üçüncü tekil değer sıfırdır. *V*'nin son sütunu *Av* = 0'ı sağlar (sağ sıfır uzayı). *U*'nun son sütunu *A*ᵀ*w* = 0'ı sağlar (sol sıfır uzayı). Bu derste iki epipol, *F*'nin sağ ve sol sıfır uzayı olarak çıkacak.

#### Kendini sına

**Soru 1: c)** Doğru: 9 − 1 (ölçek) −1 (det *F* = 0) = 7. 5 sayısı esas matrisin serbestliğidir (*K*'ler bilinirken); Konu 3.

**Soru 2: a)** Doğru: *e*′ᵀ*Fx* = (*F*ᵀ*e*′)ᵀ*x* = 0 her *x* için. *e*′, ikinci görüntüdeki epipoldür, yani birinci kamera merkezinin ikinci görüntüdeki izdüşümüdür.

**Soru 3: d)** Doğru: `t = 0 ⇒ [t]_(×) = 0 ⇒ F = 0`. Eşleşmeler *x*′ ∼ *K*′*RK*⁻¹*x* ile bağlıdır. Her `[v]_(×) H` kısıtı sağlar; eşleşmeler tek bir *F* seçemez.

**Soru 4: b)** Doğru: *d* = 6/√(9 + 16) = 1,2. Sampson paydası 9 + 16 + 0 + 0 = 25; `d_S = 6/5 = 1,2`. *F*ᵀ*x*′'nün ilk iki bileşeni sıfırsa *x*'i oynatmak artığı değiştirmez; bütün düzeltme *x*′'ye düşer.

**Soru 5: c)** Doğru: kısıt *x*′'yü bir doğruya sınırlar, bir noktaya değil. Doğru üstündeki yanlış bir eşleşme (örneğin tekrarlı desende, ya da Şekil 2'deki parçanın başka bir yerinde) kısıtı sağlar. Kısıt gerekli koşuldur, yeterli değildir.

### Konu 2: Sekiz nokta algoritması

#### Önce hatırla

**Soru 1.** İki görüntüde aynı 3B noktanın izdüşümleri *x* ve *x*′ olsun (homojen, piksel). Kısıt *x*′ᵀ*Fx* = 0'dır. `F = K′^(−T)[t]_(×) RK^(−1)` (SZ (7.29)). `[t]_(×)` çapraz çarpım matrisidir: `[t]_(×) t = t×t = 0`. Sıfır olmayan bir vektörü sıfıra götürdüğü için rütbesi en çok 2'dir; *t* ≠ 0 ise tam 2'dir. *K*′⁻ᵀ, *R* ve *K*⁻¹ tersinirdir; tersinir matrisle çarpmak rütbeyi değiştirmez. O hâlde rank *F* = 2. Ölçek belirsiz olduğundan *F*'nin 9 elemanı 9 − 1 − 1 = 7 serbestlik taşır.

**Soru 2.** *A* = *U*Σ*V*ᵀ olsun. Cevap, en küçük tekil değere ait sağ tekil vektördür: *f* = *v*ₙ, en küçük değer *σ*ₙ'dir. Ders 0002'deki Rayleigh bölümü bunu *A*ᵀ*A* için verir: *f*ᵀ*A*ᵀ*Af*'nin birim küre üzerindeki en küçük değeri en küçük özdeğerdir, *σ*ₙ². Bu derste ispatı yeniden ve kısaca yazacağız (Bölüm 3).

**Soru 3.** Bir örneğin tamamen iç değer (inlier) olma olasılığı *w*ˢ'dir. *N* denemenin hepsinin başarısız olma olasılığı (1 − *w*ˢ)ᴺ'dir. Bunu 1 − *p*'ye eşitle: *N* = ln(1 − *p*)/ln(1 − *w*ˢ) (SZ (6.29)-(6.30)). *s* büyüdükçe *N* hızla büyür. Bu yüzden yedi nokta algoritması RANSAC içinde sekiz noktadan ucuzdur (Bölüm 7).

#### Kendini sına

**Soru 1: c)** Doğru: satır (*x*′*x*, *x*′*y*, *x*′, *y*′*x*, *y*′*y*, *y*′, *x*, *y*, 1) = (3, 6, 3, 4, 8, 4, 1, 2, 1) (Bölüm 1). Birinci seçenek *x* ile *x*′'nün rolünü değiştirir; bu *F*ᵀ'nin satırıdır. Diğer ikisi karışık sıradır.

**Soru 2: a)** Doğru: *x̂*′ᵀ*F̂x̂* = *x*′ᵀ*T*′ᵀ*F̂Tx*, o hâlde *F* = *T*′ᵀ*F̂T* (Bölüm 5). SZ (7.17) bunu *E* = *T*₁*ẼT*₀ diye yazar; devrik eksiktir. Son seçenek ters yöndür: pikselden normalleştirilmişe geçişi verir. İkinci seçenek görüntüleri karıştırır.

**Soru 3: b)** Doğru: en küçük tekil değer sıfırlanır; uzaklık *σ*₃ = 0,3 (Bölüm 4'ün teoremi). 0,09 karesidir. √(4,09), rütbe 1'e inmenin bedelidir (√(*σ*₂² + *σ*₃²)). 2,3 tekil değerleri karesiz toplar.

**Soru 4: d)** Doğru: det(*αF*₁ + (1 − *α*)*F*₂) = 0 gerçel katsayılı bir kübiktir. Karmaşık kökler çift gelir; gerçel kök sayısı 1 ya da 3'tür (Bölüm 7; SZ s. 350). Kod: 1000 örnekte 801 kez 3, 199 kez 1 kök.

**Soru 5: a)** Doğru: `d_S^2/σ^2 ∼ χ_1^2`, `χ_(1;0,95)^2 = 3,84`; `d_S < √(3,84) σ = 1,96·0,5 = 0,98` piksel (Bölüm 8). 1,92, 3,84*σ*'dır: kare ile kökü karıştırır. 1,39, tek görüntü epipolar uzaklığının eşiğidir (2,77*σ*). 0,5 yalnız *σ*'dır; iç değerlerin yalnız %68'ini tutar (|*z*| < 1).

### Konu 3: Esas matris ve göreli poz

#### Önce hatırla

**Soru 1.** Eş düzlemlilikten (coplanarity). İki kamera merkezi ve 3B nokta bir düzlem kurar: epipolar düzlem. Bu düzlemde üç vektör vardır: taban çizgisi *t*, birinci ışın *Rx̂* (ikinci kameranın çerçevesinde yazılmış) ve ikinci ışın *x̂*′. Üç vektör eş düzlemliyse karışık çarpımları sıfırdır: *x̂*′·(*t*×*Rx̂*) = 0. Çapraz çarpımı matrisle yazınca `x̂′^T[t]_(×) R x̂ = 0` çıkar (SZ (7.12)). Bu derste ortadaki matrise ad veriyoruz: `E = [t]_(×) R`.

**Soru 2.** SVD alınır: *F̂* = *U* diag(*σ*₁, *σ*₂, *σ*₃)*V*ᵀ. En küçük tekil değer sıfırlanır: *F* = *U* diag(*σ*₁, *σ*₂, 0)*V*ᵀ. Eckart-Young teoremine göre bu, Frobenius normunda *F̂*'ye en yakın rank 2 matristir. Bu derste aynı fikri bir adım ileri taşıyoruz: esas matriste ilk iki tekil değer de birbirine eşit olmalıdır. En yakın esas matris *U* diag(1, 1, 0)*V*ᵀ olur (ölçek keyfi).

**Soru 3.** Bir örneğin tamamen iç değerlerden oluşma olasılığı *w*ˢ'dir. *N* denemenin hepsinin başarısız olma olasılığı (1 − *w*ˢ)ᴺ'dir ve bu 1 − *p*'ye eşitlenir (SZ (6.29)). Çözüm *N* = ln(1 − *p*)/ln(1 − *w*ˢ) (SZ (6.30)). *w*ˢ üstel olarak küçüldüğü için *N* *s* ile hızla büyür. Bu yüzden 8 nokta yerine 5 nokta kullanmak RANSAC'ı ciddi hızlandırır (Bölüm 10).

#### Kendini sına

**Soru 1: c)** Doğru: ‖*t*‖ = √(9 + 16) = 5; tekil değerler (‖*t*‖, ‖*t*‖, 0) (Bölüm 4). (25, 25, 0) *EE*ᵀ'nin özdeğerleridir, tekil değerin karesi. (1, 1, 0) ölçek ‖*t*‖ = 1'e getirildikten sonraki hâldir; soru ölçeklenmemiş *E*'yi soruyor.

**Soru 2: b)** Doğru: zıt işaretler burgulu çiftin imzasıdır (Bölüm 9, Teorem). *t*'nin işareti tersse iki derinlik birlikte negatif olur. Gürültü tek noktada işaret bozabilir ama tek nokta yerine bütün iç değerler sayıldığı için seçim sağlamdır.

**Soru 3: d)** Doğru: *N*₅ = 146, *N*₈ = 1177 (Bölüm 10); oran ≈ 8. Kaba hesap: küçük *w*ˢ için *N* ≈ ln(1/(1 − *p*))/*w*ˢ; oran *w*⁵/*w*⁸ = 2³ = 8. 1,6 nokta sayısının oranıdır (8/5); yineleme sayısı üstel büyür.

**Soru 4: a)** Doğru: piksel eşiği 1,96 *σ* = 0,98; *f̄* = 810; 0,98/810 = 0,00121 (Bölüm 12). 0,98 ve 1,0 piksel birimidir; *K* = *I* ile bütün aykırı değerleri kabul eder (Hata 1). 0,0006, *σ*/*f̄*'dir: *χ*² katsayısı unutulmuş.

**Soru 5: b)** Doğru: öteleme akışı gürültünün altındadır. Veri yalnız `ω_y + t_x 𝔼[1/Z]` toplamını görür; *t*ₓ dönmeye kaçar ve dönme hatası ≈ *b* 𝔼[1/*Z*] olur (Bölüm 13). Kodda *b* = 0,0032'de dönme hatası 0,045°, öteleme hatası ≈ 90°. Ayrıca varsayılan uzaklık sınırıyla `recoverPose` neredeyse hiç nokta saymaz (Hata 2).

### Konu 4: Üçgenleme ile 3B nokta kestirimi

#### Önce hatırla

**Soru 1.** Işın kamera merkezinden çıkar: *C* = −*R*ᵀ*t*. Yönü *d* = *R*ᵀ*K*⁻¹*ũ*'dur; *ũ* = (*u*, *v*, 1). Işın *X*(*λ*) = *C* + *λd*, *λ* > 0. Tek piksel derinliği vermez; bu derste derinliği ikinci bir ışın verecek.

**Soru 2.** *A* = *U*Σ*V*ᵀ yaz. ‖*Ax*‖² = *x*ᵀ*V*Σ²*V*ᵀ*x* = Σᵢ *σ*ᵢ²*y*ᵢ², burada *y* = *V*ᵀ*x* ve ‖*y*‖ = 1. Toplam, bütün ağırlık en küçük *σ*ᵢ²'ye verilince en küçük olur. Çözüm *V*'nin son sütunudur; en küçük değer en küçük tekil değer *σ*ₘᵢₙ'dir. DLT üçgenlemesi tam olarak bu problemdir.

**Soru 3.** Kiralite (cheirality) denetimiyle. Her çözümle eşleşen noktalar üçgenlenir. Noktaların iki kameranın da önünde olduğu (iki derinlik de pozitif) tek çözüm seçilir. Konu 3 bu adımda üçgenlemeyi kara kutu olarak kullandı. Bu ders o kutuyu açıyor.

#### Kendini sına

**Soru 1: c)** Doğru: iki doğru ancak aynı düzlemdeyse kesişir: (*c*₁ − *c*₀)·(*v*₀×*v*₁) = 0, yani *x̃*₁ᵀ*Fx̃*₀ = 0. Dört koordinatlı uzayda tek denklemin çözüm kümesi sıfır ölçülüdür. Yalnız epipolar doğru boyunca olan gürültü kesişimi korur.

**Soru 2: a)** Doğru: *x* *a*₃ − *a*₁ = *a*₃(*x* − *a*₁/*a*₃) = *a*₃(*x* − *x̂*). *W* = 1 ve *P* = *K*[*R*| *t*] için *a*₃ kamera derinliğidir. Bu yüzden DLT'nin hatası cebirseldir; geometrik (piksel) hata değildir.

**Soru 3: d)** Doğru: sonsuzdaki nokta (*d*, 0)'dır; *A*₃*d* = 0 olur, *A*₃ tekildir. Kodda koşul sayısı 10 m'de 10, sonsuzda 1,4×10¹⁶. Homojen SVD (*d*, 0)'ı doğrudan verir (SZ §7.1).

**Soru 4: b)** Doğru: `σ_z ∝ 1/sin(θ/2)`. sin 5°/sin 2,5° = 0,08716/0,04362 = 1,998. Kodda 40,78 mm'den 80,49 mm'ye çıktı. Taban çizgisi sabitken uzaklık iki katına çıkarsa açı da yarıya iner ve *R* iki katına çıkar: hata dört katına çıkar (*Z*² ilişkisi).

**Soru 5: c)** Doğru: *s*(*t*) = *t*²/(1 + *f*₀²*t*²) + (*ct* + *d*)²/((*at* + *b*)² + *f*₁²(*ct* + *d*)²). *s*′(*t*) = 0'ı paydalarla çarpınca *g*(*t*) = *t* *D*² − (*ad* − *bc*)(1 + *f*₀²*t*²)²(*at* + *b*)(*ct* + *d*), derecesi 6. Gerçek kökler ve *t* = ∞ denenir.

### Konu 5: Stereo düzeltme ve disparite

#### Önce hatırla

**Soru 1.** **l**₂ = *F***x**₁ sağ görüntüde bir doğrudur: epipolar doğru. Eşleşen nokta bu doğrunun üstündedir: **x**₂ᵀ*F***x**₁ = 0. Bütün epipolar doğrular sağ epipolden **e**₂ geçer; **e**₂ sol kamera merkezinin sağ görüntüdeki izdüşümüdür ve **e**₂ᵀ*F* = 0 sağlar. Sol epipol *F***e**₁ = 0 sağlar (SZ §7.2.1, s. 353-354). Bu derste düzeltmenin amacı, epipolleri *x* yönünde sonsuza göndermektir.

**Soru 2.** `E = [t]_(×) R` (SZ 7.11, s. 348) ve *F* = *K*₂⁻ᵀ*EK*₁⁻¹ (SZ 7.29, s. 353). *E* ölçeğe kadar tanımlıdır; **t**'nin yalnız yönü bulunur. Bu derste uzunluğu kalibrasyon tahtasından alırız: kare kenarı milimetre ile bilinir, öyleyse *T* de milimetre çıkar. Taban çizgisi *B* = ‖*T*‖ derinliğin ölçeğidir.

**Soru 3.** Çıktı görüntüsünün her pikseli için kaynakta bir konum gerekir; geriye gidince yalnız ileri bozma modeli hesaplanır, kök bulmak gerekmez ve çıktıda delik kalmaz. Harita kamera parametrelerine bağlıdır, kareye bağlı değildir: bir kez kurulur, döngüde yalnız `remap` çağrılır. Bu dersteki stereo düzeltme aynı fonksiyonu kullanır; tek fark, `R` bağımsız değişkenine düzeltme dönmesini *R*₁ ya da *R*₂'yi vermektir.

#### Kendini sına

**Soru 1: b)** Doğru: `[e_1]_(×) e_1 = e_1×e_1 = 0`, öyleyse sağ ve sol sıfır vektörü **e**₁ = (1, 0, 0)'dır. Üçüncü bileşen sıfır: sonsuzdaki nokta. Bütün epipolar doğrular bu noktadan geçer, yani yatay ve paraleldir. Epipol hâlâ karşı kameranın izdüşümüdür; ama düzeltilmiş düzende o izdüşüm sonsuzdadır, çünkü taban çizgisi görüntü düzlemine paraleldir.

**Soru 2: c)** Doğru: *Z* = *fB*/*d* = 700·100/14 = 5000 mm = 5 m. *f* ve *d* piksel birimindedir; oranları birimsizdir. Öyleyse *Z*'nin birimi *B*'nin birimidir (burada mm).

**Soru 3: d)** Doğru: Δ*Z* ≈ *Z*²Δ*d*/(*fB*); *Z* üç katına çıkınca *Z*² dokuz katına çıkar. Bağıl hata (Δ*Z*/*Z*) ise üç katına çıkar. Hatayı aynı tutmak için *B*'yi de dokuz katına çıkarmak gerekirdi; bu yüzden uzak menzilli stereo geniş taban çizgisi ister.

**Soru 4: a)** Doğru: *v*Δ*t* = 60 mm, *B*'nin yarısı. Disparite *fB*/*Z*'den *f*(*B* − *v*Δ*t*)/*Z*'ye, yani yarıya iner; *Z*ₘ = 2*Z*. Doğrusal yaklaşım (%50) bu büyüklükte geçersizdir. *f* ve *Z* sadeleştiği için sonuç uzaklıktan bağımsızdır (soru +*x* yönünü verir; ters yönde *Z*ₘ = *Z*/1,5 olurdu).

**Soru 5: c)** Doğru: yöntem yalnız *F*'yi bilir; *f*, *B* ve iç parametreler yoktur. Homografiler dönme değildir; görüntü projektif olarak bozulabilir (bizde sol görüntü 146 px kaydı). Satırlar hizalanır, disparite bulunur ama derinliğe metrik çeviri için kalibrasyon gerekir.

### Konu 6: Stereo eşleme: blok eşleme ve SGM

#### Önce hatırla

**Soru 1.** *Z* = *fB*/*d* = 700·0,12/20 = 4,2 m. Hata yayılımı Δ*Z* ≈ *Z*²Δ*d*/(*fB*) = 4,2²·0,25/84 = 0,0525 m, yani yaklaşık 5 cm. Tamsayı disparitede hata ±0,5 piksele çıkar; derinlik hatası iki katına yaklaşır. Bu derste alt piksel kestirimi (Bölüm 6) bu yüzden önemlidir.

**Soru 2.** Düzeltilmiş çiftte epipolar doğrular yataydır ve aynı satıra düşer. Sol görüntüdeki (*x*, *y*) pikselinin eşi sağ görüntüde (*x* − *d*, *y*) noktasındadır. Arama yalnız *x* boyunca, [*d*ₘᵢₙ, *d*ₘₐₓ] aralığındaki *D* aday üzerindedir. Bu derste her piksel için *D* aday maliyet hesaplanır.

**Soru 3.** Dört okumayla: *S* = *ŝ*(*y*₁, *x*₁) − *ŝ*(*y*₀, *x*₁) − *ŝ*(*y*₁, *x*₀) + *ŝ*(*y*₀, *x*₀) (SZ 3.32). Maliyet *k*'dan bağımsızdır. Bu derste her disparite dilimindeki pencere toplamı bu yolla bulunur; blok eşlemenin süresi pencere boyuna neredeyse bağlı kalmaz (kod 12. bölüm).

#### Kendini sına

**Soru 1: c)** Doğru: NCC'de ortalama çıkarma kaymayı, std'ye bölme kazancı yok eder; census yalnız sırayı kullanır ve sıra her artan dönüşümde korunur (Bölüm 2). SAD ve SSD değişir; elle örnekte SAD yanlış adayı seçer, SSD doğru kalır ama 0'dan 950'ye çıkar.

**Soru 2: b)** Doğru: çıkarılan değer *d*'den bağımsızdır; *L* ile *L*′ her pikselde sabit farkla ayrılır, argmin aynıdır. Aynı zamanda *C* ≤ *L* ≤ *C* + *P*₂ olur (Bölüm 7). Sonuç değişmediği için hata azalmaz; yolun başı yine düzgünleşmez (elle örnek *p*₀); *P*₂ ≥ *P*₁ türetmede yine gereklidir.

**Soru 3: a)** Doğru: eğik yüzeyde komşu disparite ya aynıdır ya 1 farklıdır; bu geçişler *P*₁ alır (SGM §II-B: küçük ceza eğik ve eğri yüzeye uyumu sağlar). *P*₂ yalnız |Δ| > 1'i etkiler. *P*₁ = *P*₂ eğik yüzeyi sıçrama kadar cezalandırır. Sıfır ceza ham WTA'ya döner (kod 7. bölüm: %19,10).

**Soru 4: d)** Doğru: örtülü pikselin seçtiği *d* ne olursa olsun, sağdaki *q*'da görünen şey çoğunlukla ön plandır; `D_R (q)` büyüktür (Şekil 3, elle örnek Adım 5). Kod: örtülülerin %96,6'sı elenir. Maliyet `BUYUK` değildir; disparite rastgele bir değerdir.

**Soru 5: b)** Doğru: *δ*\* = (*C*₋ − *C*₊)/(2(*C*₋ + *C*₊ − 2*C*₀)) = (10 − 6)/(2·8) = 0,25 (Bölüm 5). İşaret: sağ komşu daha ucuz, tepe sağa kayar. 0,5 ancak *C*₊ = *C*₀'da olur.

### Konu 7: Proje: kendi kamera çiftinde stereo derinlik

#### Önce hatırla

**Soru 1.** *Z* = *fB*/*d* = 500·0,10/25 = 2 m (SZ (11.1)). Türev ∂*Z*/∂*d* = −*fB*/*d*² = −*Z*²/(*fB*). 1 px hata için |Δ*Z*| ≈ *Z*²/(*fB*) = 4/50 = 0,08 m, yani %4. Bu derste aynı formülle taban çizgisini seçiyoruz.

**Soru 2.** Bütün görüntülerdeki bütün köşelerin yeniden projeksiyon (reprojection) hatalarının kareleri toplamını en küçükler: Σ*i* Σ*j* ‖*m**ij* − *m̆*(*A*, *k*₁, *k*₂, *R**i*, *t**i*, *M**j*)‖² (ZH (14)). RMS bu toplamın nokta sayısına bölünüp karekökünün alınmasıdır. Bölen nokta sayısı mı, koordinat sayısı mı? Bu derste elle hesaplayıp OpenCV ile karşılaştırıyoruz (Bölüm 6).

**Soru 3.** `int16` döndürür; değer gerçek disparitenin 16 katıdır (4 kesir biti). Piksel cinsinden disparite için 16'ya bölünür. `numDisparities` 16'nın katı olmalıdır; OpenCV bunu şart koşar. Geçersiz piksel (minDisparity − 1)·16 değerini alır. Bu derste bu değeri geçerlilik denetiminde kullanıyoruz.

#### Kendini sına

**Soru 1: c)** Doğru: *v*Δ*t*/*B* = 2·0,005/0,2 = 0,05, yani %5 (Bölüm 5). Tam oran 1/(1 − 0,05) = 1,0526. Hata *f*'ye ve *Z*'ye bağlı değildir; son seçenek bu yüzden yanlıştır.

**Soru 2: b)** Doğru: *N* = 540 nokta; √(135/540) = √(0,25) = 0,5 px (Bölüm 6). 0,354 koordinat başına tanımdır: √(135/1080). 0,25 karekökü unutur. 11,6 bölmeyi unutur.

**Soru 3: d)** Doğru: *B*ₘᵢₙ = *Z*ₘₐₓΔ*d*/(*fe*) = 6·0,2/(800·0,02) = 1,2/16 = 0,075 m (Bölüm 3). Diğerleri *Z*, Δ*d* ya da *e*'den birini yanlış alır.

**Soru 4: a)** Doğru: hatlı çalışmada FPS ≤ 1000/max *t*ₖ = 1000/20 = 50; gecikme ≥ Σ *t*ₖ = 25 ms (Bölüm 10). 40 FPS sıralı çalışmanın değeridir (1000/25). Hat gecikmeyi kısaltmaz.

**Soru 5: c)** Doğru: *s* = 1/2; maliyet *s*³ = 1/8: 10 ms (Bölüm 11). *f* yarıya iner; Δ*d* piksel cinsinden aynı kalır; Δ*Z* = *Z*²Δ*d*/(*sfB*) iki katına çıkar. Ölçülen oran sabit maliyet yüzünden 8'den küçük çıkabilir (aloe'de 6,4).

## Ders özeti

- Epipolar kısıt *x*′ᵀ*F* *x* = 0 eşleşme aramasını 2B'den bir doğruya, yani 1B'ye indirir. *F*'nin rütbesi 2, serbestliği 7'dir; saf dönmede (*t* = 0) *F* tanımsızdır ve eşleşmeleri homografi bağlar. Sampson uzaklığı kısıtın birinci derece yaklaşımıdır; RANSAC eşiği bu uzaklıkla seçilir.
- Sekiz nokta algoritması *Af* = 0 sistemini SVD ile çözer, sonra rütbe 2'yi zorlar. Hartley normalleştirmesi olmadan sonuç kötü koşulludur; normalleştirme koşul sayısını ve hatayı düşürür. Düzlem sahne dejeneredir.
- *E* = *K*′ᵀ*F* *K*; iki tekil değeri eşit, üçüncüsü sıfırdır ve 5 serbestliği vardır. *t* yalnız yönüyle bulunur; ölçek belirsizdir. Ayrıştırma dört (*R*, *t*) çözümü verir; kiralite denetimi noktaların iki kameranın önünde olduğu çözümü seçer. Küçük taban çizgisinde öteleme hatası dönme hatasına kaçar.
- Gürültüde iki ışın kesişmez; orta nokta ve DLT üçgenlemesi bu yüzden en küçük kareler çözer. Optimal yöntem yeniden projeksiyon hatasını en küçükler. Derinlik belirsizliği üçgenleme açısı küçüldükçe büyür. `cv2.triangulatePoints` homojen çıktı verir; son bileşene bölmek gerekir.
- Düzeltilmiş düzende epipolar doğrular yataydır ve *Z* = *fB*/*d* olur. Derinlik hatası *Z*²'yle büyür, *fB*'yle küçülür; taban çizgisi hedef derinlik hatasından seçilir. Kameralar arasındaki zaman farkı derinliği *v*Δ*t*/*B* oranında bozar.
- NCC kazanç ve kaymaya, census her artan parlaklık dönüşümüne değişmezdir. Pencere boyu gürültü ile süreksizlik arasında ödünleşimdir. SGM yol yinelemesi Bellman ilkesinden gelir; *P*1 eğik yüzeye, *P*2 sıçramaya uyar. Doku yokluğu, tekrarlı desen, örtülme ve yansıma hata üretir.
- Projede düzeltme haritaları bir kez hesaplanır, her karede yalnız `remap` çalışır. Sonuçlar üç sayıyla raporlanır: RMS yeniden projeksiyon hatası, bilinen uzaklıkta yüzde derinlik hatası, FPS ve aşama süreleri (medyan ve p95).
- Her konudaki NumPy kodunu OpenCV çıktısıyla karşılaştır; farkı sayıyla yaz.

## Gezinme

- Önceki ders: Derin Öğrenme 4.3 — Klasik öznitelikler, homografi ve kalibrasyon (yakında)
- Sonraki ders: Derin Öğrenme 4.5 — Hareket ve çok görüntülü yeniden yapılandırma (yakında)
- Aşama dizini: [Derin Öğrenme 4 — Görüntü işleme ve geometrik görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-4/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Szeliski — Computer Vision: Algorithms and Applications](https://szeliski.org/Book/) — Konu 1: (1. baskı taslağı, 3 Eylül 2010). §2.1.4 çapraz çarpım matrisi (2.32) (s. 42); §2.1.5 saf dönme homografisi (2.72) (s. 57); §7.1 üçgenleme ve Hartley-Sturm (s. 347); §7.2 iki kare SfM: epipolar kısıt (7.7)-(7.12), esas matris, Şekil 7.3 (s. 347-348), doğrusal sistem (7.13) (s. 349), saf öteleme ve saf dönme (s. 352-353); §7.2.1 kalibresiz durum: temel matris (7.28)-(7.31) (s. 353-354); §11.1 epipolar geometri, epipolar doğru parçası, Şekil 11.3 (s. 537-538). Konu 2: (1. baskı taslağı, 3 Eylül 2010). §7.2 iki görüntülü hareketten yapı (s. 347-353): (7.10)-(7.12) epipolar kısıt (s. 348); (7.13)-(7.14) eşleşme başına doğrusal denklem ve *N* ≥ 8 ile SVD çözümü (s. 349); (7.15)-(7.16) normalleştirme, 3. dipnot ("ortalama uzaklık √2"), (7.17) geri dönüşüm (s. 349; basılı biçimde devrik eksik, doğrusu *T*₁ᵀ*ẼT*₀); (7.18) *E*'nin SVD'si ve en küçük tekil vektör, yedi nokta: (7.19) *E* = *αE*₀ + (1 − *α*)*E*₁, (7.20) determinant kübiği, "bir ya da üç kök" (s. 350); normalleştirilmiş sekiz nokta ve beş nokta notu (s. 351-352); saf dönmenin dejenereliği (s. 353). §7.2.1 projektif (kalibrasyonsuz) yeniden kurma: (7.28) *x*₁ᵀ*Fx*₀ = 0, (7.29) `F = K_1^(−T) EK_0^(−1) = [e]_(×) H̃`, (7.30) rütbe 2 ve epipoller (s. 353); (7.34) kamera çifti ve 8. dipnot (`H̃ = [e]_(×) F`) (s. 354). §6.1.4 sağlam en küçük kareler ve RANSAC: (6.28) artık, (6.29)-(6.30) yineleme sayısı, en küçük medyan kareler, Tablo 6.2 (s. 318-320). SZ'nin aktardığı özgün çalışmalar: Longuet-Higgins (1981), Hartley (1997, "In defense of the eight-point algorithm"), Hartley ve Zisserman (2004), Fischler ve Bolles (1981). Konu 3: (1. baskı taslağı, 3 Eylül 2010). §2.1.4 (2.32) çapraz çarpım matrisi, (2.34) Rodrigues formülü (s. 42); §6.1.4 (6.29), (6.30) RANSAC deneme sayısı (s. 319); §7.1 kiralite (s. 347); §7.2 iki kare SfM: (7.7) *p*₁ = *Rp*₀ + *t*, (7.8)-(7.12) epipolar kısıt ve `E = [t]_(×) R`, Longuet-Higgins (1981) (s. 347-348); (7.13), (7.14) doğrusal denklemler (s. 349); (7.18) *E*'nin SVD'si ve *t̂*, ölçeğin bulunamaması, (7.19), (7.20) yedi nokta (s. 350); (7.21)-(7.25) `R_(90°)`, dört dönme, |*R*| = 1, burgulu çift ve kiralite, dipnot 4-5 (s. 351); beş nokta ve 10. derece polinom (Nistér 2004) (s. 352); saf dönmenin dejenereliği (s. 353); §7.2.1 (7.28), (7.29) *F* = *K*₁⁻ᵀ*EK*₀⁻¹ (s. 353). Konu 4: (1. baskı taslağı, 3 Eylül 2010). §7.1 üçgenleme: ışına en yakın nokta (7.1)-(7.3), orta nokta çözümü (7.4), Şekil 7.2, ölçüm denklemleri (7.5)-(7.6), homojen ve *W* = 1 çözümü, Hartley-Sturm altıncı derece çözüm, kiralite ve *W* = 0 sezgisi (s. 345-347); §2.1.4 (2.29) paralel/dik bileşen gösterimi; §2.1.5 kamera matrisi (2.55)-(2.56); §6.1.3 yinelemeli (doğrusal olmayan) en küçük kareler (6.14), (6.23); Alıştırma 7.1 (s. 377-378). Konu 5: (1. baskı taslağı, 3 Eylül 2010). §11.1 Epipolar geometry (s. 537-538): epipolar doğru, epipol ve epipolar düzlem, Şekil 11.3. §11.1.1 Rectification (s. 538-540): en küçük dönmeyle düzeltme, Loop-Zhang (Şekil 11.4) ve Fusiello-Trucco-Verri (2000), denklem (11.1) *d* = *fB*/*Z* ve (11.2) *x*′ = *x* + *d*(*x*, *y*), *y*′ = *y*; dipnot 2 (fazla içe dönük çiftler) ve dipnot 3 (disparite teriminin kökeni). Alıştırma 11.1 Stereo pair rectification (s. 571). §7.2 (s. 347-348): denklem (7.7)-(7.11), esas matris. §7.2.1 (s. 353-354): denklem (7.28)-(7.31), temel matris `F = [e]_(×) H̃` ve *H̃* + **ev**ᵀ belirsizliği. §2.1.4 (s. 41-42): denklem (2.32) çapraz çarpım matrisi, (2.34) Rodrigues formülü, (2.35) küçük dönme. §2.1.5 (s. 57): denklem (2.72) saf dönme homografisi; §9.1.3 denklem (9.5). Konu 6: (1. baskı taslağı, 3 Eylül 2010). §8.1 SSD (8.1), SAD (8.3), kazanç-kayma (8.8), NCC (8.11)-(8.13); §11.1.1 disparite uzayı görüntüsü (DSI); §11.3 yoğun eşlemenin dört adımı; §11.3.1 benzerlik ölçüleri, census ve ışık dayanımı (s. 546-548); §11.4 yerel yöntemler, toplama (11.6), pencere seçimi, WTA (s. 548-550); §11.4.1 alt piksel kestirimi, piksel kilitlenmesi uyarısı, çapraz denetim, güven (11.7) (s. 550-551); §11.5 küresel eniyileme (11.8)-(11.11); §11.5.1 dinamik programlama, tarama çizgisi eniyilemesi (11.14) ve 8 yönlü yarı küresel eniyileme (s. 554-556). Konu 7: (1. baskı taslağı, 3 Eylül 2010). §11.1 epipolar geometri (s. 537-542); §11.1.1 düzeltme (s. 538-539): kameraları merkez doğrusuna dik çevirme, yatay epipolar doğrular; (11.1) *d* = *fB*/*Z* ve (11.2) *x*′ = *x* + *d*(*x*, *y*), *y*′ = *y* (s. 539); disparite uzayı görüntüsü *C*(*x*, *y*, *d*) (s. 540); §11.4.1 alt piksel kestirim ve belirsizlik, sol-sağ çapraz denetim (s. 550); §6.3.1 kalibrasyon desenleri (s. 327).

Kaynak 2: [OpenCV belgesi](https://docs.opencv.org/4.x/) — Konu 1: "Camera Calibration and 3D Reconstruction" (calib3d): `stereoCalibrate`, `computeCorrespondEpilines`, `sampsonDistance` (Sampson formülü ve kare olarak dönüşü), `correctMatches`, `findFundamentalMat`, `undistortPoints`. Bu derste OpenCV 5.1.0 ile denendi. Konu 2: calib3d: `findFundamentalMat` (`FM_7POINT`, `FM_8POINT`, `FM_RANSAC`, `FM_LMEDS`, `USAC_*`; `ransacReprojThreshold`, `confidence`, `maxIters`; 9×3 çıktı), `computeCorrespondEpilines`, `triangulatePoints`, `findChessboardCorners`, `cornerSubPix`; features2d: `SIFT_create`, `BFMatcher`. Bu derste OpenCV 5.1.0 kullanıldı; yardım metni 4.x belgesiyle aynı. Ölçülen fark: OpenCV noktaları float32'ye çevirir (kod 3). Konu 3: calib3d: `findEssentialMat` (yöntemler RANSAC, LMEDS, USAC\_\*; eşik piksel), `recoverPose` (kiralite denetimi, `distanceThresh` biçimi; *R*, *t* birinci kameradan ikinciye taban değişimi), `decomposeEssentialMat`, `undistortPoints`, `findHomography`, `solvePnP`, `findChessboardCorners`, `cornerSubPix`, `Rodrigues`. Bu derste bütün adlar OpenCV 5.1.0 ile denendi. Konu 4: "Camera Calibration and 3D Reconstruction" (calib3d): `triangulatePoints` (girdi 2×*N*, çıktı 4×*N* homojen, kayan noktalı tür notu), `correctMatches` (Optimal Triangulation Method), `undistortPoints`, `stereoCalibrate`, `findChessboardCorners`. Bu derste OpenCV 5.1.0 ile denendi. Konu 6: calib3d: `StereoBM` (ön süzme, `textureThreshold`, `uniquenessRatio`, benek), `StereoSGBM` (5/8 yön, `MODE_HH` bellek uyarısı, *P*₁, *P*₂ önerisi, `disp12MaxDiff`, `preFilterCap`, Birchfield-Tomasi maliyeti), `filterSpeckles`; ximgproc (contrib): `DisparityWLSFilter`, `createDisparityWLSFilter`, `createRightMatcher` (*λ*, `σ_c`). Bu derste kullanılan sürüm 5.1.0'dır; mod sabitlerinin sayısal değerleri ve süreler bu sürümde ölçüldü (kod 10 ve 12. bölüm). Konu 7: calib3d: `findChessboardCorners`, `cornerSubPix`, `calibrateCamera`, `stereoCalibrate` / `stereoCalibrateExtended` (`CALIB_FIX_INTRINSIC`, `CALIB_USE_INTRINSIC_GUESS`), `stereoRectify` (*Q*, `CALIB_ZERO_DISPARITY`, `alpha`, ROI), `initUndistortRectifyMap`, `StereoSGBM`, `reprojectImageTo3D`, `solvePnP`; imgproc: `remap`, `convertMaps` (sabit noktalı harita); videoio: `VideoCapture::grab` / `retrieve` (donanım eşzamanı olmayan çok kameralı kullanım), `CAP_PROP_BUFFERSIZE`. Bütün adlar OpenCV 5.1.0 ile denendi. 5.x farkı: `findChessboardCorners`/`cornerSubPix` köşeleri (*N*, 2) biçiminde döndürdü (4.x: (*N*, 1, 2)).

Kaynak 3: [Aşama 1, Ders 0002 — Özayrışım, SVD ve düşük rütbe yaklaşımı](../../asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html) — Konu 2: : min ‖*Af*‖ çözümü, Eckart-Young (MML Teorem 4.25), sözde ters. Hartley-Zisserman kitabı bu derste kullanılamadı (ücretli); altın standart ve Sampson türetmesi bu derste birinci mertebe Taylor açılımı ve en çok olabilirlikten doğrudan kuruldu.

Kaynak 4:  — Konu 3: Schönberger, Frahm — [Structure-from-Motion Revisited](https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html) (CVPR 2016). §4.1: *F*, *H*, *E* iç değer oranlarıyla model seçimi (genel, düzlem, saf dönme); *E*'nin ayrıştırılması ve medyan üçgenleme açısı.

Kaynak 5:  — Konu 3: Adla anılan makaleler (bölüm numarası verilmez): Nistér, "An efficient solution to the five-point relative pose problem" (2004); Hartley, "In defense of the eight-point algorithm" (1997); Hartley, kiralite (1998); Longuet-Higgins (1981).

Kaynak 6: [Schönberger, Frahm — Structure-from-Motion Revisited](https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html) — Konu 4: (CVPR 2016), §4.3 sağlam üçgenleme: yeterli üçgenleme açısı koşulu. Hata 5'teki eşik için.

Kaynak 7:  — Konu 4: Hartley ve Sturm (1997), "Triangulation" ve Hartley (1998), kiralite: SZ §7.1'in andığı özgün çalışmalar; bu derste adla anılır, altıncı derece polinomun türetmesi yukarıda baştan yapılmıştır.

Kaynak 8: [OpenCV belgesi — Camera Calibration and 3D Reconstruction](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) — Konu 5: : `stereoCalibrate` (**X**₂ = *R***X**₁ + *T* kuralı, `CALIB_FIX_INTRINSIC`, `CALIB_USE_INTRINSIC_GUESS`), `stereoRectify` (`STEREO_ZERO_DISPARITY`, `alpha`, `validPixROI`, *P*₁, *P*₂, *Q*), `initUndistortRectifyMap`, `reprojectImageTo3D`, `stereoRectifyUncalibrated` (Hartley99 atfı ve "önce bozulmayı gider" notu). OpenCV 5.1.0'da bu fonksiyonlar aynı Python adlarıyla durur; fark: `T` 3×1 verilmeli, `cornerSubPix` çıktısı (*N*, 2).

Kaynak 9:  — Konu 5: Hartley, R. I. "Theory and Practice of Projective Rectification" (IJCV, 1999): kalibrasyonsuz düzeltmenin özgün makalesi; OpenCV belgesinin "Hartley99" atfı. Kaynak notu gereği adla anılır, bölüm numarası verilmez.

Kaynak 10:  — Konu 5: Bouguet düzeltmesi: adını J.-Y. Bouguet'nin Camera Calibration Toolbox for Matlab'ından alır; OpenCV `stereoRectify`'ın varsayılan yöntemidir. Bu derste adımları kodla OpenCV 5.1.0 çıktısına karşı doğrulandı (*R*₁, *R*₂: 10⁻¹⁴).

Kaynak 11: [Hirschmüller — Stereo Processing by Semi-Global Matching and Mutual Information](https://doi.org/10.1109/TPAMI.2007.1166) — Konu 6: (TPAMI 2008). §II-A piksel bazlı maliyet (BT, MI, (1)-(10)); §II-B maliyet toplama: enerji (11), *P*₁, *P*₂, gradyana uyarlanan *P*₂, yol yinelemesi (12), normalleştirilmiş biçim ve *L* ≤ *C*ₘₐₓ + *P*₂ sınırı (13), yön toplamı (14), Şekil 2, 11/16 bit uygulama; §II-C disparite hesabı, parabol, sol-sağ denetimi (15), Şekil 3; §II-E.1 tepe (benek) süzme; §II-E.2 parlaklığa tutarlı disparite seçimi; §II-E.3 örtülme ve yanlış eşleşme ayrımı (Şekil 5) ve süreksizliği koruyan ara değerleme (18); §II-F büyük görüntüler ve karolama. Konu 7: (TPAMI 2008). §II-B enerji (11), *P*₁, *P*₂ ve *P*₂ ≥ *P*₁; yol yinelemesi (12)-(13), toplam (14), karmaşıklık *O*(*WHD*); §II-C disparite seçimi, alt piksel parabol, sol-sağ tutarlılık (15a)-(15b); §II-E.1 tepe (benek) süzme.

Kaynak 12: [Zhang — A Flexible New Technique for Camera Calibration](https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/) — Konu 7: (MSR-TR-98-71). §3.2 en büyük olabilirlik kestirimi, (10); §3.3 tam en büyük olabilirlik, bozulmayla birlikte (14); Levenberg-Marquardt ile çözüm.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
