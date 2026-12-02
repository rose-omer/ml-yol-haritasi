# Derin Öğrenme 4.5 — Hareket ve çok görüntülü yeniden yapılandırma: optik akış, demet ayarı, SLAM

Derin Öğrenme Türkçe · Aşama 4 · Ders 4.5 · Okuma süresi: yaklaşık 365 dk

**Bu dersin sonunda:**

- Parlaklık sabitliğinden akış denkleminin türetir, Lucas-Kanade normal denklemlerinin yapı tensörü olduğunu gösterir, piramitli LK ve Horn-Schunck'ı NumPy ile yazar, akışı uç nokta hatasıyla ölçersin.
- Demet ayarını yeniden izdüşüm hatası toplamı olarak kurar, Jacobian'ı türetir, Gauss-Newton, Levenberg-Marquardt ve Schur tümleyeniyle çözer, 7 ayar serbestliğini ve sağlam kayıpları uygularsın.
- Artımlı SfM hattını (başlangıç çifti, PnP, üçgenleme, yerel ve küresel demet ayarı) ve COLMAP'in aşamalarını, çıktılarını ve komutlarını okur; GLOMAP küresel SfM'ini artımlı SfM ile karşılaştırırsın.
- Görsel odometrinin kaymasını türetir, ORB-SLAM3'ün iş parçacıklarını, Sim(3) ile döngü kapatmayı ve IMU ile ölçeğin gözlenebilirliğini anlatır, Umeyama hizalamasını ispatlar, ATE ve RPE'yi NumPy ile yazarsın.
- 200 karelik videoda COLMAP ve görsel odometriyi aynı ölçümle karşılaştırır, ATE RMSE, RPE, aşama süreleri ve yeniden projeksiyon hatasını ölçer, izleme kaybını çözümler, sonuçları README'ye aktarırsın.

## Bu derste

- Konu 1: Klasik optik akış: Lucas-Kanade ve Horn-Schunck
- Konu 2: Demet ayarı ve seyrek çözüm
- Konu 3: Hareketten yapı ve COLMAP
- Konu 4: Görsel SLAM ve ORB-SLAM3
- Konu 5: Proje: 200 karelik videoda COLMAP ve ORB-SLAM3

## Konu 1: Klasik optik akış: Lucas-Kanade ve Horn-Schunck

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0006](0006-gradyan-kenar-ve-kose-tespiti.html)): Bir penceredeki bütün gradyanlar aynı *n* yönündedir. Yapı tensörü *M*'nin özdeğerleri nedir? Hangi yönde kaydırma fark üretmez?

**Soru 2.** Soru 2 ([Ders 0007](0007-fourier-ornekleme-ve-piramitler.html)): Gauss piramidinde bir seviye aşağı inerken neden önce düzgünleştirip sonra her ikinci pikseli alırız? 3. seviyede 1 piksel, tam çözünürlükte kaç piksele karşılık gelir?

**Soru 3.** Soru 3 ([Ders 0019](0019-stereo-eslesme-blok-ve-sgm.html)): SGM enerjisi hangi iki terimden oluşur? Düzgünlük terimi neden gereklidir?

### Neden gerekli

Optik akış (optical flow), iki kare arasında her pikselin görüntüdeki yer değiştirmesidir. Stereo eşleme (Ders 0019) aramayı tek boyuta indirmişti. Optik akışta kamera ve nesneler serbestçe hareket eder; arama iki boyutludur ve epipolar kısıt yoktur.

- **İzleme.** Görsel odometri ve SLAM ön ucu noktaları kareden kareye izler ([Ders 0024](0024-gorsel-slam-ve-orb-slam3.html)). KLT izleyicisi bu işi tanımlayıcı hesaplamadan yapar; 640×480 karede yüzlerce noktayı milisaniyeler içinde izler.
- **Hareket tespiti.** Sabit güvenlik kamerasında arka planın akışı sıfıra yakındır. Akış büyüklüğü eşiği hareketli insanı ve aracı ayırır (kod 11. bölüm).
- **Video işleme.** Çok kareli hareket kestirimi, video gürültü giderme ve satır aralamayı giderme akışı kullanır (SZ §8.4.1-8.4.3).
- **Öğrenilmiş akışın temeli.** RAFT ([Ders 0029](0029-raft-optik-akis.html)) akışı yinelemeyle iyileştirir ve sonucu uç nokta hatasıyla (EPE) ölçer. Bu dersin yinelemeli güncelleme, kabadan inceye arama ve EPE kavramları orada aynen geçer.
- **Hatanın kaynağını bilmek.** Akış yöntemleri dokusuz bölgede, nesne sınırında, örtülmede ve ışık değişiminde yanılır. Hangi varsayımın nerede bozulduğunu bilen mühendis doğru yöntemi ve doğru denetimi seçer.

Bu derste kamera karesi yerine OpenCV örnekleri (`building.jpg`, `vtest.avi`) ve TUM RGB-D `freiburg1_xyz` dizisinin ilk 31 karesi kullanılır. Doğruluk ölçümü için gerçek akışı bilinen sentetik görüntüler kurulur.

### Sezgi

Bir pikselin parlaklığı bir sonraki karede de aynı kalsın. Piksel nereye gitti? Bir piksel tek bir sayı verir; bilinmeyen ise iki tanedir: yatay hız *u* ve dikey hız *v*. Tek pikselden yalnız bir doğru elde edilir: (*u*, *v*) bu doğrunun üzerindeki herhangi bir nokta olabilir. Bu kısıt doğrusudur (constraint line).

Küçük bir delikten (açıklık, aperture) düz bir kenara bak. Kenar sağa kaysa da, yukarı-sağa kaysa da delikte aynı görüntü değişir: yalnız kenara dik bileşeni görürsün. Bu açıklık sorunudur (aperture problem). Şekil 1 iki yüzü birlikte gösterir.

![Açıklık sorunu ve hız düzleminde kısıt doğruları](gorsel/k1-sek-01.png)

*Şekil 1. Solda: açıklıktan bakınca düz kenarın yalnız dik hareketi görülür (HS Şekil 1; SZ Şekil 8.3b). Sağda: bir pikselin kısıtı (*u*, *v*) düzleminde bir doğrudur; doğru ∇*I*'ya diktir. Doğrunun orijine en yakın noktası normal akıştır. Gradyanı farklı yönde olan ikinci bir piksel ikinci bir doğru verir; iki doğrunun kesişimi tek çözümdür. Lucas-Kanade bu fikri bir penceredeki bütün piksellerle en küçük kareler olarak kurar.*

İki çözüm yolu vardır. Birincisi: bir penceredeki bütün piksellerin aynı hareket ettiğini varsay. Pencerede farklı yönlü gradyan varsa doğrular tek noktada kesişir. Bu Lucas-Kanade yöntemidir (yerel, seyrek ya da yoğun). İkincisi: akışın her yerde yavaş değiştiğini varsay ve bütün görüntüyü birlikte çöz. Kenardaki bilgi düz bölgeye yayılır. Bu Horn-Schunck yöntemidir (küresel, yoğun).

Üçüncü bir sorun büyüklüktür. Tek adımlı doğrusallaştırma 1-2 piksele kadar iyidir; ötesinde yineleme gerekir (SZ §8.1.3). Yineleme menzili kodda 4 piksele çıkar; daha büyük harekette piramit gerekir. 15 piksellik hareketi bulmak için görüntü küçültülür: 8 kat küçük görüntüde hareket 2 piksele iner. Kaba seviyede bulunan akış bir üst seviyeye ikiyle çarpılıp taşınır ve orada düzeltilir.

### Matematik: adım adım

**Gösterim.** *I*₀ ve *I*₁ ardışık iki gri karedir; kare aralığı zaman birimidir (*δt* = 1). **x** = (*x*, *y*)ᵀ piksel konumudur. Akış **u** = (*u*, *v*)ᵀ'dir ve şu kuralla tanımlanır: *I*₁(**x** + **u**) = *I*₀(**x**). `I_x, I_y` uzamsal türev, *I*ₜ zamansal türevdir. `∇I = (I_x, I_y)^T`. *M* yapı tensörüdür (Ders 0006). Piramit seviyesi *s* ile gösterilir (*s* = 0 tam çözünürlük); *L* harfi kayıp için ayrıldığından seviye için kullanılmaz. *α* bu derste Horn-Schunck'ın düzgünlük ağırlığıdır. Kaynak kısaltmaları: SZ Szeliski 2010, BM Baker ve Matthews 2004, HS Horn ve Schunck 1980 (MIT AI Memo 572; bölüm numaraları memonun). Kod çıktısında ondalık ayırıcı noktadır; metinde virgüldür.

#### 1. Hareket alanı ile optik akış

![Türetme kartı: 1. Hareket alanı ile optik akış](gorsel/k1-tur-01.png)

*Türetme kartı: Hareket alanı ile optik akış (adımlar numaralı).*

#### 2. Parlaklık sabitliği ve kısıt denkleminin türetmesi

**Varsayım 1 (parlaklık sabitliği, brightness constancy).** Desendeki bir noktanın parlaklığı hareket boyunca değişmez (HS §4; Ek A):

![Formül: I(x + \delta x,\ y + \delta y,\ t + \delta t) = I(x, y, t).](gorsel/k1-form-01.png)

![Türetme kartı: 2. Parlaklık sabitliği ve kısıt denkleminin türetmesi](gorsel/k1-tur-02.png)

*Türetme kartı: Parlaklık sabitliği ve kısıt denkleminin türetmesi (adımlar numaralı).*

#### 3. Açıklık sorunu

![Türetme kartı: 3. Açıklık sorunu](gorsel/k1-tur-03.png)

*Türetme kartı: Açıklık sorunu (adımlar numaralı).*

#### 4. Lucas-Kanade: pencerede en küçük kareler ve normal denklemler

**Varsayım 4 (yerel sabit akış).** **x**'in çevresindeki *N* piksellik *W* penceresinde akış sabittir. Her **x**ᵢ ∈ *W* için bir kısıt denklemi yaz. *N* denklem, 2 bilinmeyen. Gürültü yüzünden hepsi birden sağlanmaz; kare artık toplamını en küçük yap (SZ 8.35, artık `e_i = I_(t,i)`):

![Formül: E(u, v) = \sum_{i=1}^{N} w_i \big( I_{x,i}\, u + I_{y,i}\, v + I_{t,i} \big)^2 .](gorsel/k1-form-02.png)

![Türetme kartı: 4. Lucas-Kanade: pencerede en küçük kareler ve normal denklemler](gorsel/k1-tur-04.png)

*Türetme kartı: Lucas-Kanade: pencerede en küçük kareler ve normal denklemler (adımlar numaralı).*

#### 5. Çözülebilirlik koşulu ve köşelerin iyi izlenmesi

![Türetme kartı: 5. Çözülebilirlik koşulu ve köşelerin iyi izlenmesi](gorsel/k1-tur-05.png)

*Türetme kartı: Çözülebilirlik koşulu ve köşelerin iyi izlenmesi (adımlar numaralı).*

#### 6. Yinelemeli Lucas-Kanade ve yoğun uygulama

![Türetme kartı: 6. Yinelemeli Lucas-Kanade ve yoğun uygulama](gorsel/k1-tur-06.png)

*Türetme kartı: Yinelemeli Lucas-Kanade ve yoğun uygulama (adımlar numaralı).*

#### 7. Piramitli Lucas-Kanade ve büyük hareket

![Türetme kartı: 7. Piramitli Lucas-Kanade ve büyük hareket](gorsel/k1-tur-07.png)

*Türetme kartı: Piramitli Lucas-Kanade ve büyük hareket (adımlar numaralı).*

![Piramitli LK: kabadan inceye akış tahmini](gorsel/k1-sek-02.png)

*Şekil 2. Piramitli LK. En kaba seviyede hareket küçüktür; LK onu çözer. Tahmin ikiyle çarpılıp bir alt seviyeye taşınır; orada yalnız küçük bir düzeltme kalır. Ok uzunlukları seviye ölçeğindedir: aynı hareket seviye 2'de dörtte bir boyludur.*

#### 8. KLT izleyici: Shi-Tomasi noktaları ve ileri-geri denetimi

![Türetme kartı: 8. KLT izleyici: Shi-Tomasi noktaları ve ileri-geri denetimi](gorsel/k1-tur-08.png)

*Türetme kartı: KLT izleyici: Shi-Tomasi noktaları ve ileri-geri denetimi (adımlar numaralı).*

![İleri-geri denetimi: iyi nokta ve örtülen nokta](gorsel/k1-sek-03.png)

*Şekil 3. İleri-geri denetimi. Mavi nokta ileri ve geri izlenince başladığı yere döner. Turuncu nokta *t* + 1'de ön planın arkasına girer; ileri izleme bir yere kilitlenir; geri izleme başka bir yere gider. Aradaki uzaklık eşiği aşar ve nokta atılır.*

#### 9. Horn-Schunck: düzgünlük terimli enerji

**Varsayım 5 (düzgünlük, smoothness).** Komşu noktaların hızları birbirine yakındır; akış neredeyse her yerde yavaş değişir (HS §5). Süreksizlik yalnız örtülme sınırında beklenir. Bunu akış gradyanının karesiyle cezalandır (SZ §8.4: akış türevlerine kare ceza; HS 1981 dergi sürümü). Toplam enerji (SZ 8.70'e düzgünlük eklenmiş hâli):

![Formül: E[u, v] = \iint \Big[ \underbrace{(I_x u + I_y v + I_t)^2}_{\text{veri}} + \alpha^2 \underbrace{\big(u_x^2 + u_y^2 + v_x^2 + v_y^2\big)}_{\text{düzgünlük}} \Big]\, dx\, dy .](gorsel/k1-form-03.png)

*u*ₓ = ∂*u*/∂*x* vb. *α*² iki terimin göreli ağırlığıdır. Memo §5 düzgünlüğü Laplace'ın karesiyle tanımlar. Memo §9 ayrık enerjiyi `E² = α² E_c² + E_b²`, `E_b = E_x u + E_y v + E_t`, `E_c² = (ū − u)² + (v̄ − v)²`. diye yazar. §9'daki `E_c²` terimi *ū* sabit sayılarak türetilir ve Bölüm 10'daki denklemin aynısını verir. (Memo parlaklığa *E* der; bu derste *I*.)

#### 10. Euler-Lagrange denklemlerinin türetmesi

Enerji bir fonksiyoneldir: girdisi bir işlevdir (*u*(*x*, *y*), *v*(*x*, *y*)). En küçüğünde küçük her bozulma enerjiyi birinci mertebede değiştirmez. İntegrandı `F(u, v, u_x, u_y, v_x, v_y)` diye yaz.

![Türetme kartı: 10. Euler-Lagrange denklemlerinin türetmesi](gorsel/k1-tur-09.png)

*Türetme kartı: Euler-Lagrange denklemlerinin türetmesi (adımlar numaralı).*

#### 11. Kapalı güncelleme ve Jacobi yinelemesi

![Türetme kartı: 11. Kapalı güncelleme ve Jacobi yinelemesi](gorsel/k1-tur-10.png)

*Türetme kartı: Kapalı güncelleme ve Jacobi yinelemesi (adımlar numaralı).*

![Horn-Schunck güncellemesinin geometrisi](gorsel/k1-sek-04.png)

*Şekil 4. Horn-Schunck güncellemesi (HS Şekil 4). Yeni akış, komşu ortalamasından kısıt doğrusuna inen dik doğrunun üzerindedir. *α*² = 0 iken tam izdüşümdür (mavi nokta); `α² > 0` iken yolun bir kısmında durur (turuncu ok). Sayılar elle örneğin Adım 3'ündendir.*

#### 12. Düzgünlük ağırlığının etkisi

- **Küçük *α*².** Veri baskındır. Her piksel kendi kısıt doğrusuna yakın durur; teğet bileşen yalnız zayıf düzgünlükle belirlenir. Gürültü akışa doğrudan geçer. Kod 7. bölüm: *α*² = 1'de iç bölge EPE 0,445.
- **Büyük *α*².** Düzgünlük baskındır. Akış nesne sınırının üzerinden düzgünleşir; iki farklı hareket birbirine karışır. Kod: *α*² = 10 000'de sınır bandında EPE 2,49 (*α*² = 100'de 1,54).
- **Seçim kuralı.** HS §10: *α*², `I_x^2 + I_y^2` kestirimindeki beklenen gürültüye kabaca eşit olmalıdır. *α*² yalnız gradyanı küçük bölgede belirgin rol oynar; orada gürültülü türevlerin yol açacağı rastgele düzeltmeleri engeller. *α*²'nin birimi parlaklık karesidir: görüntüyü 0-255'ten 0-1'e ölçeklersen aynı sonuç için *α*²'yi 255²'ye böl (alıştırma 2).
- **Kuadratik cezanın sınırı.** |∇*u*|² cezası sınırdaki sıçramayı çok pahalı sayar ve yayar. SZ §8.4: sağlam cezalar (L1, toplam değişim, TV) ve yöne bağlı düzgünlük sınırları daha iyi korur. Bu ders klasik kuadratik biçimde kalır.

#### 13. Kabadan inceye Horn-Schunck

Kısıt denklemi doğrusallaştırmadır; HS de büyük harekette bozulur (kod 2. bölüm: tek seviye HS, (7,3; −4,6) kaymasında (8,6 piksel) 9,22 EPE). Çözüm LK ile aynıdır. Her seviyede *I*₁'i önceki akış **u**₀ ile bük: *Ĩ*₁(**x**) = *I*₁(**x** + **u**₀). Türevleri *I*₀ ile *Ĩ*₁ arasında al. Kısıt **u**₀ çevresinde doğrusallaşır: `I_x (u − u_0) + I_y (v − v_0) + Ĩ_t = 0`, yani `I_x u + I_y v + (Ĩ_t − I_x u_0 − I_y v_0) = 0`. Jacobi aynen çalışır; *I*ₜ'nin yerine parantezdeki terim gelir ve düzgünlük toplam akışa uygulanır. Kod: 4 seviyede üç kaymada da EPE 0,107-0,122. Tek seviye küçük kaymada (0,020) daha iyidir: bükmedeki iki doğrusal ara değer hatası ortalama 1,22 DN'dir ve HS bu hatayı piksel piksel akışa taşır; LK ise 225 pikselin üzerinden ortalar.

#### 14. Yoğun akış için Farnebäck yöntemi

OpenCV belgesi `calcOpticalFlowFarneback` için Farnebäck'ın polinom açılımı makalesini (2003) kaynak gösterir. Kaynak notunda bu makale yoktur; fikir aşağıda baştan türetilir.

![Türetme kartı: 14. Yoğun akış için Farnebäck yöntemi](gorsel/k1-tur-11.png)

*Türetme kartı: Yoğun akış için Farnebäck yöntemi (adımlar numaralı).*

#### 15. Renk çarkı ile görselleştirme

Akış iki bileşenlidir; tek bir gri görüntüyle çizilmez. Renk çarkında yön ton (hue), büyüklük doygunluktur (saturation). Ton = atan2(*v*, *u*), doygunluk = min(|**u**|/*u*ₘₐₓ, 1), parlaklık sabit. Beyaz sıfır akıştır. Aynı *u*ₘₐₓ ile çizilen iki harita doğrudan karşılaştırılır. Görüntü ekseninde *y* aşağı baktığı için `v > 0` aşağı harekettir; çarkın kendisi de aynı eksenle çizilmelidir (kod `akis_renk`; Şekil 5 sağ alt).

#### 16. Hata ölçütleri: uç nokta hatası ve açısal hata

![Türetme kartı: 16. Hata ölçütleri: uç nokta hatası ve açısal hata](gorsel/k1-tur-12.png)

*Türetme kartı: Hata ölçütleri: uç nokta hatası ve açısal hata (adımlar numaralı).*

#### 17. Sabit kamerada akış büyüklüğü eşiğiyle hareket tespiti

![Türetme kartı: 17. Sabit kamerada akış büyüklüğü eşiğiyle hareket tespiti](gorsel/k1-tur-13.png)

*Türetme kartı: Sabit kamerada akış büyüklüğü eşiğiyle hareket tespiti (adımlar numaralı, sonuç kutusu en altta).*

### Elle örnek

Küçük sayılarla her ara sonuç. Kod 1. bölüm aynı sayıları üretir.

#### Adım 1: beş pikselde Lucas-Kanade

Pencerede beş piksel var; ağırlıklar 1. Gradyanlar `(I_x, I_y)`: (1, 0), (0, 1), (1, 1), (2, −1), (1, 2). Gerçek akış (1; −0,5). *I*ₜ'yi kısıt tam sağlansın diye kur: `I_t = −(I_x·1 + I_y·(−0,5))`.

- ***I*ₜ:** −(1 − 0) = −1; −(0 − 0,5) = 0,5; −(1 − 0,5) = −0,5; −(2 + 0,5) = −2,5; −(1 − 1) = 0.
- **Σ *I*ₓ²** = 1 + 0 + 1 + 4 + 1 = 7. **`Σ I_y^2`** = 0 + 1 + 1 + 1 + 4 = 7. **`Σ I_x I_y`** = 0 + 0 + 1 − 2 + 2 = 1.
- **Σ *I*ₓ*I*ₜ** = −1 + 0 − 0,5 − 5 + 0 = −6,5. **`Σ I_y I_t`** = 0 + 0,5 − 0,5 + 2,5 + 0 = 2,5.
- **Sistem:** `M = [[7, 1], [1, 7]]`, **b** = −(−6,5; 2,5) = (6,5; −2,5). det *M* = 49 − 1 = 48.
- **Çözüm:** *u* = (7·6,5 − 1·(−2,5))/48 = (45,5 + 2,5)/48 = 1. *v* = (7·(−2,5) − 1·6,5)/48 = (−17,5 − 6,5)/48 = −0,5. Gerçek akış bulundu.
- **Özdeğerler:** *λ* = 7 ± √(0 + 1) = 8 ve 6 (Ders 0006 kapalı formülü). İkisi de büyük ve yakın: iyi koşullu (*λ*₁/*λ*₂ = 1,33).

#### Adım 2: açıklık

Üç piksel, gradyanlar hep aynı yönde: (1, 1), (2, 2), (−1, −1). *I*ₜ = (−1, −2, 1). Her pikselin kısıtı *u* + *v* = 1'dir (ilkinde *u* + *v* − 1 = 0; ikincisinde 2*u* + 2*v* − 2 = 0; üçüncüsünde −*u* − *v* + 1 = 0).

- `M = [[1 + 4 + 1, 1 + 4 + 1], [6, 6]] = [[6, 6], [6, 6]]`. det *M* = 36 − 36 = 0. Özdeğerler 12 ve 0.
- Sistem tekildir; *u* + *v* = 1 doğrusunun her noktası çözümdür. En küçük normlu çözüm (sözde ters) doğrunun orijine en yakın noktasıdır: normal akış −*I*ₜ∇*I*/|∇*I*|² ilk pikselde 1·(1, 1)/2 = (0,5; 0,5).

#### Adım 3: Horn-Schunck tek adım

Bir piksel: *I*ₓ = 2, `I_y = 1`, *I*ₜ = −3. Komşu ortalaması (*ū*, *v̄*) = (0,5; 0).

- **Artık:** *ρ* = 2·0,5 + 1·0 − 3 = −2. `I_x^2 + I_y^2 = 5`.
- ***α*² = 1:** *D* = 6, *ρ*/*D* = −0,3333. *u* = 0,5 − 2(−0,3333) = 1,1667. *v* = 0 − 1(−0,3333) = 0,3333. Yeni kısıt artığı 2·1,1667 + 0,3333 − 3 = −0,3333; formül *ρα*²/*D* = −2/6 = −0,3333 ile aynı.
- ***α*² = 0:** *D* = 5, *ρ*/*D* = −0,4. *u* = 0,5 + 0,8 = 1,3, *v* = 0,4. Artık 2,6 + 0,4 − 3 = 0: dik izdüşüm (Şekil 4).

#### Adım 4: 1B yinelemeli LK

*I*₀(*x*) = *x*², *I*₁(*x*) = (*x* − 1)²: gerçek kayma 1. Tek piksel *x*₀ = 2. Gradyan şablondan: *I*₀′(2) = 4 (SZ 8.43). Güncelleme Δ*u* = −*e*/4.

- **1:** *e* = *I*₁(2) − *I*₀(2) = 1 − 4 = −3. *u* = 0,75.
- **2:** *e* = *I*₁(2,75) − 4 = 1,75² − 4 = 3,0625 − 4 = −0,9375. Δ*u* = 0,234375. *u* = 0,984375.
- **3:** *e* = 1,984375² − 4 = 3,937744 − 4 = −0,062256. Δ*u* = 0,015564. *u* = 0,999939.
- **4:** *e* = −0,000244; *u* = 1,000000.

Tek adım (0,75) Taylor yüzünden eksik kalır. Yineleme hatayı her adımda kabaca karesine indirir; dört adımda kayma bulunur.

#### Adım 5: Farnebäck, bir boyutta

*f*₁(*x*) = 2*x*² + 3*x* + 1. *d* = 1,5 kaydır: *f*₂(*x*) = 2(*x* − 1,5)² + 3(*x* − 1,5) + 1 = 2*x*² − 6*x* + 4,5 + 3*x* − 4,5 + 1 = 2*x*² − 3*x* + 1. Katsayılar: *a* = 2, *b*₁ = 3, *b*₂ = −3. Formül: *d* = −(*b*₂ − *b*₁)/(2*a*) = −(−6)/4 = 1,5. Kod, *x* = −3…3'teki örneklerden `polyfit` ile aynı katsayıları bulur ve 1,5'i verir.

#### Adım 6: EPE ve açısal hata

Kestirim (1,1; −0,4), gerçek (1; −0,5).

- **EPE:** √(0,1² + 0,1²) = √(0,02) = 0,1414 piksel.
- **AE:** pay 1,1·1 + (−0,4)(−0,5) + 1 = 2,3. Normlar √(1,21 + 0,16 + 1) = √(2,37) = 1,5395 ve √(1 + 0,25 + 1) = 1,5. Kosinüs 2,3/2,3092 = 0,99601. Açı arccos(0,99601) = 0,0894 rad = 5,12°.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-4/kod/0021_optik_akis.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0021_optik_akis.py` (Windows konsolunda `PYTHONUTF8=1` ile; aksi hâlde Yunan harfleri yazdırılamaz). Yalnız CPU, bu makinede 25-30 saniye. Tohum sabit (`default_rng` 0, 1, 2), `cv2.setNumThreads(1)`. Ortam: Python 3.12, NumPy 2.5.5, OpenCV contrib 5.1.0, Matplotlib 3.11.2. Girdi: `asama-4/veri/opencv/building.jpg`, `vtest.avi`; `asama-4/veri/tum/rgbd_dataset_freiburg1_xyz/rgb/` ilk 31 kare. Dosya yoksa kod indirme adresini yazar ve durur.

**Sentetik görüntüler.** `doku` beyaz gürültüyü Fourier alanında Gauss ile süzer: periyodik ve bant sınırlı bir doku çıkar. `fourier_kaydir` onu faz çarpımıyla alt piksel kaydırır; periyodik bant sınırlı sinyalde bu kaydırma kesindir; gerçek akış tam bilinir. `u8` sonucu 8 bite nicemler (kameradaki gibi ±0,5 DN). `iki_hareket`: arka plan (3,2; 1,1), 50 piksel yarıçaplı disk (−4,1; 2,6) kayar; arka planda 50×50 dokusuz kare vardır. Değerlendirme bölgeleri: iç, sınır (disk kenarına 6 piksel), dokusuz (karenin 8 piksel içi), örtülü (arka planın *I*₁'de disk altında kalan kısmı). Görüntü kenarından 16 piksel değerlendirme dışıdır.

**Yardımcı işlevler.**

- `bilinear(I, x, y)`: dört komşunun ağırlıklı ortalaması. `x0 = floor(x)`, `fx = x - x0`; önce satır boyunca, sonra sütun boyunca doğrusal ara değer. Koordinat görüntü dışındaysa kenara kırpılır.
- `gradyan(I)`: merkezî fark (*I*[*x* + 1] − *I*[*x* − 1])/2; ilk ve son sütunda tek yönlü fark.
- `kutu_toplam(a, r)`: (2*r* + 1)² pencere toplamı; iki `cumsum` ile integral görüntü ve dört okuma (Ders 0005). Kenarda tekrar.
- `piramit(I, n)`: ayrılabilir [1, 4, 6, 4, 1]/16 süzgeci (önce yatay, sonra dikey), sonra `[::2, ::2]`. Seviye *s*'nin (*i*, *j*) pikseli seviye 0'ın (2ˢ*i*, 2ˢ*j*) pikselidir; bu yüzden üst seviyeye taşıma *u*ₛ(**x**) = 2*u*ₛ₊₁(**x**/2) ile yapılır.
- `ozdeger_min(a, b, c)`: (*a* + *c*)/2 − √(((*a* − *c*)/2)² + *b*²) (Ders 0006).
- `epe`, `acisal`: Bölüm 16'nın iki formülü; `arccos` girdisi [−1, 1]'e kırpılır (yuvarlama 1'i aşabilir).
- `lk_yogun`: Bölüm 6'nın doğru yoğun güncellemesi. Her seviyede *M*'nin üç elemanı (`a, b, c`) bir kez bulunur; `gecerli` `λ_min/N >` `tau` maskesidir. Her yinelemede: *I*₁ akışla bükülür (`bilinear(B, X + u, Y + v)`), görüntü dışına düşen piksellerde artık 0 alınır, sağ taraf `rx, ry` iki pencere toplamıdır, 2×2 kapalı ters yeni akışı verir. `naif=True` Bölüm 6'nın yanlış sürümüdür; yalnız karşılaştırma içindir.
- `lk_seyrek`: piramitli seyrek LK; Bölüm 7'nin **g**, **d** düzeni. Bütün noktalar birlikte işlenir: `X, Y` (*N*, 225) boylu pencere koordinatlarıdır. Şablon yaması `T` ve gradyanlar `jx, jy` seviye başına bir kez örneklenir. `aktif` maskesi `|Δd| < ε` olan noktayı durdurur. Dönüş: akış ve seviye 0'daki *λ*ₘᵢₙ/*N*.
- `hs_turev`: HS §7'nin küp türevleri. `kup(E, di, dj)` küpün (*i* + *di*, *j* + *dj*) köşesini bütün görüntü için dilimler; dört farkın ortalaması alınır.
- `ortalama`: HS §8'in *ū*'su; `LAP` çekirdeği, kenarda tekrar (Neumann).
- `hs_jacobi`: Bölüm 11'in yinelemesi. `u0, v0` verilirse *I*ₜ yerine `I_t − I_x u_0 − I_y v_0` kullanılır (Bölüm 13). `kayit` sözlüğü istenen yinelemelerde HS §9 sisteminin artığını yazar.
- `hs_piramit`: Bölüm 13; her seviyede bir bükme ve 300 Jacobi yinelemesi.
- `akis_renk`: Bölüm 15; ton OpenCV ölçeğinde 0-180'dir, bu yüzden derece 2'ye bölünür.
- `farneback`: `pyr_scale=0.5, levels=4, winsize=15, iterations=3, poly_n=5, poly_sigma=1.1` (OpenCV belgesinin `poly_n=5` için önerdiği değer).

**Bölümler.** 1. elle örnek (1a-1f); 2. sentetik öteleme tablosu; 3. kayma boyu eğrisi; 4. açıklık; 5. çözülebilirlik; 6. seyrek LK ve ileri-geri; 7. HS yakınsaması ve *α*² taraması; 8. renk çarkı; 9. parlaklık değişimi; 10. TUM KLT; 11. hareket tespiti.

```
"""Ders 0021 — Klasik optik akış: Lucas-Kanade ve Horn-Schunck.

Bölümler:
  1. Elle örnek: 5 pikselde LK, açıklık, HS tek adım, 1B yinelemeli LK, Farnebäck 1B, EPE ve açısal hata
  2. Sentetik öteleme: NumPy LK (tek adım, yinelemeli, piramitli), HS, cv2 Farnebäck, EPE tablosu
  3. Büyük hareket: kayma boyuna göre EPE (tek seviye / piramit)
  4. Açıklık sorunu: tek yönlü doku; λmin ≈ 0 ve normal akış
  5. Çözülebilirlik: building.jpg ötelemesi; λmin dilimine göre EPE
  6. Seyrek LK ve KLT: NumPy piramitli seyrek LK ile cv2.calcOpticalFlowPyrLK; ileri-geri denetimi
  7. Horn-Schunck: Jacobi yakınsaması, Euler-Lagrange artığı, α² taraması, dokusuz bölgenin dolması
  8. Renk çarkı: iki hareketli sahnede gerçek akış, LK, HS, Farnebäck
  9. Parlaklık değişimi: hareket yokken optik akış (hareket alanı ≠ optik akış)
 10. KLT, TUM fr1_xyz ilk 30 kare (hareketli kamera)
 11. Sabit kamerada hareket tespiti: vtest.avi, Farnebäck büyüklüğü eşiği
Yalnız CPU. Tohum sabit. Akış kuralı: I1(x + u, y + v) = I0(x, y).
"""
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

KOK = Path(__file__).resolve().parent
VERI = KOK.parent / "veri"
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
cv2.setRNGSeed(0)
cv2.setNumThreads(1)                       # süre ve sonuç her çalıştırmada aynı olsun


def baslik(s):
    print(f"\n=== {s} ===")


def denetim(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")


# ---------------------------------------------------------------- temel araçlar
def bilinear(I, x, y):
    """I'yi (x, y) gerçel konumlarında iki doğrusal ara değerle örnekle; kenar tekrarı."""
    H, W = I.shape
    x = np.clip(x, 0, W - 1)
    y = np.clip(y, 0, H - 1)
    x0 = np.minimum(np.floor(x).astype(int), W - 2)
    y0 = np.minimum(np.floor(y).astype(int), H - 2)
    fx, fy = x - x0, y - y0
    a = I[y0, x0] * (1 - fx) + I[y0, x0 + 1] * fx
    b = I[y0 + 1, x0] * (1 - fx) + I[y0 + 1, x0 + 1] * fx
    return a * (1 - fy) + b * fy


def gradyan(I):
    """Merkezî fark: Ix = (I[x+1] - I[x-1]) / 2; kenarda tek yönlü fark."""
    Ix = np.empty_like(I)
    Iy = np.empty_like(I)
    Ix[:, 1:-1] = (I[:, 2:] - I[:, :-2]) / 2
    Ix[:, 0], Ix[:, -1] = I[:, 1] - I[:, 0], I[:, -1] - I[:, -2]
    Iy[1:-1] = (I[2:] - I[:-2]) / 2
    Iy[0], Iy[-1] = I[1] - I[0], I[-1] - I[-2]
    return Ix, Iy


def kutu_toplam(a, r):
    """(2r+1)x(2r+1) pencere toplamı; integral görüntü (Ders 0005), kenar tekrarı."""
    k = 2 * r + 1
    p = np.pad(a, r, mode="edge")
    c = np.zeros((p.shape[0] + 1, p.shape[1] + 1))
    c[1:, 1:] = p.cumsum(0).cumsum(1)
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def piramit(I, n):
    """Gauss piramidi (Ders 0007): 5 dokunuşlu ikiterimli süzgeç [1 4 6 4 1]/16, sonra [::2, ::2]."""
    g = np.array([1, 4, 6, 4, 1]) / 16
    seviyeler = [I]
    for _ in range(n - 1):
        a = np.pad(seviyeler[-1], 2, mode="reflect")
        a = sum(g[i] * a[:, i:i + a.shape[1] - 4] for i in range(5))       # yatay
        a = sum(g[i] * a[i:i + a.shape[0] - 4] for i in range(5))          # dikey
        seviyeler.append(a[::2, ::2])
    return seviyeler


def ozdeger_min(a, b, c):
    """[[a, b], [b, c]] simetrik matrisin küçük özdeğeri (Ders 0006, Bölüm 8)."""
    return (a + c) / 2 - np.sqrt(((a - c) / 2) ** 2 + b ** 2)


def epe(u, v, ug, vg, m):
    """Uç nokta hatası: |(u, v) - (ug, vg)|, maske m içinde ortalama."""
    return float(np.sqrt((u - ug) ** 2 + (v - vg) ** 2)[m].mean())


def acisal(u, v, ug, vg, m):
    """Açısal hata (derece): (u, v, 1) ile (ug, vg, 1) arasındaki açı, maske içinde ortalama."""
    c = (u * ug + v * vg + 1) / np.sqrt((u * u + v * v + 1) * (ug * ug + vg * vg + 1))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1)))[m].mean())


# ---------------------------------------------------------------- Lucas-Kanade (yoğun)
def lk_yogun(I0, I1, r=7, n_seviye=4, n_yineleme=10, tau=0.5, naif=False):
    """Her piksel için piramitli, yinelemeli LK. Gradyan şablondan (I0) alınır: SZ (8.43).
    tau: λmin / N eşiği (N = pencere piksel sayısı); altında güncelleme yapılmaz.
    naif=True: komşu pikselin kendi akışıyla bükülmüş artığı doğrudan toplanır (yanlış; ders Matematik 6. bölüm)."""
    P0, P1 = piramit(I0, n_seviye), piramit(I1, n_seviye)
    N = (2 * r + 1) ** 2
    u = v = None
    for s in range(n_seviye - 1, -1, -1):                 # kabadan inceye
        A, B = P0[s], P1[s]
        H, W = A.shape
        Y, X = np.mgrid[0:H, 0:W].astype(float)
        if u is None:
            u, v = np.zeros((H, W)), np.zeros((H, W))
        else:                                             # u_s(x) = 2 u_{s+1}(x / 2)
            u, v = 2 * bilinear(u, X / 2, Y / 2), 2 * bilinear(v, X / 2, Y / 2)
        Ix, Iy = gradyan(A)
        xx, xy, yy = Ix * Ix, Ix * Iy, Iy * Iy
        a, b, c = kutu_toplam(xx, r), kutu_toplam(xy, r), kutu_toplam(yy, r)   # yapı tensörü M (SZ 8.42)
        gecerli = ozdeger_min(a, b, c) / N > tau
        det = np.where(gecerli, a * c - b * b, 1.0)
        for _ in range(n_yineleme):
            xw, yw = X + u, Y + v
            icte = (xw >= 0) & (xw <= W - 1) & (yw >= 0) & (yw <= H - 1)
            e = np.where(icte, bilinear(B, xw, yw) - A, 0.0)   # e_j = I1(x_j + u_j) - I0(x_j): SZ (8.37)
            if naif:                                      # u_i + M_i^-1 (-Σ_j J_j e_j)
                rx = a * u + b * v - kutu_toplam(Ix * e, r)
                ry = b * u + c * v - kutu_toplam(Iy * e, r)
            else:                                         # e_j(u_i) ≈ e_j(u_j) + J_j·(u_i - u_j)
                rx = kutu_toplam(xx * u + xy * v - Ix * e, r)
                ry = kutu_toplam(xy * u + yy * v - Iy * e, r)
            u = np.where(gecerli, (c * rx - b * ry) / det, u)   # u_i ← M_i^-1 r_i, 2x2 kapalı biçim
            v = np.where(gecerli, (a * ry - b * rx) / det, v)
    return u, v, gecerli


# ---------------------------------------------------------------- Lucas-Kanade (seyrek, Bouguet düzeni)
def lk_seyrek(I0, I1, p, r=7, n_seviye=4, n_yineleme=30, eps=0.01):
    """p: (N, 2) nokta (x, y). Her seviyede g tahmini, d artımı; g_{s-1} = 2 (g_s + d_s)."""
    P0, P1 = piramit(I0, n_seviye), piramit(I1, n_seviye)
    oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
    ox, oy = ox.ravel()[None, :].astype(float), oy.ravel()[None, :].astype(float)
    g = np.zeros_like(p, dtype=float)
    for s in range(n_seviye - 1, -1, -1):
        A, B = P0[s], P1[s]
        Gx, Gy = gradyan(A)
        q = p / 2 ** s                                    # noktanın bu seviyedeki konumu
        X, Y = q[:, :1] + ox, q[:, 1:] + oy               # (N, (2r+1)^2) pencere koordinatı
        T = bilinear(A, X, Y)                             # şablon yaması
        jx, jy = bilinear(Gx, X, Y), bilinear(Gy, X, Y)
        a, b, c = (jx * jx).sum(1), (jx * jy).sum(1), (jy * jy).sum(1)
        det = a * c - b * b
        lmin = ozdeger_min(a, b, c) / X.shape[1]
        d = np.zeros_like(g)
        aktif = det > 1e-9
        for _ in range(n_yineleme):
            e = bilinear(B, X + (g + d)[:, :1], Y + (g + d)[:, 1:]) - T
            bx, by = -(jx * e).sum(1), -(jy * e).sum(1)
            dd = np.stack([(c * bx - b * by), (a * by - b * bx)], 1) / np.where(det > 1e-9, det, 1)[:, None]
            dd[~aktif] = 0
            d += dd
            aktif &= np.hypot(dd[:, 0], dd[:, 1]) >= eps  # durma ölçütü |Δd| < eps (SZ §8.1.3)
            if not aktif.any():
                break
        g = 2 * (g + d) if s > 0 else g + d
    return g, lmin


# ---------------------------------------------------------------- Horn-Schunck
LAP = np.array([[1 / 12, 1 / 6, 1 / 12], [1 / 6, 0, 1 / 6], [1 / 12, 1 / 6, 1 / 12]])   # HS §8, Şekil 3


def hs_turev(E0, E1):
    """HS §7: Ex, Ey, Et, 2x2x2 küpün dört paralel kenarındaki farkların ortalaması.
    Sonuç küp merkezindedir ((H-1)x(W-1)); son satır ve sütun tekrar edilerek HxW yapılır."""
    def kup(E, di, dj):
        return E[di:E.shape[0] - 1 + di, dj:E.shape[1] - 1 + dj]
    Ex = 0.25 * sum(kup(E, i, 1) - kup(E, i, 0) for E in (E0, E1) for i in (0, 1))
    Ey = 0.25 * sum(kup(E, 1, j) - kup(E, 0, j) for E in (E0, E1) for j in (0, 1))
    Et = 0.25 * sum(kup(E1, i, j) - kup(E0, i, j) for i in (0, 1) for j in (0, 1))
    tam = lambda a: np.pad(a, ((0, 1), (0, 1)), mode="edge")
    return tam(Ex), tam(Ey), tam(Et)


def ortalama(u):
    """HS §8: ū = komşuların ağırlıklı ortalaması (yanlar 1/6, köşeler 1/12); kenarda tekrar (∂u/∂n = 0)."""
    p = np.pad(u, 1, mode="edge")
    H, W = u.shape
    return sum(LAP[i, j] * p[i:i + H, j:j + W] for i in range(3) for j in range(3))


def hs_jacobi(Ex, Ey, Et, alfa2, n_yineleme, u0=None, v0=None, kayit=None):
    """HS §12: u^{n+1} = ū^n - Ex (Ex ū^n + Ey v̄^n + Et) / (α² + Ex² + Ey²).
    u0, v0: doğrusallaştırma noktası (piramitte önceki akış); Et yerine Et - Ex u0 - Ey v0 konur."""
    u = np.zeros_like(Ex) if u0 is None else u0.copy()
    v = np.zeros_like(Ex) if v0 is None else v0.copy()
    Et_ = Et if u0 is None else Et - Ex * u0 - Ey * v0
    payda = alfa2 + Ex ** 2 + Ey ** 2
    for k in range(1, n_yineleme + 1):
        ub, vb = ortalama(u), ortalama(v)
        r = (Ex * ub + Ey * vb + Et_) / payda
        u, v = ub - Ex * r, vb - Ey * r
        if kayit is not None and k in kayit:
            ub, vb = ortalama(u), ortalama(v)               # HS §9 doğrusal sisteminin artığı
            Ru = (alfa2 + Ex ** 2) * u + Ex * Ey * v - (alfa2 * ub - Ex * Et_)
            Rv = Ex * Ey * u + (alfa2 + Ey ** 2) * v - (alfa2 * vb - Ey * Et_)
            kayit[k] = float(np.sqrt(Ru ** 2 + Rv ** 2).mean())
    return u, v


def hs_piramit(I0, I1, alfa2, n_seviye=4, n_yineleme=300):
    """Kabadan inceye HS: her seviyede I1 önceki akışla bükülür, toplam akış düzgünleştirilir."""
    P0, P1 = piramit(I0, n_seviye), piramit(I1, n_seviye)
    u = v = None
    for s in range(n_seviye - 1, -1, -1):
        A, B = P0[s], P1[s]
        H, W = A.shape
        Y, X = np.mgrid[0:H, 0:W].astype(float)
        if u is None:
            u, v = np.zeros((H, W)), np.zeros((H, W))
        else:
            u, v = 2 * bilinear(u, X / 2, Y / 2), 2 * bilinear(v, X / 2, Y / 2)
        Bw = bilinear(B, X + u, Y + v)                     # I1(x + u0)
        Ex, Ey, Et = hs_turev(A, Bw)
        u, v = hs_jacobi(Ex, Ey, Et, alfa2, n_yineleme, u, v)
    return u, v


# ---------------------------------------------------------------- sentetik görüntü
def doku(H, W, sigma, tohum):
    """Periyodik, bant sınırlı doku: beyaz gürültü Fourier alanında Gauss ile süzülür."""
    rng = np.random.default_rng(tohum)
    F = np.fft.fft2(rng.standard_normal((H, W)))
    fy, fx = np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None, :]
    T = np.real(np.fft.ifft2(F * np.exp(-2 * np.pi ** 2 * sigma ** 2 * (fx ** 2 + fy ** 2))))
    return 128 + 40 * (T - T.mean()) / T.std()


def fourier_kaydir(T, u, v):
    """Tam alt piksel öteleme: sonuç(x) = T(x - u, y - v). Periyodik bant sınırlı dokuda kesindir."""
    H, W = T.shape
    fy, fx = np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None, :]
    return np.real(np.fft.ifft2(np.fft.fft2(T) * np.exp(-2j * np.pi * (fx * u + fy * v))))


def u8(I):
    """Gerçek kamerada olduğu gibi 8 bite nicemle (±0,5 DN hata), sonra float."""
    return np.clip(np.round(I), 0, 255).astype(np.uint8)


def iki_hareket(H=240, W=320, ub=(3.2, 1.1), uf=(-4.1, 2.6)):
    """Arka plan ub ile, disk biçimli ön plan uf ile kayar. Arka planda dokusuz kare var."""
    Y, X = np.mgrid[0:H, 0:W].astype(float)
    w = np.ones((H, W))
    w[40:90, 30:80] = 0                                    # dokusuz kare (50x50)
    w = cv2.GaussianBlur(w, (0, 0), 3)                     # kenarı yumuşat: Fourier kaymada halka olmasın
    Tb = 128 + (doku(H, W, 2.0, 1) - 128) * w
    Tf = doku(H, W, 1.5, 2)
    cx, cy, R = 200.0, 130.0, 50.0
    disk = lambda dx, dy: np.clip(R - np.hypot(X - cx - dx, Y - cy - dy) + 0.5, 0, 1)
    m0, m1 = disk(0, 0), disk(*uf)
    I0 = Tb * (1 - m0) + Tf * m0
    I1 = fourier_kaydir(Tb, *ub) * (1 - m1) + fourier_kaydir(Tf, *uf) * m1
    on = m0 > 0.5
    ug, vg = np.where(on, uf[0], ub[0]), np.where(on, uf[1], ub[1])
    ortulu = (~on) & (disk(*uf)[np.clip(np.round(Y + ub[1]).astype(int), 0, H - 1),
                                np.clip(np.round(X + ub[0]).astype(int), 0, W - 1)] > 0.5)
    sinir = np.abs(np.hypot(X - cx, Y - cy) - R) <= 6
    duz = np.zeros((H, W), bool)
    duz[48:82, 38:72] = True                               # dokusuz karenin içi (kenardan 8 px içeride)
    kenar = np.zeros((H, W), bool)
    kenar[16:-16, 16:-16] = True                           # görüntü kenarından 16 px payı değerlendirme dışı
    bolge = {"ic": kenar & ~sinir & ~duz & ~ortulu, "sinir": kenar & sinir & ~ortulu,
             "duz": duz, "ortulu": kenar & ortulu}
    return u8(I0), u8(I1), ug, vg, bolge


def akis_renk(u, v, umax):
    """Renk çarkı: ton = yön (atan2), doygunluk = |akış| / umax, parlaklık 255."""
    aci = (np.degrees(np.arctan2(v, u)) % 360) / 2           # OpenCV tonu 0-180
    doy = np.clip(np.hypot(u, v) / umax, 0, 1) * 255
    hsv = np.stack([aci, doy, np.full_like(aci, 255)], -1).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def farneback(I0, I1):
    f = cv2.calcOpticalFlowFarneback(I0, I1, None, pyr_scale=0.5, levels=4, winsize=15,
                                     iterations=3, poly_n=5, poly_sigma=1.1, flags=0)
    return f[..., 0].astype(float), f[..., 1].astype(float)


# ================================================================ 1. Elle örnek
baslik("1. Elle örnek")
G = np.array([[1, 0], [0, 1], [1, 1], [2, -1], [1, 2]], float)        # (Ix, Iy) beş piksel
u_g = np.array([1.0, -0.5])
It = -(G @ u_g) + 0.0                                                      # parlaklık sabitliği tam sağlansın
print("1a. It =", It)
M = G.T @ G
b = -G.T @ It
print("    M =", M.ravel(), " b =", b, " det =", np.linalg.det(M).round(4))
print("    (u, v) = M^-1 b =", np.linalg.solve(M, b), " özdeğerler =", np.linalg.eigvalsh(M))
Ga = np.array([[1, 1], [2, 2], [-1, -1]], float)
Ita = np.array([-1.0, -2.0, 1.0])
Ma = Ga.T @ Ga
print("1b. açıklık: M =", Ma.ravel(), " det =", np.linalg.det(Ma).round(4), " özdeğerler =", np.linalg.eigvalsh(Ma))
print("    sözde ters (en küçük normlu) çözüm =", np.linalg.pinv(Ma) @ (-Ga.T @ Ita))
Ex_, Ey_, Et_, ub_, vb_ = 2.0, 1.0, -3.0, 0.5, 0.0
for a2 in (1.0, 0.0):
    r = (Ex_ * ub_ + Ey_ * vb_ + Et_) / (a2 + Ex_ ** 2 + Ey_ ** 2)
    u1, v1 = ub_ - Ex_ * r, vb_ - Ey_ * r
    print(f"1c. HS tek adım α²={a2:.0f}: r={r:.4f} u={u1:.4f} v={v1:.4f} kısıt artığı={Ex_*u1+Ey_*v1+Et_:.4f}")
f0 = lambda x: x ** 2
f1 = lambda x: (x - 1.0) ** 2                                          # gerçek kayma 1
x0, uk = 2.0, 0.0
for k in range(1, 5):
    e = f1(x0 + uk) - f0(x0)
    uk = uk - e / (2 * x0)                                             # Δu = -e / I0'(x0): SZ (8.43)
    print(f"1d. 1B LK yineleme {k}: e={e:.6f} u={uk:.6f}")
xs = np.arange(-3, 4, dtype=float)
p1 = np.polyfit(xs, 2 * xs ** 2 + 3 * xs + 1, 2)
p2 = np.polyfit(xs, 2 * (xs - 1.5) ** 2 + 3 * (xs - 1.5) + 1, 2)
print("1e. Farnebäck 1B: f1 katsayı", p1.round(4), " f2 katsayı", p2.round(4),
      " d = -(b2-b1)/(2a) =", round(-(p2[1] - p1[1]) / (2 * p1[0]), 4))
m1 = np.ones((1, 1), bool)
print(f"1f. EPE={epe(np.array([[1.1]]), np.array([[-0.4]]), np.array([[1.0]]), np.array([[-0.5]]), m1):.4f}"
      f"  açısal={acisal(np.array([[1.1]]), np.array([[-0.4]]), np.array([[1.0]]), np.array([[-0.5]]), m1):.4f}°")

# ================================================================ 2. Sentetik öteleme
baslik("2. Sentetik öteleme: EPE (piksel) / açısal hata (derece), kenardan 16 px içeride")
H, W = 240, 320
T0 = doku(H, W, 2.0, 0)
ic = np.zeros((H, W), bool)
ic[16:-16, 16:-16] = True
kaymalar = [(0.4, -0.3), (2.6, 1.7), (7.3, -4.6)]
yontemler = {
    "LK 1 seviye, 1 adım": lambda A, B: lk_yogun(A, B, 7, 1, 1)[:2],
    "LK 1 seviye, 10 adım": lambda A, B: lk_yogun(A, B, 7, 1, 10)[:2],
    "LK 4 seviye, 10 adım": lambda A, B: lk_yogun(A, B, 7, 4, 10)[:2],
    "LK 1 seviye, 10 adım, naif": lambda A, B: lk_yogun(A, B, 7, 1, 10, naif=True)[:2],
    "HS 1 seviye (α²=100)": lambda A, B: hs_jacobi(*hs_turev(A, B), 100.0, 500),
    "HS 4 seviye (α²=100)": lambda A, B: hs_piramit(A, B, 100.0),
    "cv2 Farnebäck": lambda A, B: farneback(A.astype(np.uint8), B.astype(np.uint8)),
}
sonuc2 = {}
print(f"  {'yöntem':24s}" + "".join(f"{f'({a}, {b})':>18s}" for a, b in kaymalar))
for ad, fn in yontemler.items():
    satir = []
    for (a, b) in kaymalar:
        A, B = u8(T0).astype(float), u8(fourier_kaydir(T0, a, b)).astype(float)
        t0 = time.perf_counter()
        u, v = fn(A, B)
        sonuc2[(ad, a)] = (epe(u, v, a, b, ic), time.perf_counter() - t0)
        satir.append(f"{epe(u, v, a, b, ic):8.4f} /{acisal(u, v, a, b, ic):7.3f}")
    print(f"  {ad:24s}" + "".join(f"{s:>18s}" for s in satir))
denetim("LK 4 seviye: üç kaymada EPE < 0.05", all(sonuc2[("LK 4 seviye, 10 adım", a)][0] < 0.05 for a, _ in kaymalar))
denetim("HS 4 seviye: üç kaymada EPE < 0.15", all(sonuc2[("HS 4 seviye (α²=100)", a)][0] < 0.15 for a, _ in kaymalar))
denetim("Farnebäck: üç kaymada EPE < 0.1", all(sonuc2[("cv2 Farnebäck", a)][0] < 0.1 for a, _ in kaymalar))
denetim("tek seviye LK (10 adım): (7.3, -4.6) kaymasında EPE > 1", sonuc2[("LK 1 seviye, 10 adım", 7.3)][0] > 1)
denetim("naif yoğun LK: (0.4, -0.3) kaymasında 1 adımdan kötü",
        sonuc2[("LK 1 seviye, 10 adım, naif", 0.4)][0] > sonuc2[("LK 1 seviye, 1 adım", 0.4)][0])
print(f"  süre (s), (2.6, 1.7): " + ", ".join(f"{ad}: {sonuc2[(ad, 2.6)][1]:.2f}" for ad in yontemler))
Yg, Xg = np.mgrid[0:H, 0:W].astype(float)
Tk = fourier_kaydir(T0, 2.6, 1.7)
print(f"  iki doğrusal ara değer hatası: |I1(x + u) - I0(x)| ortalaması "
      f"{np.abs(bilinear(Tk, Xg + 2.6, Yg + 1.7) - T0)[ic].mean():.3f} DN (gerçek u ile, nicemleme yok)")

# ================================================================ 3. Büyük hareket
baslik("3. Kayma boyuna göre EPE (yön 30°)")
boylar = [0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 16]
egriler = {"1 seviye, 1 adım": (1, 1), "1 seviye, 10 adım": (1, 10), "4 seviye, 10 adım": (4, 10)}
egri_deger = {k: [] for k in egriler}
for s in boylar:
    a, b = s * np.cos(np.radians(30)), s * np.sin(np.radians(30))
    A, B = u8(T0).astype(float), u8(fourier_kaydir(T0, a, b)).astype(float)
    for k, (ns, ny) in egriler.items():
        u, v, _ = lk_yogun(A, B, 7, ns, ny)
        egri_deger[k].append(epe(u, v, a, b, ic))
print("  boy      " + "".join(f"{s:>8}" for s in boylar))
for k in egriler:
    print(f"  {k:18s}" + "".join(f"{e:8.3f}" for e in egri_deger[k]))
denetim("1 seviye 10 adım: kayma 1 px'te EPE < 0.05", egri_deger["1 seviye, 10 adım"][2] < 0.05)
denetim("4 seviye: kayma 16 px'e kadar EPE < 0.05", max(egri_deger["4 seviye, 10 adım"]) < 0.05)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for k in egriler:
    ax.semilogy(boylar, egri_deger[k], "o-", label=k)
ax.axhline(0.05, color="gray", ls="--", lw=0.8)
ax.set_xlabel("gerçek kayma boyu (piksel)")
ax.set_ylabel("ortalama EPE (piksel)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0021_buyuk_hareket.png", dpi=110)
plt.close(fig)

# ================================================================ 4. Açıklık
baslik("4. Açıklık sorunu: tek yönlü doku")
Y, X = np.mgrid[0:H, 0:W].astype(float)
n_ = np.array([np.cos(np.radians(30)), np.sin(np.radians(30))])       # gradyan yönü
cizgi = lambda dx, dy: 128 + 60 * np.sin(2 * np.pi * ((X - dx) * n_[0] + (Y - dy) * n_[1]) / 24)
gu = np.array([0.6, -0.5])                                            # gerçek kayma
A, B = cizgi(0, 0), cizgi(*gu)
Ix, Iy = gradyan(A)
sl = (slice(113, 128), slice(153, 168))                               # 15x15 pencere
Mw = np.array([[(Ix * Ix)[sl].sum(), (Ix * Iy)[sl].sum()], [(Ix * Iy)[sl].sum(), (Iy * Iy)[sl].sum()]])
bw = -np.array([(Ix * (B - A))[sl].sum(), (Iy * (B - A))[sl].sum()])
oz = np.linalg.eigvalsh(Mw)
print(f"  özdeğerler: {oz.round(3)}  oran λmin/λmax = {oz[0] / oz[1]:.2e}")
print(f"  gerçek akış {gu}, normal bileşen (u·n) n = {(gu @ n_) * n_}")
print(f"  sözde ters çözüm = {np.linalg.pinv(Mw, rcond=1e-6) @ bw}")
uA, vA, gA = lk_yogun(A, B, 7, 1, 1)
print(f"  lk_yogun geçerli piksel oranı (λmin/N > 0.5): {gA[ic].mean():.4f}")
denetim("λmin/λmax < 1e-3", oz[0] / oz[1] < 1e-3)

# ================================================================ 5. Çözülebilirlik
baslik("5. Çözülebilirlik: building.jpg, kayma (1.3, 0.7), gürültü σn = 2 DN; λmin dilimlerine göre hata")
yol = VERI / "opencv" / "building.jpg"
if not yol.exists():
    raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/building.jpg")
Bg = cv2.imread(str(yol), cv2.IMREAD_GRAYSCALE).astype(float)
Bg = cv2.resize(Bg, (Bg.shape[1] // 2, Bg.shape[0] // 2), interpolation=cv2.INTER_AREA)
Hb, Wb = Bg.shape
Bk = cv2.warpAffine(Bg, np.float64([[1, 0, 1.3], [0, 1, 0.7]]), (Wb, Hb), flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REFLECT)                    # Bk(x) = Bg(x - (1.3, 0.7))
rng = np.random.default_rng(0)
sn = 2.0
A = u8(Bg + sn * rng.standard_normal(Bg.shape)).astype(float)
B = u8(Bk + sn * rng.standard_normal(Bg.shape)).astype(float)
u, v, _ = lk_yogun(A, B, 7, 1, 10, tau=1e-3)                         # tek seviye; eşik çok düşük
Ix, Iy = gradyan(A)
a, b, c = kutu_toplam(Ix * Ix, 7), kutu_toplam(Ix * Iy, 7), kutu_toplam(Iy * Iy, 7)
lm = ozdeger_min(a, b, c) / 225
iz_Minv = (a + c) / np.maximum(a * c - b * b, 1e-9)                  # tr(M^-1)
tahmin = np.sqrt(2 * sn ** 2 * iz_Minv)                              # SZ (8.44): Σ = σ² M^-1; iki karede gürültü → 2σ²
mb = np.zeros_like(A, bool)
mb[20:-20, 20:-20] = True
hata = np.hypot(u - 1.3, v - 0.7)
q = np.quantile(lm[mb], [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1])
print(f"  {Wb}x{Hb}; λmin/N dilim sınırları: {q.round(2)}")
print(f"  {'dilim':>8s}{'ortanca EPE':>13s}{'%90 EPE':>10s}{'RMS hata':>10s}{'(8.44) tahmini':>16s}")
dilimler = []
for i in range(6):
    m_ = mb & (lm >= q[i]) & (lm <= q[i + 1])
    rms = np.sqrt((hata[m_] ** 2).mean())
    dilimler.append((np.median(hata[m_]), np.quantile(hata[m_], .9)))
    print(f"  {['%0-10', '%10-30', '%30-50', '%50-70', '%70-90', '%90-100'][i]:>8s}{dilimler[-1][0]:13.4f}"
          f"{dilimler[-1][1]:10.4f}{rms:10.4f}{np.median(tahmin[m_]):16.4f}")
u0_, v0_, _ = lk_yogun(u8(Bg).astype(float), u8(Bk).astype(float), 7, 1, 10, tau=1e-3)
h0 = np.hypot(u0_ - 1.3, v0_ - 0.7)
ust = mb & (lm >= q[5])
print(f"  gürültüsüz taban (aynı pikseller, %90-100): RMS {np.sqrt((h0[ust] ** 2).mean()):.4f}")
denetim("%90 EPE: en yüksek dilim en düşüğün 1/3'ünden küçük", dilimler[-1][1] < dilimler[0][1] / 3)

# ================================================================ 6. Seyrek LK, KLT ve ileri-geri
baslik("6. Seyrek LK: NumPy ve cv2.calcOpticalFlowPyrLK; ileri-geri denetimi (iki hareketli sahne)")
I0, I1, ug, vg, bolge = iki_hareket()
kenar_maske = np.zeros_like(I0)
kenar_maske[16:-16, 16:-16] = 255                          # pencere görüntü dışına taşmasın
p0 = cv2.goodFeaturesToTrack(I0, maxCorners=400, qualityLevel=0.01, minDistance=7, blockSize=7, mask=kenar_maske)
print(f"  Shi-Tomasi noktası: {len(p0)}")
kr = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
p1, st, err = cv2.calcOpticalFlowPyrLK(I0, I1, p0, None, winSize=(15, 15), maxLevel=3, criteria=kr)
p0r, st2, _ = cv2.calcOpticalFlowPyrLK(I1, I0, p1, None, winSize=(15, 15), maxLevel=3, criteria=kr)
P = p0.reshape(-1, 2).astype(float)
akis_cv = p1.reshape(-1, 2) - P
fb = np.hypot(*(p0r.reshape(-1, 2) - P).T)
akis_np, lmin_np = lk_seyrek(I0.astype(float), I1.astype(float), P, 7, 4, 30, 0.01)
ix, iy = np.round(P[:, 0]).astype(int), np.round(P[:, 1]).astype(int)
gercek = np.stack([ug[iy, ix], vg[iy, ix]], 1)
e_cv = np.hypot(*(akis_cv - gercek).T)
e_np = np.hypot(*(akis_np - gercek).T)
ok = st.ravel() == 1
fark = np.hypot(*(akis_np - akis_cv).T)[ok]
print(f"  durum=1 olan: {ok.sum()} / {len(ok)}")
print(f"  NumPy - cv2 farkı: ortanca {np.median(fark):.4f}, %90'lık {np.quantile(fark, .9):.4f} piksel")
print(f"  ortanca hata: cv2 {np.median(e_cv[ok]):.4f}, NumPy {np.median(e_np[ok]):.4f}")
kotu = e_cv > 1.0
red = (fb > 1.0) | ~ok | (st2.ravel() == 0)
print(f"  gerçek hatası > 1 px olan nokta: {kotu.sum()}; ileri-geri > 1 px ile reddedilen: {red.sum()}")
print(f"  reddedilenlerin kötü olma oranı (kesinlik): {(kotu & red).sum() / max(red.sum(), 1):.3f}; "
      f"kötülerin yakalanma oranı (duyarlık): {(kotu & red).sum() / max(kotu.sum(), 1):.3f}")
print(f"  kabul edilen noktalarda ortanca hata {np.median(e_cv[~red]):.4f}, en büyük {e_cv[~red].max():.4f}")
denetim("NumPy ile cv2 ortanca farkı < 0.05 px", np.median(fark) < 0.05)
denetim("ileri-geri denetimi kötülerin > %80'ini yakalar", (kotu & red).sum() / max(kotu.sum(), 1) > 0.8)

# ================================================================ 7. Horn-Schunck
baslik("7. Horn-Schunck: Jacobi yakınsaması (tek seviye, kayma (0.4, -0.3))")
A, B = u8(T0).astype(float), u8(fourier_kaydir(T0, 0.4, -0.3)).astype(float)
Ex, Ey, Et = hs_turev(A, B)
print(f"  |∇I|² ortancası: {np.median(Ex ** 2 + Ey ** 2):.2f}")
kayit = dict.fromkeys([1, 10, 100, 1000, 5000])
u, v = hs_jacobi(Ex, Ey, Et, 100.0, 5000, kayit=kayit)
for k, r in kayit.items():
    print(f"  yineleme {k:5d}: ortalama |artık| = {r:.3e}")
denetim("artık 5000. yinelemede 1. yinelemenin 1e-3'ünden küçük", kayit[5000] < 1e-3 * kayit[1])

print("\n  α² taraması: iki hareketli sahne, HS 4 seviye, 300 yineleme/seviye (EPE)")
alfalar = [1, 10, 100, 1000, 10000]
tablo = {k: [] for k in ("ic", "sinir", "duz")}
print(f"  {'α²':>8s}{'iç':>9s}{'sınır':>9s}{'dokusuz':>9s}")
hs_akis = {}
for a2 in alfalar:
    u, v = hs_piramit(I0.astype(float), I1.astype(float), float(a2))
    hs_akis[a2] = (u, v)
    d = {k: epe(u, v, ug, vg, bolge[k]) for k in tablo}
    for k in tablo:
        tablo[k].append(d[k])
    print(f"  {a2:8d}{d['ic']:9.4f}{d['sinir']:9.4f}{d['duz']:9.4f}")
uL, vL, gL = lk_yogun(I0.astype(float), I1.astype(float), 7, 4, 10)
print(f"  LK 4 seviye: iç {epe(uL, vL, ug, vg, bolge['ic']):.4f}, sınır {epe(uL, vL, ug, vg, bolge['sinir']):.4f}, "
      f"dokusuz bölgede geçerli piksel oranı {gL[bolge['duz']].mean():.3f}")
en_iyi = alfalar[int(np.argmin(tablo["ic"]))]
denetim("dokusuz bölgede HS (α²=1000) EPE < 0.5", tablo["duz"][3] < 0.5)
denetim("α² = 10000 sınırda α² = 100'den kötü", tablo["sinir"][4] > tablo["sinir"][2])
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.4))
ax[0].loglog(list(kayit), list(kayit.values()), "o-")
ax[0].set_xlabel("Jacobi yinelemesi")
ax[0].set_ylabel("ortalama |artık|")
ax[0].set_title("HS §9 sisteminin artığı")
ax[0].grid(alpha=0.3)
for k, et in (("ic", "iç"), ("sinir", "sınır"), ("duz", "dokusuz")):
    ax[1].semilogx(alfalar, tablo[k], "o-", label=et)
ax[1].set_xlabel("α²")
ax[1].set_ylabel("ortalama EPE (piksel)")
ax[1].set_title("düzgünlük ağırlığının etkisi")
ax[1].legend()
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0021_hs_alfa.png", dpi=110)
plt.close(fig)

# ================================================================ 8. Renk çarkı
baslik("8. Renk çarkı ve yöntem karşılaştırması (iki hareketli sahne)")
uF, vF = farneback(I0, I1)
uH, vH = hs_akis[100]
umax = 6.0
for ad, (u, v) in {"LK 4 seviye": (uL, vL), "HS 4 seviye α²=100": (uH, vH), "cv2 Farnebäck": (uF, vF)}.items():
    print(f"  {ad:20s} EPE iç {epe(u, v, ug, vg, bolge['ic']):.4f}  sınır {epe(u, v, ug, vg, bolge['sinir']):.4f}  "
          f"dokusuz {epe(u, v, ug, vg, bolge['duz']):.4f}  örtülü {epe(u, v, ug, vg, bolge['ortulu']):.4f}  "
          f"açısal iç {acisal(u, v, ug, vg, bolge['ic']):.3f}°")
yy, xx = np.mgrid[-60:61, -60:61].astype(float)
carki = akis_renk(xx / 60 * umax, yy / 60 * umax, umax)
carki[np.hypot(xx, yy) > 60] = 255
fig, ax = plt.subplots(2, 3, figsize=(10.5, 5.6))
paneller = [("I0", None), ("gerçek akış", (ug, vg)), ("LK 4 seviye", (uL, vL)),
            ("HS 4 seviye, α²=100", (uH, vH)), ("cv2 Farnebäck", (uF, vF)), ("renk çarkı (|u| ≤ 6)", None)]
for a_, (ad, uv) in zip(ax.ravel(), paneller):
    if ad == "I0":
        a_.imshow(I0, cmap="gray")
    elif uv is None:
        a_.imshow(carki)
    else:
        a_.imshow(akis_renk(uv[0], uv[1], umax))
    a_.set_title(ad, fontsize=10)
    a_.axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0021_akis_renk.png", dpi=100)
plt.close(fig)

# ================================================================ 9. Parlaklık değişimi
baslik("9. Hareket yok, parlaklık %10 artar: I1 = 1.1 I0")
A = u8(T0).astype(float)
B = u8(1.1 * T0).astype(float)
u, v, _ = lk_yogun(A, B, 7, 4, 10)
mag = np.hypot(u, v)[ic]
print(f"  hareket alanı 0; LK akışı: ortalama |akış| {mag.mean():.4f}, %95'lik {np.quantile(mag, .95):.4f}, "
      f"en büyük {mag.max():.4f} piksel")
denetim("ortalama sahte akış > 0.1 px", mag.mean() > 0.1)

# ================================================================ 10. KLT, TUM fr1_xyz
baslik("10. KLT: TUM fr1_xyz ilk 30 kare, ileri-geri eşiği 1 px")
tum = VERI / "tum" / "rgbd_dataset_freiburg1_xyz" / "rgb"
if not tum.exists():
    raise SystemExit(f"{tum} yok. İndir: https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download (freiburg1_xyz)")
kareler = sorted(tum.glob("*.png"))[:31]
gri = [cv2.imread(str(k), cv2.IMREAD_GRAYSCALE) for k in kareler]
pts = cv2.goodFeaturesToTrack(gri[0], maxCorners=300, qualityLevel=0.01, minDistance=7, blockSize=7)
yas = np.zeros(len(pts), int)
izler = [[p.ravel().copy()] for p in pts]
toplam_red, toplam_iz, yeni = 0, 0, 0
for t in range(30):
    a_, b_ = gri[t], gri[t + 1]
    q1, s1, _ = cv2.calcOpticalFlowPyrLK(a_, b_, pts, None, winSize=(15, 15), maxLevel=3, criteria=kr)
    q0, s0, _ = cv2.calcOpticalFlowPyrLK(b_, a_, q1, None, winSize=(15, 15), maxLevel=3, criteria=kr)
    fbt = np.hypot(*(q0 - pts).reshape(-1, 2).T)
    iyi = (s1.ravel() == 1) & (s0.ravel() == 1) & (fbt < 1.0)
    toplam_iz += len(iyi)
    toplam_red += (~iyi).sum()
    for i in np.flatnonzero(iyi):
        izler[i].append(q1[i].ravel().copy())
    pts, yas = q1[iyi], yas[iyi] + 1
    izler = [iz for iz, k in zip(izler, iyi) if k]
    if len(pts) < 150:                                     # az kaldıysa yeni nokta ekle (uzak olanları)
        maske = np.full(b_.shape, 255, np.uint8)
        for p in pts.reshape(-1, 2):
            cv2.circle(maske, (int(p[0]), int(p[1])), 7, 0, -1)
        ek = cv2.goodFeaturesToTrack(b_, maxCorners=300 - len(pts), qualityLevel=0.01, minDistance=7,
                                     blockSize=7, mask=maske)
        if ek is not None:
            yeni += len(ek)
            pts = np.vstack([pts, ek])
            yas = np.concatenate([yas, np.zeros(len(ek), int)])
            izler += [[p.ravel().copy()] for p in ek]
print(f"  kare boyu {gri[0].shape[1]}x{gri[0].shape[0]}; 30 kare çiftinde izlenen nokta-adım {toplam_iz}, "
      f"reddedilen {toplam_red} ({toplam_red / toplam_iz:.3%})")
print(f"  eklenen yeni nokta {yeni}; son karede nokta {len(pts)}, 30 kare boyunca yaşayan {(yas == 30).sum()}")
fig, ax = plt.subplots(figsize=(6.4, 4.8))
ax.imshow(gri[30], cmap="gray")
for iz in izler:
    iz = np.array(iz)
    ax.plot(iz[:, 0], iz[:, 1], "-", lw=0.8, color="yellow" if len(iz) > 20 else "cyan")
ax.axis("off")
ax.set_title("KLT izleri, 30 kare (sarı: > 20 kare)", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0021_klt_tum.png", dpi=100)
plt.close(fig)

# ================================================================ 11. Hareket tespiti
baslik("11. Sabit kamera: vtest.avi, Farnebäck büyüklüğü > τ")
yol = VERI / "opencv" / "vtest.avi"
if not yol.exists():
    raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi")
cap = cv2.VideoCapture(str(yol))
vk = []
for i in range(201):
    ok_, fr = cap.read()
    if not ok_:
        break
    if i % 20 in (0, 1):                                   # her 20 karede bir ardışık çift
        vk.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
cap.release()
ciftler = [(vk[2 * i], vk[2 * i + 1]) for i in range(len(vk) // 2)]
ark_buyuk, ort_iou, sureler, oranlar, lekeler = [], [], [], [], []
cek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
for i, (a_, b_) in enumerate(ciftler):
    t0 = time.perf_counter()
    u, v = farneback(a_, b_)
    sureler.append((time.perf_counter() - t0) * 1e3)
    mag = np.hypot(u, v)
    ark_buyuk.append(np.median(mag))
    m = (mag > 1.0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cek)
    n_, _, stats, _ = cv2.connectedComponentsWithStats(m)
    lekeler.append(int((stats[1:, cv2.CC_STAT_AREA] >= 150).sum()))
    oranlar.append(m.mean())
    fd = (cv2.absdiff(a_, b_) > 20).astype(np.uint8)
    fd = cv2.morphologyEx(fd, cv2.MORPH_OPEN, cek)
    ort_iou.append((m & fd).sum() / max((m | fd).sum(), 1))
    if i == 5:
        goster = (b_, u, v, m, stats)
print(f"  {len(ciftler)} çift, {a_.shape[1]}x{a_.shape[0]}; |akış| ortancası (çoğu arka plan): "
      f"{np.median(ark_buyuk):.4f} piksel")
print(f"  τ = 1.0 px: hareketli piksel oranı ortalama {np.mean(oranlar):.3%}; leke sayısı (alan ≥ 150) "
      f"{lekeler}")
print(f"  kare farkı (> 20 DN) maskesiyle IoU ortalaması {np.mean(ort_iou):.3f}")
print(f"  Farnebäck süresi: ortanca {np.median(sureler):.1f} ms/kare (1 iş parçacığı)")
denetim("arka plan |akış| ortancası < τ / 10", np.median(ark_buyuk) < 0.1)
b_, u, v, m, stats = goster
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
ax[0].imshow(b_, cmap="gray")
for s in stats[1:]:
    if s[cv2.CC_STAT_AREA] >= 150:
        x, y, w, h = s[:4]
        ax[0].add_patch(plt.Rectangle((x, y), w, h, fill=False, color="red", lw=1.2))
ax[0].set_title("kare ve hareketli lekeler", fontsize=10)
ax[1].imshow(akis_renk(u, v, 4.0))
ax[1].set_title("Farnebäck akışı (renk çarkı, |u| ≤ 4)", fontsize=10)
ax[2].imshow(m, cmap="gray")
ax[2].set_title("|akış| > 1 px, açma (5x5)", fontsize=10)
for a_ in ax:
    a_.axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0021_hareket_tespiti.png", dpi=100)
plt.close(fig)

print("\nPNG:", ", ".join(p.name for p in sorted(CIKTI.glob("0021_*.png"))))
```

```
=== 1. Elle örnek ===
1a. It = [-1.   0.5 -0.5 -2.5  0. ]
    M = [7. 1. 1. 7.]  b = [ 6.5 -2.5]  det = 48.0
    (u, v) = M^-1 b = [ 1.  -0.5]  özdeğerler = [6. 8.]
1b. açıklık: M = [6. 6. 6. 6.]  det = 0.0  özdeğerler = [ 0. 12.]
    sözde ters (en küçük normlu) çözüm = [0.5 0.5]
1c. HS tek adım α²=1: r=-0.3333 u=1.1667 v=0.3333 kısıt artığı=-0.3333
1c. HS tek adım α²=0: r=-0.4000 u=1.3000 v=0.4000 kısıt artığı=0.0000
1d. 1B LK yineleme 1: e=-3.000000 u=0.750000
1d. 1B LK yineleme 2: e=-0.937500 u=0.984375
1d. 1B LK yineleme 3: e=-0.062256 u=0.999939
1d. 1B LK yineleme 4: e=-0.000244 u=1.000000
1e. Farnebäck 1B: f1 katsayı [2. 3. 1.]  f2 katsayı [ 2. -3.  1.]  d = -(b2-b1)/(2a) = 1.5
1f. EPE=0.1414  açısal=5.1219°

=== 2. Sentetik öteleme: EPE (piksel) / açısal hata (derece), kenardan 16 px içeride ===
  yöntem                         (0.4, -0.3)        (2.6, 1.7)       (7.3, -4.6)
  LK 1 seviye, 1 adım        0.0253 /  1.167   1.3105 / 13.292   8.5773 / 81.655
  LK 1 seviye, 10 adım       0.0123 /  0.592   0.0123 /  0.144   7.2130 / 66.391
  LK 4 seviye, 10 adım       0.0123 /  0.592   0.0123 /  0.144   0.0123 /  0.055
  LK 1 seviye, 10 adım, naif   0.1382 /  6.664   0.7349 / 10.201   8.5010 / 71.386
  HS 1 seviye (α²=100)       0.0197 /  0.945   0.8917 /  7.126   9.2162 / 85.545
  HS 4 seviye (α²=100)       0.1070 /  5.148   0.1221 /  1.507   0.1159 /  0.495
  cv2 Farnebäck              0.0101 /  0.485   0.0102 /  0.114   0.0101 /  0.047
  [GEÇTİ] LK 4 seviye: üç kaymada EPE < 0.05
  [GEÇTİ] HS 4 seviye: üç kaymada EPE < 0.15
  [GEÇTİ] Farnebäck: üç kaymada EPE < 0.1
  [GEÇTİ] tek seviye LK (10 adım): (7.3, -4.6) kaymasında EPE > 1
  [GEÇTİ] naif yoğun LK: (0.4, -0.3) kaymasında 1 adımdan kötü
  süre (s), (2.6, 1.7): LK 1 seviye, 1 adım: 0.01, LK 1 seviye, 10 adım: 0.10, LK 4 seviye, 10 adım: 0.12, LK 1 seviye, 10 adım, naif: 0.10, HS 1 seviye (α²=100): 0.84, HS 4 seviye (α²=100): 1.30, cv2 Farnebäck: 0.01
  iki doğrusal ara değer hatası: |I1(x + u) - I0(x)| ortalaması 1.219 DN (gerçek u ile, nicemleme yok)

=== 3. Kayma boyuna göre EPE (yön 30°) ===
  boy          0.25     0.5       1       2       3       4       6       8      12      16
  1 seviye, 1 adım     0.015   0.025   0.033   0.359   1.192   2.434   5.299   7.814  12.032  16.089
  1 seviye, 10 adım    0.011   0.012   0.011   0.009   0.012   0.009   0.258   4.428  12.371  16.804
  4 seviye, 10 adım    0.011   0.012   0.011   0.009   0.012   0.009   0.008   0.005   0.009   0.007
  [GEÇTİ] 1 seviye 10 adım: kayma 1 px'te EPE < 0.05
  [GEÇTİ] 4 seviye: kayma 16 px'e kadar EPE < 0.05

=== 4. Açıklık sorunu: tek yönlü doku ===
  özdeğerler: [   -0.    28303.765]  oran λmin/λmax = -6.43e-17
  gerçek akış [ 0.6 -0.5], normal bileşen (u·n) n = [0.2335 0.1348]
  sözde ters çözüm = [0.2347 0.1363]
  lk_yogun geçerli piksel oranı (λmin/N > 0.5): 0.0000
  [GEÇTİ] λmin/λmax < 1e-3

=== 5. Çözülebilirlik: building.jpg, kayma (1.3, 0.7), gürültü σn = 2 DN; λmin dilimlerine göre hata ===
  434x300; λmin/N dilim sınırları: [   1.44    3.93   25.49   67.02  140.26  315.91 1265.31]
     dilim  ortanca EPE   %90 EPE  RMS hata  (8.44) tahmini
     %0-10       0.1279    0.3150    0.2018          0.1461
    %10-30       0.0942    0.2305    0.1477          0.0606
    %30-50       0.0587    0.1455    0.0941          0.0321
    %50-70       0.0583    0.1155    0.0788          0.0222
    %70-90       0.0595    0.1010    0.0731          0.0151
   %90-100       0.0553    0.0789    0.0616          0.0111
  gürültüsüz taban (aynı pikseller, %90-100): RMS 0.0612
  [GEÇTİ] %90 EPE: en yüksek dilim en düşüğün 1/3'ünden küçük

=== 6. Seyrek LK: NumPy ve cv2.calcOpticalFlowPyrLK; ileri-geri denetimi (iki hareketli sahne) ===
  Shi-Tomasi noktası: 400
  durum=1 olan: 400 / 400
  NumPy - cv2 farkı: ortanca 0.0003, %90'lık 0.0300 piksel
  ortanca hata: cv2 0.0099, NumPy 0.0105
  gerçek hatası > 1 px olan nokta: 12; ileri-geri > 1 px ile reddedilen: 13
  reddedilenlerin kötü olma oranı (kesinlik): 0.769; kötülerin yakalanma oranı (duyarlık): 0.833
  kabul edilen noktalarda ortanca hata 0.0097, en büyük 1.5002
  [GEÇTİ] NumPy ile cv2 ortanca farkı < 0.05 px
  [GEÇTİ] ileri-geri denetimi kötülerin > %80'ini yakalar

=== 7. Horn-Schunck: Jacobi yakınsaması (tek seviye, kayma (0.4, -0.3)) ===
  |∇I|² ortancası: 252.25
  yineleme     1: ortalama |artık| = 1.806e+01
  yineleme    10: ortalama |artık| = 1.211e+00
  yineleme   100: ortalama |artık| = 8.030e-04
  yineleme  1000: ortalama |artık| = 1.329e-14
  yineleme  5000: ortalama |artık| = 1.329e-14
  [GEÇTİ] artık 5000. yinelemede 1. yinelemenin 1e-3'ünden küçük

  α² taraması: iki hareketli sahne, HS 4 seviye, 300 yineleme/seviye (EPE)
        α²       iç    sınır  dokusuz
         1   0.4452   2.7842   0.0984
        10   0.2597   2.2995   0.0686
       100   0.1303   1.5367   0.0352
      1000   0.0531   1.6268   0.0127
     10000   0.1011   2.4852   0.0407
  LK 4 seviye: iç 0.0695, sınır 2.4459, dokusuz bölgede geçerli piksel oranı 0.173
  [GEÇTİ] dokusuz bölgede HS (α²=1000) EPE < 0.5
  [GEÇTİ] α² = 10000 sınırda α² = 100'den kötü

=== 8. Renk çarkı ve yöntem karşılaştırması (iki hareketli sahne) ===
  LK 4 seviye          EPE iç 0.0695  sınır 2.4459  dokusuz 0.1106  örtülü 4.2110  açısal iç 0.890°
  HS 4 seviye α²=100   EPE iç 0.1303  sınır 1.5367  dokusuz 0.0352  örtülü 4.4368  açısal iç 1.412°
  cv2 Farnebäck        EPE iç 0.0390  sınır 2.1001  dokusuz 2.3916  örtülü 3.7895  açısal iç 0.428°

=== 9. Hareket yok, parlaklık %10 artar: I1 = 1.1 I0 ===
  hareket alanı 0; LK akışı: ortalama |akış| 0.2396, %95'lik 0.5055, en büyük 1.1792 piksel
  [GEÇTİ] ortalama sahte akış > 0.1 px

=== 10. KLT: TUM fr1_xyz ilk 30 kare, ileri-geri eşiği 1 px ===
  kare boyu 640x480; 30 kare çiftinde izlenen nokta-adım 6662, reddedilen 117 (1.756%)
  eklenen yeni nokta 0; son karede nokta 183, 30 kare boyunca yaşayan 183

=== 11. Sabit kamera: vtest.avi, Farnebäck büyüklüğü > τ ===
  10 çift, 768x576; |akış| ortancası (çoğu arka plan): 0.0125 piksel
  τ = 1.0 px: hareketli piksel oranı ortalama 3.887%; leke sayısı (alan ≥ 150) [3, 4, 5, 4, 6, 7, 7, 9, 4, 7]
  kare farkı (> 20 DN) maskesiyle IoU ortalaması 0.156
  Farnebäck süresi: ortanca 84.8 ms/kare (1 iş parçacığı)
  [GEÇTİ] arka plan |akış| ortancası < τ / 10

PNG: 0021_akis_renk.png, 0021_buyuk_hareket.png, 0021_hareket_tespiti.png, 0021_hs_alfa.png, 0021_klt_tum.png
```

**Çıktıyı okuma.**

- **1. bölüm:** elle örneğin bütün sayıları. −0 yazılmasın diye `It`'ye 0,0 eklendi.
- **2. bölüm (eşikler: 4 seviyeli LK EPE < 0,05; 4 seviyeli HS EPE < 0,15; Farnebäck EPE < 0,1; tek seviye LK (7,3; −4,6) kaymasında (8,6 piksel) EPE > 1; naif yoğun LK tek adımdan kötü):** beşi de geçti. 4 seviyeli LK üç kaymada 0,0123; tek seviye 10 adım 2,6 piksele kadar aynı doğruluk, (7,3; −4,6) kaymasında (8,6 piksel) 7,21. Farnebäck en kesin (0,0101) ve en hızlı (0,01 s). HS 4 seviye 0,11-0,12; tek seviye küçük kaymada 0,020 (Bölüm 13). İki doğrusal ara değer hatası 1,22 DN.
- **3. bölüm (eşikler: tek seviye 10 adım 1 pikselde < 0,05; 4 seviye 16 piksele kadar < 0,05):** geçti. Tek adım 1 piksele kadar iyi (0,033), 2 pikselde 0,359. Yineleme menzili 4 piksele çıkarır; 6 pikselde bozulma başlar. 4 seviye bütün boylarda 0,005-0,012 (Şekil 6).
- **4. bölüm (eşik: `λ_min/λ_max < 10⁻³`):** *λ*ₘᵢₙ sayısal olarak 0'dır (−0 yazımı ve −6,4·10⁻¹⁷ yuvarlama hatasıdır). Sözde ters normal bileşeni 0,002 piksel içinde bulur. `lk_yogun` hiçbir pikseli geçerli saymaz.
- **5. bölüm (eşik: en yüksek dilimin %90'lık EPE'si en düşüğün 1/3'ünden küçük):** 0,0789'a karşı 0,3150, geçti. İlk denemedeki eşik ("ortanca EPE 1/5") kaldı: ortanca hata yüksek dilimlerde 0,055'te bir tabana oturur. Gürültüsüz çalıştırma tabanın 0,061 olduğunu gösterir; taban ara değer modelinden gelir, gürültüden değil (Bölüm 5).
- **6. bölüm (eşikler: NumPy ile cv2 ortanca farkı < 0,05 piksel; ileri-geri kötülerin > %80'ini yakalar):** ortanca fark 0,0003, %90'lık 0,030 piksel. İlk denemede görüntü kenarına 1-8 piksel yakın noktalar seçildi ve NumPy sürümü orada ıraksadı (pencere görüntü dışına taşıyordu); Shi-Tomasi'ye 16 piksellik kenar maskesi verildi. İleri-geri denetimi 12 kötü noktanın 10'unu yakalar (%83,3); kabul edilenlerin ortanca hatası 0,0097, en büyüğü 1,50 piksel.
- **7. bölüm (eşikler: artık 5000. yinelemede 1.'nin binde birinden küçük; dokusuz bölgede *α*² = 1000 EPE < 0,5; *α*² = 10 000 sınırda *α*² = 100'den kötü):** geçti. Artık 1000 yinelemede makine duyarlığına iner; |∇*I*|² ortancası (252) *α*²'den büyük olduğu için yakınsama hızlıdır. İç bölge en iyi *α*² = 1000'de (0,053), sınır en iyi *α*² = 100'de (1,54).
- **8. bölüm:** iç bölgede Farnebäck (0,039) < LK (0,070) < HS (0,130). Sınırda HS en iyisi (1,54); dokusuzda HS (0,035) açık ara iyi; Farnebäck orada 2,39. Örtülü bölgede hepsi 3,8-4,4: orada doğru cevap görüntüde yoktur.
- **9. bölüm (eşik: ortalama sahte akış > 0,1 piksel):** 0,240 piksel; en büyük 1,18. Hareket olmadan akış çıktı.
- **10. bölüm:** 30 kare çiftinde 6662 nokta-adımın 117'si (%1,76) ileri-geri denetimiyle atıldı. Nokta sayısı 150'nin altına düşmedi; yeni nokta eklenmedi. 183 nokta 30 kare boyunca yaşadı (Şekil 8).
- **11. bölüm (eşik: arka plan |**u**| ortancası < *τ*/10):** 0,0125 piksel. Hareketli piksel oranı %3,9; çift başına 3-9 leke. Farnebäck tek iş parçacığında 768×576 karede yaklaşık 70-85 ms sürer; süre çalıştırmadan çalıştırmaya oynar.

![İki hareketli sahnede gerçek akış, LK, HS ve Farnebäck renk çarkı gösterimi](gorsel/k1-sek-05.png)

*Şekil 5. İki hareketli sahne. Turuncu arka plan sağ-aşağı, yeşil disk sol-aşağı kayar. LK diskin kenarını pencere boyu kadar yayar; sol üstte dokusuz karede küçük bir leke var. HS dokusuz kareyi doğru doldurur, sınırda renkli bir halka ve sağ kenarda bükme kaynaklı bir şerit üretir. Farnebäck iç bölgede temizdir, dokusuz kareyi sıfır akışla (beyaz) doldurur.*

![Kayma boyuna göre LK EPE: tek seviye ve piramit](gorsel/k1-sek-06.png)

*Şekil 6. Kayma boyu ile EPE (logaritmik). Tek adım 1 pikselden sonra bozulur; yineleme menzili 4 piksele uzatır; 4 seviyeli piramit 16 piksele kadar 0,01 düzeyinde kalır. Kesikli çizgi 0,05 eşiğidir.*

![Horn-Schunck Jacobi artığı ve alfa kare taraması](gorsel/k1-sek-07.png)

*Şekil 7. Solda: HS §9 doğrusal sisteminin artığı Jacobi yinelemesiyle düşer. Sağda: *α*² taraması. İç ve dokusuz bölge büyük *α*²'den yararlanır; sınır bandı orta değerde en iyidir.*

![TUM freiburg1_xyz dizisinde 30 karelik KLT izleri](gorsel/k1-sek-08.png)

*Şekil 8. TUM `freiburg1_xyz`, 30 karelik KLT izleri. Kamera elde tutulur ve eksenler boyunca sallanır; izler bu yüzden kıvrımlıdır. Noktalar dokulu masa nesnelerinde toplanır; düz ekran ve masa yüzeyinde nokta yoktur (*λ*ₘᵢₙ küçük).*

![vtest.avi karesinde Farnebäck akışı ve hareket maskesi](gorsel/k1-sek-09.png)

*Şekil 9. `vtest.avi` (sabit kamera). Solda alanı 150 pikselden büyük lekelerin kutuları; ortada akış; sağda `|u| > 1` maskesi. Yürüyenler bulunur. Park etmiş araçlar ve bina maskede yoktur: hareket alanları sıfırdır.*

### Sık yapılan hatalar

**Hata 1: Akış yönünü ve bükme yönünü karıştırmak.** Belirti: akışla bükülmüş görüntü *I*₀'a benzemez, hareket iki katına çıkmış görünür. Neden: **u**, *I*₀'ın pikselinin *I*₁'deki yeridir: *I*₁(**x** + **u**) = *I*₀(**x**). *I*₁'i *I*₀'a hizalamak için *I*₁'i **x** + **u**'dan okursun (`cv2.remap(I1, X + u, Y + v)`). **x** − **u**'dan okumak yanlıştır. Düzeltme: sentetik bir ötelemeyle işareti bir kez denetle; bükülmüş görüntü ile *I*₀'ın farkı küçülmeli.

**Hata 2: Büyük harekette tek seviye LK.** Belirti: hızlı nesnelerde akış sıfıra yakın ya da rastgele; yavaş nesneler doğru. Neden: Tek adımlı Taylor yaklaşımı 1-2 pikselden sonra bozulur (kod 3. bölüm: 1 adımda 2 pikselde 0,359 EPE); yineleme menzili 4 pikselde biter (10 adım: 6 pikselde 0,258, 8 pikselde 4,43 EPE). Düzeltme: piramit kullan (`maxLevel` 3-4). Seviye sayısını en büyük hareketten seç: `u_max/2^(n−1) ≲ 2` piksel (alıştırma 3).

**Hata 3: Yoğun LK'da komşunun artığını düzeltmeden toplamak.** Belirti: yineleme sayısı arttıkça sonuç kötüleşir; akış gürültülü ve kenar boyunca sürüklenir. Neden: pencere toplamı her komşuyu kendi akışıyla bükülmüş hâliyle kullanır; sabit nokta her pikselin yalnız kendi kısıt doğrusudur (Bölüm 6). Kod: 10 adım naif 0,138, düzeltmeli 0,012 piksel. Düzeltme: Σⱼ *w*∇*I*ⱼ∇*I*ⱼᵀ**u**ⱼ terimini sağ tarafa ekle ya da her merkez için ayrı bük (seyrek LK).

**Hata 4: status'a güvenip ileri-geri denetimi yapmamak.** Belirti: örtülen ya da kareden çıkan nokta yanlış yerde izlenmeye devam eder; poz kestiriminde aykırı değer artar. Neden: `calcOpticalFlowPyrLK` bir sonuç bulduysa `status = 1` döner; sonucun doğruluğunu sınamaz. Kod 6. bölüm: 400 noktanın hepsi `status = 1`, 12'sinin hatası 1 pikselden büyük. Düzeltme: geri izle; `‖p_0 − p̂_0‖ > 1` piksel olanı at. RANSAC (Ders 0011) kalan aykırıları temizler.

**Hata 5: α²'yi görüntü ölçeğinden bağımsız seçmek.** Belirti: başka bir projeden alınan *α*² ile akış ya aşırı düzgün (tek renk) ya çok gürültülü. Neden: veri terimi parlaklık karesiyle ölçeklenir; 0-1 ve 0-255 görüntü arasında 255² = 65 025 kat fark vardır. Düzeltme: *α*²'yi |∇*I*|²'nin gürültü düzeyine göre seç (HS §10); görüntü ölçeğini değiştirdiysen *α*²'yi aynı karesel oranla değiştir.

**Hata 6: Yalnız açısal hata raporlamak.** Belirti: büyük hareketli veri kümesinde yöntem çok iyi görünür; sahada piksel hatası büyük. Neden: aynı EPE'de AE büyük akışta küçülür (kod: EPE 0,0123'te 0,592° ile 0,055°). Düzeltme: EPE'yi ana ölçüt yap; AE'yi ek olarak ver; ikisini bölge bölge (iç, sınır, dokusuz, örtülü) raporla.

**Hata 7: Işık değişimini hareket sanmak.** Belirti: bulut geçince ya da otomatik pozlama değişince bütün sahnede hareket alarmı. Neden: parlaklık sabitliği bozulur; *I*ₜ hareket olmadan sıfırdan farklıdır (kod 9. bölüm: %10 parlaklık artışında ortalama 0,24, en çok 1,18 piksel sahte akış). Düzeltme: kamerada pozlamayı kilitle; ortalaması çıkarılmış ya da gradyan görüntüsünde akış hesapla (SZ §8.4: kazanç ve kaymaya duyarsız ölçüler); eşiği sahte akışın üstünde seç.

**Hata 8: Farnebäck'a renkli ya da float görüntü vermek.** Belirti: OpenCV hata verir ya da sonuç anlamsızdır. Neden: `calcOpticalFlowFarneback` ve `calcOpticalFlowPyrLK` 8 bit tek kanallı görüntü bekler (belgedeki `prev` tanımı). Düzeltme: `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)` ve `uint8`; akış çıktısı `float32` iki kanallıdır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir pikselde ∇*I* = (3, 4) ve *I*ₜ = −10. Bu pikselden tek başına ne bulunur?

a) Akışın tamamı: (*u*, *v*) = (3, 4)·10/25 = (1,2; 1,6)

b) Yalnız gradyan yönündeki bileşen: *u*ₙ = 10/5 = 2 piksel; dik bileşen belirsiz

c) Yalnız gradyana dik bileşen

d) Hiçbir şey; en az iki kare farkı gerekir

**Soru 2.** LK'nın *M* matrisinin özdeğerleri bir pencerede *λ*₁ = 5000, *λ*₂ = 0,2 (aynı birimde). Bu pencere için en doğru yorum hangisi?

a) Köşe; akış iki yönde de kesin bulunur

b) Dokusuz bölge; akış hiçbir yönde bulunamaz

c) `det M > 0` olduğu için çözüm güvenilirdir

d) Kenar; akış kenar boyunca çok belirsizdir, bu nokta izlenmeye uygun değildir

**Soru 3.** Horn-Schunck güncellemesinde bir pikselin gradyanı sıfırdır (`I_x = I_y = 0`). O pikselin yeni akışı nedir?

a) Komşu ortalaması: *u* = *ū*, *v* = *v̄*

b) Sıfır

c) Bir önceki yinelemedeki kendi değeri

d) Tanımsız; payda sıfır olur

**Soru 4.** 4 seviyeli piramitte (seviye 0-3) tam çözünürlükte 12 piksellik hareket, en kaba seviyede kaç piksel görünür ve neden piramit işe yarar?

a) 12 piksel; piramit yalnız süreyi kısaltır

b) 3 piksel; çünkü her seviye görüntüyü 2 kat küçültür ve 4 seviye 4 kat eder

c) 1,5 piksel; orada Taylor yaklaşımı geçerlidir, sonraki seviyelerde yalnız küçük düzeltme kalır

d) 0,75 piksel; piramit hareketi her seviyede 4 kat küçültür

**Soru 5.** İki yöntemin EPE'si aynı (0,1 piksel). A yöntemi küçük hareketli bir veri kümesinde, B büyük hareketli bir veri kümesinde ölçüldü. Açısal hatalar için ne beklersin?

a) İkisinin açısal hatası da aynıdır

b) A'nın açısal hatası daha büyüktür

c) B'nin açısal hatası daha büyüktür

d) Açısal hata EPE'den bağımsızdır, bir şey söylenemez

### Kendin yap

1. **Afin Lucas-Kanade.** Öteleme yerine afin bükme kullan: *W*(**x**; **p**) = ((1 + *p*₁)*x* + *p*₃*y* + *p*₅, *p*₂*x* + (1 + *p*₄)*y* + *p*₆) (BM 2). Bükme Jacobian'ını, en dik iniş görüntülerini ∇*I*∂*W*/∂**p** ve 6×6 Hessian'ı yaz. Öteleme durumunun *H*'nin hangi bloğu olduğunu göster. KLT neden afin modeli ilk kareye göre denetimde kullanır? **Cevap:**  `∂W/∂p = [[x, 0, y, 0, 1, 0], [0, x, 0, y, 0, 1]]` (BM 8). En dik iniş satırı: `∇I∂W/∂p = (xI_x, xI_y, yI_x, yI_y, I_x, I_y)`. Hessian *H* = Σₓ **s**ᵀ**s** (BM 11), **s** bu satır. Son iki sütun `(I_x, I_y)`'dir; *H*'nin sağ alt 2×2 bloğu Σ ∇*I*∇*I*ᵀ = *M*'dir. Öteleme LK'sı, afin LK'nın *p*₁ = … = *p*₄ = 0 sabitlenmiş alt problemidir. KLT uzun izlemede yamayı ilk kareyle karşılaştırır; araya giren karelerde yama büyür, döner, kısalır (perspektif). Öteleme modeli bu değişimi açıklayamaz ve hatayı sürüklenme olarak biriktirir; afin model açıklar (SZ §4.1.4, Şekil 4.28).
2. ***α*² ve görüntü ölçeği.** Görüntüyü *I*′ = *cI* ile ölçekle (`c > 0`). HS Jacobi yinelemesinin aynı (*u*, *v*) dizisini vermesi için *α*′² ne olmalıdır? İspatla. Sonra koddaki 7. bölümü *c* = 1/255 ile çalıştır: *α*² = 100/255² seçersen EPE tablosunun değişmediğini gör. **Cevap:**  Türevler doğrusaldır: *I*′ₓ = *cI*ₓ, `I′_y = cI_y`, *I*′ₜ = *cI*ₜ. Güncelleme oranı: `(I′_x (I′_x ū + I′_y v̄ + I′_t))/(α′^2 + I′_x^2 + I′_y^2) = (c^2 I_x (I_x ū + I_y v̄ + I_t))/(α′^2 + c^2 (I_x^2 + I_y^2))`. *α*′² = *c*²*α*² seçersen payda `c^2 (α^2 + I_x^2 + I_y^2)` olur ve *c*² sadeleşir: her yinelemede aynı (*u*, *v*). ∎ *c* = 1/255 için *α*′² = *α*²/65 025. Kodda `hs_piramit(I0 / 255, I1 / 255, a2 / 255**2)` yaz. Bu makinede denendi: iki ölçekte de iki hareketli sahnede EPE iç 0,1303, sınır 1,5367, dokusuz 0,0352; dört basamakta aynı. Bu, Hata 5'in nedenidir.
3. **Kaç seviye gerekir?** 640×480 videoda en hızlı nesne kare başına 40 piksel kayıyor. LK'nın her seviyede güvenle çözdüğü artım 2 pikseldir. En az kaç seviyeli piramit (seviye 0 dahil) gerekir? En kaba seviyenin boyu nedir; 15×15 pencere orada sorun çıkarır mı? Bir çözüm öner. **Cevap:**  Koşul: 40/2ⁿ⁻¹ ≤ 2 ⇒ 2ⁿ⁻¹ ≥ 20 ⇒ *n* − 1 ≥ log₂ 20 = 4,32 ⇒ *n* − 1 = 5, *n* = 6 seviye (OpenCV'de `maxLevel=5`). En kaba seviye 640/32×480/32 = 20×15 pikseldir. 15×15 pencere görüntünün neredeyse tamamını kaplar; küçük hızlı nesne bu boyda birkaç piksele iner ve arka planla aynı pencerede kalır; kaba tahmin arka planın akışını verir ve ince seviyelerde nesne kaybolabilir. Öneriler: (1) kare hızını artır; kare atlama; (2) kaba seviyelerde küçük pencere (ör. 7×7) kullan; (3) önce seyrek öznitelik eşlemesi (ORB, Ders 0010) ile büyük ötelemeyi bul, LK'yı o tahminle başlat (`OPTFLOW_USE_INITIAL_FLOW`); (4) öğrenilmiş akış (Ders 0029) bütün çiftler korelasyon hacmiyle büyük hareketi doğrudan arar. Kod 3. bölümdeki `boylar` listesine 24 ve 40 ekleyip `lk_yogun(..., n_seviye)` ile 4, 5, 6 seviyeyi dene.

**Medium yazısı fikri.** Başlık: "Piksel nereye gitti? Lucas-Kanade'den Horn-Schunck'a klasik optik akış". Üç şekil: (1) Şekil 1'in açıklık ve kısıt doğruları; (2) Şekil 6'da tek seviye ile piramidin kayma boyu eğrisi; (3) Şekil 5'te dokusuz kareyi HS'nin doldurduğu, Farnebäck'ın boş bıraktığı renk çarkı karşılaştırması.

## Konu 2: Demet ayarı ve seyrek çözüm

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 4.3](0013-kamera-kalibrasyonu-zhang-yontemi.html)): Levenberg-Marquardt adımının denklemi nedir? *λ* ne zaman artar, ne zaman azalır?

**Soru 2.** Soru 2 ([Ders 4.1, Konu 1](0001-delikli-kamera-ic-ve-dis-parametreler.html)): Bir dönme matrisinin kaç serbestliği vardır? Rodrigues formülü nedir?

**Soru 3.** Soru 3 ([Aşama 3, Ders 0004](../../asama-3/lessons/0004-turev-zincir-kurali-hesap-grafi.html)): *y* = *f*(*g*(*x*)), *x* ∈ ℝⁿ, *g*(*x*) ∈ ℝᵏ, *y* ∈ ℝᵐ. ∂*y*/∂*x* nedir? Boyutları nedir?

### Neden gerekli

Önceki derslerde iki görüntüden göreli poz (Ders 4.4) ve üçgenlemeyle noktalar (Ders 4.4) bulundu. Bu çözümler doğrusal ya da cebirsel hataya dayanır. Her biri birkaç görüntüyü ayrı ayrı kullanır. Sonuç tutarsızdır: aynı nokta farklı çiftlerde farklı yere düşer, hata birikir. En doğru yol, bütün kameraları ve bütün noktaları birlikte ayarlayıp ölçülen piksellerle tahmin edilen pikseller arasındaki farkı en küçüklemektir. Bu işin adı demet ayarıdır (bundle adjustment; SZ §7.4). "Demet", bir noktadan bütün kamera merkezlerine giden ışın demetidir; "ayar", bu demetlerin yinelemeli düzeltilmesidir (SZ §7.4 dipnot 13; TRIGGS §1).

- COLMAP ve her artımlı SfM hattı yeni görüntü ekledikçe yerel ve küresel demet ayarı yapar (Konu 3).
- ORB-SLAM3 ana karelerde yerel demet ayarı çalıştırır (Konu 4).
- Kamera kalibrasyonu (Ders 4.3) aslında küçük bir demet ayarıdır: noktalar bilinir, yalnız kameralar ayarlanır.

Problem büyüktür. İnternet fotoğraflarından yapılan geri çatımlarda milyonlarca gözlem ve on binlerce bilinmeyen vardır (SZ §7.4.1). Yoğun bir doğrusal sistemin çözümü bilinmeyen sayısının küpüyle büyür. Bu kadar büyük problem ancak yapı kullanılarak çözülür: her gözlem tek bir kameraya ve tek bir noktaya bağlıdır. Bu ders o yapıyı türetir ve kodda sayılarla ölçer: 10 kamera, 500 noktada bir doğrusal çözüm yoğun Cholesky ile 175 ms, Schur tümleyeniyle 1,8 ms sürdü.

### Sezgi

Her 3B nokta birkaç kamerada görünür. Her kamera, noktayı görüntüsünde bir pikselde ölçer. Elimizdeki kamera ve nokta kestirimleri biraz yanlıştır. Noktayı kestirilen kameraya izdüşürürsek ölçülen pikselin yanına düşer. Aradaki vektöre yeniden izdüşüm hatası (reprojection error) denir (Şekil 1). Her hatayı bir yay gibi düşün: yay, tahmin edilen pikseli ölçülen piksele çeker. Demet ayarı bütün yayların toplam enerjisini en küçük yapan kamera ve nokta yerleşimini bulur.

![Üç kamera, dört nokta ve ışın demetleri; büyütülmüş görüntüde ölçülen ve tahmin edilen piksel arasındaki yeniden izdüşüm hatası](gorsel/k2-sek-01.png)

*Şekil 1. Demet: her renk bir kameranın ışınlarıdır. Kamera 1 ilk üç noktayı, kamera 2 dördünü, kamera 3 son üçünü görür. Kalın kısa çizgiler görüntü düzlemleridir. Sağdaki kutu kamera 2'nin görüntüsünü önden büyütür: X₂'nin tahmin edilen izdüşümü û₂₂ (çarpı) ile ölçülen piksel z₂₂ (nokta) çakışmaz. Ok, yeniden izdüşüm hatası r₂₂'dir (yön: tahmin eksi ölçüm). Demet ayarı bütün bu okların kareleri toplamını en küçükler.*

İkinci sezgi yapıyla ilgilidir. Bir yay yalnız bir kameraya ve bir noktaya bağlıdır. Bir noktayı oynatmak yalnız o noktanın yaylarını değiştirir. İki nokta birbirini doğrudan çekmez; yalnız ortak kameralar üzerinden etkileşir. Bu yüzden büyük denklem sisteminin çoğu sıfırdır. Noktalar ucuzca elenir: her noktanın yalnız 3 bilinmeyeni vardır ve noktalar birbirinden bağımsızdır. Geriye küçük bir kamera sistemi kalır.

Üçüncü sezgi belirsizlikle ilgilidir. Bütün sahneyi ve bütün kameraları birlikte döndürür, ötelersen ya da büyütürsen her görüntü aynı kalır. Görüntüler dünya koordinat sisteminin yerini ve ölçeğini söylemez. Bu 7 boyutlu belirsizliği bir seçimle (ilk kamerayı sabitleyerek) kaldırmak gerekir.

Son sezgi aykırı gözlemlerle ilgilidir. Yanlış bir eşleşme çok uzun bir yaydır. Kare kayıpta yayın gücü boyuyla artar: tek yanlış eşleşme bütün çözümü çeker. Sağlam kayıp uzun yayları gevşetir (Şekil 3).

### Matematik: adım adım

Gösterim. Kameralar *j* = 1, …, *m*, noktalar *i* = 1, …, *n*. Kamera *j*: dönme *R*ⱼ, öteleme *t*ⱼ, iç parametre *K* (bu derste bilinir ve ortaktır; Ders 4.3). Nokta *X*ᵢ ∈ ℝ³. Gözlem kümesi V: (*i*, *j*) ∈ V ise nokta *i* kamera *j*'de *z*ᵢⱼ ∈ ℝ² pikselinde ölçülmüştür. `N_g = |V|` gözlem sayısıdır. Kaynaklar: SZ §7.4 (s. 363-371), TRIGGS (Triggs, McLauchlan, Hartley, Fitzgibbon 1999). Denklem numaraları kaynağındır. LM'nin kazanç oranına Ders 4.3 *ρ* dedi; bu derste *ρ* sağlam kayıp fonksiyonudur, kazanç oranı *ϱ* ile yazılır.

#### 1. Problem: yeniden izdüşüm hatası toplamı

![Türetme kartı: 1. Problem: yeniden izdüşüm hatası toplamı](gorsel/k2-tur-01.png)

*Türetme kartı: Problem: yeniden izdüşüm hatası toplamı (adımlar numaralı, sonuç kutusu en altta).*

#### 2. Dönme parametreleştirmesi

Eniyileyici bir parametre vektörü *x* ister ve *x* ← *x* + Δ diye günceller. Dönme bir vektör uzayı değildir: iki dönme matrisinin toplamı dönme değildir. Bu yüzden dönmenin nasıl temsil edileceği bir tasarım kararıdır (TRIGGS §2.2).

![Türetme kartı: 2. Dönme parametreleştirmesi](gorsel/k2-tur-02.png)

*Türetme kartı: Dönme parametreleştirmesi (adımlar numaralı, sonuç kutusu en altta).*

#### 3. Artık vektörü ve Jacobian blokları

Bir gözlemin artığı yalnız kamera *j*'nin 6 parametresine (*δω*ⱼ, *δt*ⱼ) ve nokta *i*'nin 3 parametresine bağlıdır. Türevi zincir kuralıyla halka halka kuralım ([Aşama 3, Ders 0004](../../asama-3/lessons/0004-turev-zincir-kurali-hesap-grafi.html); SZ (6.48)).

![Türetme kartı: 3. Artık vektörü ve Jacobian blokları](gorsel/k2-tur-03.png)

*Türetme kartı: Artık vektörü ve Jacobian blokları (adımlar numaralı, sonuç kutusu en altta).*

#### 4. Gauss-Newton normal denklemleri

![Türetme kartı: 4. Gauss-Newton normal denklemleri](gorsel/k2-tur-04.png)

*Türetme kartı: Gauss-Newton normal denklemleri (adımlar numaralı).*

#### 5. Levenberg-Marquardt sönümü (Ders 4.3)

Türetme [Ders 4.3](0013-kamera-kalibrasyonu-zhang-yontemi.html)'tedir; burada sonucu ve demet ayarına özgü notları yazıyoruz.

![Türetme kartı: 5. Levenberg-Marquardt sönümü (Ders 4.3)](gorsel/k2-tur-05.png)

*Türetme kartı: Levenberg-Marquardt sönümü (Ders 4.3) (adımlar numaralı).*

#### 6. Seyrek yapı ve ok başı biçimli *J*ᵀ*J*

![Türetme kartı: 6. Seyrek yapı ve ok başı biçimli JᵀJ](gorsel/k2-tur-06.png)

*Türetme kartı: Seyrek yapı ve ok başı biçimli JᵀJ (adımlar numaralı).*

![İki parçalı gözlem grafı, Jacobian blok deseni ve ok başı biçimli Hessian](gorsel/k2-sek-02.png)

*Şekil 2. Oyuncak problem: 4 nokta (daire), 3 kamera (kare), 9 gözlem (çizgi). Ortada Jacobian: her gözlem satırı yalnız kendi noktasının (mavi) ve kendi kamerasının (turuncu) sütununda doludur. Sağda *H* = *J*ᵀ*J*: nokta-nokta bölümü blok köşegendir (mavi), kamera-kamera bölümü blok köşegendir (turuncu), nokta-kamera blokları (yeşil) yalnız gözlem olan yerde doludur. SZ Şekil 7.9 ve TRIGGS Şekil 3 aynı deseni çizer.*

#### 7. Schur tümleyeni: noktaların elenmesi

Sönümlü sistem `[[U, W], [Wᵀ, V]] · (Δ_p; Δ_c) = (b_p; b_c)`, *b* = −*g*. *U* ve *V* sönümlüdür (köşegenleri 1 + *λ* ile çarpılmış).

![Türetme kartı: 7. Schur tümleyeni: noktaların elenmesi](gorsel/k2-tur-07.png)

*Türetme kartı: Schur tümleyeni: noktaların elenmesi (adımlar numaralı, sonuç kutusu en altta).*

#### 8. Ayar serbestliği (gauge freedom): 7 serbestlik

![Türetme kartı: 8. Ayar serbestliği (gauge freedom): 7 serbestlik](gorsel/k2-tur-08.png)

*Türetme kartı: Ayar serbestliği (gauge freedom): 7 serbestlik (adımlar numaralı, sonuç kutusu en altta).*

#### 9. Sağlam kayıp ve yinelemeli yeniden ağırlıklandırma

![Türetme kartı: 9. Sağlam kayıp ve yinelemeli yeniden ağırlıklandırma](gorsel/k2-tur-09.png)

*Türetme kartı: Sağlam kayıp ve yinelemeli yeniden ağırlıklandırma (adımlar numaralı).*

![Kare, Huber ve Cauchy kayıplarının artık boyuna göre değeri ve ağırlığı](gorsel/k2-sek-03.png)

*Şekil 3. Solda kayıp, sağda IRLS ağırlığı (*δ* = 1; *e* piksel cinsinden artık boyu). Mavi: kare kayıp, ağırlık hep 1; 5 piksellik bir aykırı gözlem 25 birim maliyet getirir. Turuncu: Huber, *e* > 1'de doğrusal; ağırlık 1/*e*. Yeşil: Cauchy, logaritmik; ağırlık 1/(1 + *e*²), *e* = 5'te 0,038. Eğriler TRIGGS (3) biçimindeki *ρ*(*e*²)'dir.*

#### 10. İlk değerin önemi ve yerel minimum

![Türetme kartı: 10. İlk değerin önemi ve yerel minimum](gorsel/k2-tur-10.png)

*Türetme kartı: İlk değerin önemi ve yerel minimum (adımlar numaralı).*

#### 11. Ceres ve SciPy ile seyreklik deseni verme

![Türetme kartı: 11. Ceres ve SciPy ile seyreklik deseni verme](gorsel/k2-tur-11.png)

*Türetme kartı: Ceres ve SciPy ile seyreklik deseni verme (adımlar numaralı).*

```
// Ceres iskeleti (C++) — bu makinede derlenmedi; yapıyı göstermek için.
struct YenidenIzdusum {
  YenidenIzdusum(double u, double v) : u(u), v(v) {}
  template <typename T>
  bool operator()(const T* kamera, const T* nokta, T* r) const {
    T p[3];
    ceres::AngleAxisRotatePoint(kamera, nokta, p);    // R X (eksen-açı ile)
    p[0] += kamera[3]; p[1] += kamera[4]; p[2] += kamera[5];   // + t
    r[0] = T(600.0) * p[0] / p[2] + T(320.0) - T(u);   // f_x X/Z + c_x − u
    r[1] = T(600.0) * p[1] / p[2] + T(240.0) - T(v);
    return true;
  }
  double u, v;
};
// her gözlem k için: 2 artık, 6 kamera, 3 nokta parametresi
problem.AddResidualBlock(
    new ceres::AutoDiffCostFunction<YenidenIzdusum, 2, 6, 3>(new YenidenIzdusum(u[k], v[k])),
    new ceres::CauchyLoss(2.0), kamera[ci[k]], nokta[pi[k]]);
problem.SetParameterBlockConstant(kamera[0]);                                  // ayar: ilk kamera
problem.SetManifold(kamera[1], new ceres::SubsetManifold(6, {3 + k_olcek}));   // ayar: ölçek
options.linear_solver_type = ceres::SPARSE_SCHUR;
ceres::Solve(options, &problem, &ozet);
```

Bu iskelette dönme global eksen-açıdır (kamera başına 6 sayı); Ceres'in demet ayarı örnekleri de böyle yapar. Küçük açılı kamera düzeltmelerinde sorun çıkmaz; 2. bölümdeki sorunlar *θ* ≈ *π* çevresindedir.

### Elle örnek: 1B oyuncak demet ayarı

Bu derste kamera karesi yerine sentetik sahne kullanılır. Elle hesap için problemi bir boyuta indiriyoruz: kameralar ve noktalar bir doğru üstünde. Kamera *j*'nin konumu *c*ⱼ, nokta *i*'nin konumu *p*ᵢ. Kamera noktayı göreli konum olarak ölçer: *z*ᵢⱼ = *p*ᵢ − *c*ⱼ + gürültü. Model doğrusaldır; yapı (seyreklik, ok başı, Schur, ayar) gerçek demet ayarının aynısıdır.

#### Adım 1: veri ve ayar

- Gerçek değerler: *c*₁ = 0, *c*₂ = 1, *p* = (2; 3; 5). İki kamera üç noktayı da görür: 6 gözlem.
- Ölçümler: *z*₁₁ = 2,1, *z*₁₂ = 0,9, *z*₂₁ = 3,0, *z*₂₂ = 2,1, *z*₃₁ = 4,9, *z*₃₂ = 4,0.
- Ayar: bütün *c* ve *p* aynı miktar kaydırılınca ölçümler değişmez (1 serbestlik; 3B'deki 7'nin 1B karşılığı). *c*₁ = 0 sabitlenir. Bilinmeyen *x* = (*p*₁, *p*₂, *p*₃, *c*₂): noktalar önce.
- İlk değer: *c*₂ = 0 (kötü), *p*ᵢ = *z*ᵢ₁: *x*₀ = (2,1; 3,0; 4,9; 0).

#### Adım 2: artık ve Jacobian

- *r*ᵢⱼ = *p*ᵢ − *c*ⱼ − *z*ᵢⱼ. Sıra: 11, 12, 21, 22, 31, 32.
- *r*₀ = (2,1 − 0 − 2,1; 2,1 − 0 − 0,9; 0; 3,0 − 2,1; 0; 4,9 − 4,0) = (0; 1,2; 0; 0,9; 0; 0,9).
- *F*₀ = (1/2)(1,44 + 0,81 + 0,81) = 1,53.
- ∂*r*ᵢⱼ/∂*p*ᵢ = 1, ∂*r*ᵢⱼ/∂*c*₂ = −1 (yalnız *j* = 2 satırlarında). `J = [[1, 0, 0, 0], [1, 0, 0, −1], [0, 1, 0, 0], [0, 1, 0, −1], [0, 0, 1, 0], [0, 0, 1, −1]]`. Her satır kendi noktasının ve kendi kamerasının sütununda doludur.

#### Adım 3: normal denklem ve ok başı

- *H* = *J*ᵀ*J*. Nokta köşegeni: her nokta iki gözlemde, 1² + 1² = 2. Nokta-kamera: her nokta *c*₂ ile bir gözlemde, 1·(−1) = −1. Kamera: üç gözlem, 3·(−1)² = 3. Nokta-nokta blok dışı: ortak gözlem yok, 0. `H = [[2, 0, 0, −1], [0, 2, 0, −1], [0, 0, 2, −1], [−1, −1, −1, 3]]`: ok başı.
- *g* = *J*ᵀ*r*₀: *p*₁: 0 + 1,2 = 1,2; *p*₂: 0,9; *p*₃: 0,9; *c*₂: −(1,2 + 0,9 + 0,9) = −3,0.
- Sağ taraf *b* = −*g*: *b*ₚ = (−1,2; −0,9; −0,9), `b_c = 3,0`.

#### Adım 4: Schur tümleyeniyle çözüm

- *U* = 2*I*, *U*⁻¹ = 0,5*I*. *W* = (−1; −1; −1), *V* = 3.
- *S* = *V* − *W*ᵀ*U*⁻¹*W* = 3 − 0,5·3 = 1,5.
- *W*ᵀ*U*⁻¹*b*ₚ = 0,5·(−1)(−1,2 − 0,9 − 0,9) = 1,5. `b_c′ = 3,0 − 1,5 = 1,5`.
- Δ*c*₂ = 1,5/1,5 = 1,0.
- Geri yerleştir: `Δp_i = 0,5(b_(p,i) − (−1)·1,0)`: Δ*p* = (0,5·(−0,2); 0,5·0,1; 0,5·0,1) = (−0,1; 0,05; 0,05).
- *x*₁ = (2,0; 3,05; 4,95; 1,0). Denetim: tam sistem *H*Δ = −*g* aynı Δ'yı verir (kod: fark 0).
- Yorum: *c*₂ = 1 doğru. Her nokta iki ölçümünün ortalamasıdır: *p*₁ = (2,1 + (0,9 + 1))/2 = 2,0.
- *r*₁ = (−0,1; 0,1; 0,05; −0,05; 0,05; −0,05), *F*₁ = (1/2)(0,01 + 0,01 + 4·0,0025) = 0,015. Model doğrusal olduğu için tek GN adımı en küçüğe ulaşır.

#### Adım 5: ayar serbestliği

- *c*₁'i de serbest bırak: *x* = (*p*₁, *p*₂, *p*₃, *c*₁, *c*₂). *J*'ye *c*₁ sütunu gelir (*j* = 1 satırlarında −1).
- *v* = (1, 1, 1, 1, 1) için her satır 1 − 1 = 0: *Jv* = 0, *Hv* = 0. Hepsini kaydırmak hiçbir artığı değiştirmez.
- *H*'nin özdeğerleri (0; 2; 2; 3; 5): bir sıfır özdeğer, yani GN sistemi tekildir. *c*₁'i sabitlemek bu sıfırı kaldırır.

#### Adım 6: LM adımı (*λ* = 1)

- *H* + *λ* diag(*H*): köşegen iki katına çıkar: *U* = 4*I*, *V* = 6, *W* aynı.
- *S* = 6 − 3/4 = 5,25. *W*ᵀ*U*⁻¹*b*ₚ = 0,25·3,0 = 0,75; `b_c′ = 3,0 − 0,75 = 2,25`. Δ*c*₂ = 2,25/5,25 = 0,428571.
- `Δp_i = (b_(p,i) + Δc_2)/4`: (−1,2 + 0,428571)/4 = −0,192857; (−0,9 + 0,428571)/4 = −0,117857 (iki kez).
- Adım GN adımından kısadır (0,43 < 1). Yeni maliyet *F* = 0,324872. Gerçek azalma 1,53 − 0,324872 = 1,205128. Tahmin (1/2)Δᵀ*H*Δ + *λ*Δᵀ*D*Δ = 1,205128. Kazanç oranı *ϱ* = 1: model doğrusal olduğundan tahmin tamdır. Adım kabul, *λ* → 0,1.

#### Adım 7: gerçek izdüşümde Jacobian

- *f* = 100, ana nokta 0, *R* = *I*, *t* = 0, *X* = (0,5; 0,25; 5). *û* = (100·0,1; 100·0,05) = (10; 5).
- `A = [[100/5, 0, −100·0,5/25], [0, 100/5, −100·0,25/25]] = [[20, 0, −2], [0, 20, −1]]`. Nokta bloğu *C* = *AR* = *A*; öteleme bloğu da *A*.
- `-[X]× = [[0; 5; −0,25], [−5; 0; 0,5], [0,25; −0,5; 0]]`.
- `A(−[X]_(×))`, birinci satır: (20·0 + (−2)·0,25; 20·5 + (−2)(−0,5); 20(−0,25) + 0) = (−0,5; 101; −5). İkinci satır: (20(−5) + (−1)(0,25); 0 + (−1)(−0,5); 20·0,5) = (−100,25; 0,5; 10).
- Normalleştirilmiş formülle denetim (*x* = 0,1, *y* = 0,05): *f*(−*xy*, 1 + *x*², −*y*) = 100(−0,005; 1,01; −0,05) = (−0,5; 101; −5); *f*(−(1 + *y*²), *xy*, *x*) = (−100,25; 0,5; 10). Aynı.
- Yorum: *y* ekseni çevresinde küçük bir dönme (*δω*₂) pikseli *u* yönünde 101 piksel/radyan kaydırır: 1° için 1,76 piksel.

#### Adım 8: sağlam ağırlıklar

- *δ* = 1, artık boyu *e* = 0,5: Huber *w* = 1 (iç değer); Cauchy *w* = 1/(1 + 0,25) = 0,8.
- *e* = 3: Huber *w* = 1/3 = 0,3333; Cauchy *w* = 1/(1 + 9) = 0,1.
- Etki: Huber *ψ* = 0,3333·3 = 1 (= *δ*, sınır); Cauchy *ψ* = 0,1·3 = 0,3. Kare kayıpta *ψ* = 3.

Kodun 1. bölümü bütün bu sayıları yeniden hesaplar (aşağıdaki çıktı).

### Kod: NumPy ve SciPy ile demet ayarı

Dosya: `asama-4/kod/0022_demet_ayari.py`. Ortam: Python 3.12, NumPy 2.5.5, SciPy 1.18.1, OpenCV (contrib) 5.1.0, Matplotlib; yalnız CPU. Bu makinede yaklaşık 2-4 dakika (çoğu seyreklik verilmeyen SciPy; 5. bölüm). Tohum sabit. Bu derste kamera karesi yerine sentetik sahne kullanılır: gerçek kameralar ve noktalar bilinir, her hata ölçülür. Temel parçalar:

- `sapka`, `exp_so3`: `[v]_(×)` (SZ (2.32)) ve Rodrigues (SZ (2.34)); *θ* ≈ 0'da SZ (2.35). `quat_R`: SZ (2.41), *q* içeride normalleştirilir.
- `izdusum`: *X*ᶜ = *R*ⱼ*X*ᵢ + *t*ⱼ, *û* = *π*(*X*ᶜ); bütün gözlemler birlikte (`einsum` ile).
- `jacobian_bloklari`: 3. bölümün *A*, `B = A[−[RX]_(×)| I]`, *C* = *AR* blokları.
- `Problem`: gözlemler ve ayar seçimi. `kol[j, a]`, kamera *j*'nin *a*. parametresinin sütunudur; sabitse −1. `seyrek_J` bloklardan `scipy.sparse` matrisi kurar (noktalar önce). `guncelle`: *X* ← *X* + *δX*, `R ← exp([δω]_(×))R`, *t* ← *t* + *δt*.
- `agirlik`: kare, Huber, Cauchy için `ρ_δ` ve *w* = *ρ*′ (9. bölüm).
- `normal_denklem`: *U*ᵢ blokları (`np.add.at` ile gözlem başına toplanır), *W* (`3n×n_c`), *V*, *g*.
- `coz_schur`: 7. bölüm. `Pinv` *n* tane 3×3 tersi; `T` = *U*⁻¹*W*; `S` = *V* − *W*ᵀ*U*⁻¹*W*; `Δ_c` Cholesky (`cho_factor`) ile; geri yerleştirme. `coz_tam_yogun` ve `coz_tam_seyrek`: aynı sistemin Schur'suz çözümü.
- `lm`: 5. bölümün kuralı; `gn=True` *λ* = 0 ve her adımı kabul eder.
- `sahne`: 10 kamera, 35°'lik yayda, 7 birim uzakta, orijine bakar; 500 nokta 4×3×3 kutuda; *f* = 600, 640×480 görüntü. Görüntü içine düşen gözlemlerin %70'i tutulur (eksik veri). Dünya çerçevesi kamera 0 çerçevesine taşınır. Gürültü *σ* = 1 piksel.
- `baslangic`: dönmeye 2°, ötelemeye ve noktalara 0,1 birim gürültü ekler; ayar parametreleri (kamera 0 ve kamera 1'in ölçek bileşeni) gerçek değerde kalır. Böylece çözüm gerçek çerçevede çıkar ve hatalar doğrudan ölçülür.

```
"""Ders 0022 — Demet ayarı ve seyrek çözüm.

Bölümler:
  1. Elle örnek: 1B oyuncak demet ayarı (2 kamera, 3 nokta), Schur adımı, ayar serbestliği,
     LM adımı, izdüşüm Jacobian'ı ve sağlam ağırlıklar
  2. Dönme parametreleştirmesi: yerel artım, 9 serbest eleman, kuaterniyon (tek kamera pozu)
  3. Sentetik sahne: 10 kamera, 500 nokta; analitik Jacobian'ın sonlu farkla denetimi
  4. Ayar serbestliği: J^T J'nin 7 sıfır özdeğeri; ilk kamera + bir öteleme bileşeni sabit
  5. Kendi LM'imiz (Schur ile) ve GN; SciPy least_squares (jac_sparsity) ile karşılaştırma
  6. Seyreklik deseni çizimi (J, ok başı J^T J, indirgenmiş kamera sistemi)
  7. Schur tümleyenli ve tümleyensiz çözüm: eşitlik ve süre; nokta sayısıyla büyüme
  8. Sağlam kayıp: %5 aykırı gözlemde en küçük kareler, Huber, Cauchy (IRLS) ve SciPy loss
  9. İlk değerin önemi: başlangıç gürültüsüne göre yakınsama oranı
Bu derste kamera karesi yerine sentetik sahne kullanılır (gerçek değer bilinir).
Yalnız CPU, bu makinede yaklaşık 2-4 dakika (çoğu seyreklik verilmeyen SciPy). Tohum sabit.
"""
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)


def baslik(s):
    print(f"\n=== {s} ===")


def esik(ad, deger, sinir, kucuk=True):
    """Doğrulama satırı: değer sınırın altında (ya da üstünde) mı?"""
    gecti = deger < sinir if kucuk else deger > sinir
    isaret = "<" if kucuk else ">"
    print(f"  [{'GEÇTİ' if gecti else 'KALDI'}] {ad}: {deger:.3g} {isaret} {sinir:g}")


def sure_olc(f, tekrar=5, isinma=1):
    """Isınma + tekrar; medyan süre (ms)."""
    for _ in range(isinma):
        f()
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t))


# ---------------------------------------------------------------- dönme araçları (SZ §2.1.4)
def sapka(v):
    """[v]x: çapraz çarpım matrisi (SZ (2.32)). v: (..., 3) -> (..., 3, 3)."""
    v = np.asarray(v, float)
    O = np.zeros(v.shape[:-1] + (3, 3))
    O[..., 0, 1], O[..., 0, 2] = -v[..., 2], v[..., 1]
    O[..., 1, 0], O[..., 1, 2] = v[..., 2], -v[..., 0]
    O[..., 2, 0], O[..., 2, 1] = -v[..., 1], v[..., 0]
    return O


def exp_so3(w):
    """Eksen-açı vektörü w = θ k̂ -> R (Rodrigues, SZ (2.34))."""
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + sapka(w)                   # SZ (2.35): küçük açı
    Kh = sapka(w / th)
    return np.eye(3) + np.sin(th) * Kh + (1 - np.cos(th)) * Kh @ Kh


def log_so3(R):
    """R -> eksen-açı vektörü (OpenCV Rodrigues ile)."""
    return cv2.Rodrigues(np.ascontiguousarray(R))[0].ravel()


def aci_derece(Ra, Rb):
    """İki dönme arasındaki açı (derece): R_a R_b^T'nin dönme açısı."""
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def quat_R(q):
    """Birim kuaterniyon q = (x, y, z, w) -> R (SZ (2.41)); q burada normalleştirilir."""
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ================================================================ 1. Elle örnek
baslik("1. Elle örnek: 1B oyuncak demet ayarı")
# Ölçüm z_ij = p_i - c_j; c_1 = 0 sabit (ayar), bilinmeyen x = (p1, p2, p3, c2): noktalar önce.
z = {(1, 1): 2.1, (1, 2): 0.9, (2, 1): 3.0, (2, 2): 2.1, (3, 1): 4.9, (3, 2): 4.0}
gozlem = sorted(z)                                    # (i, j) sırası: 11, 12, 21, 22, 31, 32


def oyuncak_r(x):
    p, c2 = x[:3], x[3]
    c = {1: 0.0, 2: c2}
    return np.array([p[i - 1] - c[j] - z[(i, j)] for i, j in gozlem])


J = np.zeros((6, 4))
for k, (i, j) in enumerate(gozlem):
    J[k, i - 1] = 1.0                                 # ∂r/∂p_i
    if j == 2:
        J[k, 3] = -1.0                                # ∂r/∂c_2
x0 = np.array([2.1, 3.0, 4.9, 0.0])
r0 = oyuncak_r(x0)
H = J.T @ J
g = J.T @ r0
print("J =\n", J)
print("r0 =", r0, " F0 = 0.5*|r0|^2 =", 0.5 * r0 @ r0)
print("H = J^T J =\n", H)
print("g = J^T r0 =", g)
# Schur: noktaları ele
Hpp, Hpc, Hcc = H[:3, :3], H[:3, 3:], H[3:, 3:]
bp, bc = -g[:3], -g[3:]
S = Hcc - Hpc.T @ np.linalg.solve(Hpp, Hpc)
bc2 = bc - Hpc.T @ np.linalg.solve(Hpp, bp)
dc = np.linalg.solve(S, bc2)
dp = np.linalg.solve(Hpp, bp - Hpc @ dc)
print("S =", S.ravel(), " b_c' =", bc2, " Δc2 =", dc, " Δp =", dp)
dtam = np.linalg.solve(H, -g)
print("tam çözüm Δ =", dtam)
x1 = x0 + dtam
r1 = oyuncak_r(x1)
print("x1 =", x1, " r1 =", r1, " F1 =", 0.5 * r1 @ r1)
esik("Schur ile tam çözüm farkı", np.abs(np.r_[dp, dc] - dtam).max(), 1e-12)
# Ayar serbestliği: c1 de serbest olsun
Jg = np.zeros((6, 5))
for k, (i, j) in enumerate(gozlem):
    Jg[k, i - 1] = 1.0
    Jg[k, 3 + j - 1] = -1.0
Hg = Jg.T @ Jg
print("c1 serbest: H·(1,1,1,1,1) =", Hg @ np.ones(5), " özdeğerler:", np.linalg.eigvalsh(Hg))
# LM adımı, λ = 1, D = diag(H)
lam = 1.0
D = np.diag(np.diag(H))
dlm = np.linalg.solve(H + lam * D, -g)
F0, Flm = 0.5 * r0 @ r0, 0.5 * oyuncak_r(x0 + dlm) @ oyuncak_r(x0 + dlm)
tahmin = 0.5 * dlm @ H @ dlm + lam * dlm @ D @ dlm
print("LM λ=1: Δ =", dlm, f" F = {Flm:.6f}  tahmin edilen azalma = {tahmin:.6f}"
      f"  gerçek azalma = {F0 - Flm:.6f}  kazanç oranı = {(F0 - Flm) / tahmin:.6f}")
# İzdüşüm Jacobian'ı: f = 100, ana nokta 0, R = I, t = 0, X = (0.5, 0.25, 5)
f0 = 100.0
Xc = np.array([0.5, 0.25, 5.0])
A = np.array([[f0 / Xc[2], 0, -f0 * Xc[0] / Xc[2] ** 2], [0, f0 / Xc[2], -f0 * Xc[1] / Xc[2] ** 2]])
print("u =", f0 * Xc[:2] / Xc[2], " ∂u/∂X_c =\n", A)
print("-[X_c]x =\n", -sapka(Xc), "\n∂u/∂ω =\n", A @ -sapka(Xc))
for s in [0.5, 3.0]:
    print(f"|r| = {s}, δ = 1: Huber ağırlığı = {min(1, 1 / s):.4f}, Cauchy ağırlığı = {1 / (1 + s * s):.4f}")


# ================================================================ ortak BA araçları
def izdusum(Rs, ts, X, K, ci, pi):
    """Her gözlem için u = π(K (R_j X_i + t_j)). Döner: uv (N,2), RX (N,3), Xc (N,3)."""
    RX = np.einsum("nab,nb->na", Rs[ci], X[pi])
    Xc = RX + ts[ci]
    uv = np.stack([K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2],
                   K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]], 1)
    return uv, RX, Xc


def jacobian_bloklari(Rs, ts, X, K, ci, pi):
    """Gözlem başına kamera bloğu B (2x6: δω, δt) ve nokta bloğu C (2x3)."""
    _, RX, Xc = izdusum(Rs, ts, X, K, ci, pi)
    iz = 1.0 / Xc[:, 2]
    A = np.zeros((len(ci), 2, 3))                     # ∂u/∂X_c
    A[:, 0, 0] = K[0, 0] * iz
    A[:, 0, 2] = -K[0, 0] * Xc[:, 0] * iz ** 2
    A[:, 1, 1] = K[1, 1] * iz
    A[:, 1, 2] = -K[1, 1] * Xc[:, 1] * iz ** 2
    B = np.concatenate([A @ -sapka(RX), A], axis=2)   # ∂X_c/∂δω = -[R X]x, ∂X_c/∂δt = I
    C = A @ Rs[ci]                                    # ∂X_c/∂X = R
    return B, C


class Problem:
    """Gözlemler, sabit iç parametre K ve ayar seçimi (sabit kamera sütunları)."""

    def __init__(self, K, ci, pi, z, m, n, sabit_kamera=0, olcek=None):
        self.K, self.ci, self.pi, self.z, self.m, self.n = K, ci, pi, z, m, n
        kol = -np.ones((m, 6), int)                   # kamera parametresi -> sütun (−1: sabit)
        k = 0
        for j in range(m):
            for a in range(6):
                if j == sabit_kamera:
                    continue
                if olcek is not None and (j, a) == olcek:
                    continue
                kol[j, a] = k
                k += 1
        self.kol, self.nc = kol, k
        self.N = 3 * n + self.nc                       # sıralama: noktalar önce, kameralar sonra

    def artik(self, Rs, ts, X):
        return (izdusum(Rs, ts, X, self.K, self.ci, self.pi)[0] - self.z).ravel()

    def seyrek_J(self, Rs, ts, X):
        """Tam seyrek Jacobian (2N_g x (3n + nc)), noktalar önce."""
        B, C = jacobian_bloklari(Rs, ts, X, self.K, self.ci, self.pi)
        Ng = len(self.ci)
        sat = np.repeat(np.arange(2 * Ng).reshape(Ng, 2, 1), 3, axis=2)
        sut = np.broadcast_to((3 * self.pi)[:, None, None] + np.arange(3), (Ng, 2, 3))
        Jp = sp.csr_matrix((C.ravel(), (sat.ravel(), sut.ravel())), shape=(2 * Ng, 3 * self.n))
        kc = self.kol[self.ci]                         # (Ng, 6)
        maske = np.broadcast_to(kc[:, None, :] >= 0, (Ng, 2, 6))
        sat6 = np.repeat(np.arange(2 * Ng).reshape(Ng, 2, 1), 6, axis=2)
        sut6 = np.broadcast_to(kc[:, None, :], (Ng, 2, 6))
        Jc = sp.csr_matrix((B[maske], (sat6[maske], sut6[maske])), shape=(2 * Ng, self.nc))
        return sp.hstack([Jp, Jc]).tocsr(), B, C

    def guncelle(self, Rs, ts, X, d):
        """Δ'yı uygula: noktalar toplanır, dönme yerel artımla R <- exp([δω]x) R."""
        X2 = X + d[:3 * self.n].reshape(-1, 3)
        dc = d[3 * self.n:]
        Rs2, ts2 = Rs.copy(), ts.copy()
        for j in range(self.m):
            v = np.where(self.kol[j] >= 0, dc[np.maximum(self.kol[j], 0)], 0.0)
            Rs2[j] = exp_so3(v[:3]) @ Rs[j]
            ts2[j] = ts[j] + v[3:]
        return Rs2, ts2, X2


def agirlik(r2, kayip, delta):
    """Radyal sağlam kayıp (Triggs (3)): ρ_δ(s) = δ² ρ(s/δ²), s = |r_ij|². Döner ρ_δ ve ρ'."""
    if kayip == "kare":
        return r2, np.ones_like(r2)
    zz = r2 / delta ** 2
    if kayip == "huber":
        rho = np.where(zz <= 1, zz, 2 * np.sqrt(zz) - 1)
        w = np.where(zz <= 1, 1.0, 1 / np.sqrt(np.maximum(zz, 1e-300)))
    else:                                              # cauchy
        rho, w = np.log1p(zz), 1 / (1 + zz)
    return delta ** 2 * rho, w


def maliyet(pr, Rs, ts, X, kayip="kare", delta=1.0):
    r = pr.artik(Rs, ts, X).reshape(-1, 2)
    if not np.all(np.isfinite(r)):
        return np.inf
    return 0.5 * agirlik((r ** 2).sum(1), kayip, delta)[0].sum()


def normal_denklem(pr, Rs, ts, X, kayip, delta):
    """Ağırlıklı (IRLS) normal denklem parçaları: H_pp blokları, H_pc, H_cc, g."""
    r = pr.artik(Rs, ts, X).reshape(-1, 2)
    _, w = agirlik((r ** 2).sum(1), kayip, delta)
    Jt, B, C = pr.seyrek_J(Rs, ts, X)
    W = sp.diags(np.repeat(w, 2))
    g = Jt.T @ (W @ r.ravel())
    Hpp = np.zeros((pr.n, 3, 3))
    np.add.at(Hpp, pr.pi, np.einsum("kai,kaj->kij", C * w[:, None, None], C))
    Jp, Jc = Jt[:, :3 * pr.n], Jt[:, 3 * pr.n:]
    Hpc = (Jp.T @ (W @ Jc)).toarray()                 # (3n, nc)
    Hcc = (Jc.T @ (W @ Jc)).toarray()
    return Jt, W, Hpp, Hpc, Hcc, g


def coz_schur(Hpp, Hpc, Hcc, g, lam):
    """(H + λ diag H) Δ = -g; noktalar Schur tümleyeniyle elenir (Triggs (19), SZ (7.56))."""
    n = Hpp.shape[0]
    Hppd = Hpp.copy()
    idx = np.arange(3)
    Hppd[:, idx, idx] *= (1 + lam)
    Hccd = Hcc + lam * np.diag(np.diag(Hcc))
    Pinv = np.linalg.inv(Hppd)                        # n tane 3x3 ters
    bp, bc = -g[:3 * n].reshape(n, 3), -g[3 * n:]
    Hpc3 = Hpc.reshape(n, 3, -1)
    T = np.einsum("nij,njc->nic", Pinv, Hpc3)          # H_pp^-1 H_pc (blok blok)
    S = Hccd - np.einsum("nic,nid->cd", Hpc3, T)       # indirgenmiş kamera sistemi
    bc2 = bc - np.einsum("nic,ni->c", T, bp)           # b_c - H_cp H_pp^-1 b_p (H_pp simetrik)
    dc = cho_solve(cho_factor(S), bc2)
    dp = np.einsum("nij,nj->ni", Pinv, bp - np.einsum("nic,c->ni", Hpc3, dc))
    return np.r_[dp.ravel(), dc], S


def coz_tam_yogun(H, g, lam):
    """Tümleyensiz: tam H (yoğun dizi) sönümlenir, Cholesky ile çözülür."""
    Hd = H.copy()
    Hd[np.diag_indices_from(Hd)] *= (1 + lam)
    return cho_solve(cho_factor(Hd, overwrite_a=True), -g)


def coz_tam_seyrek(H, g, lam):
    """Tümleyensiz: tam H (seyrek csc) sönümlenir, SuperLU (spsolve) ile çözülür."""
    return spsolve((H + lam * sp.diags(H.diagonal())).tocsc(), -g)


def lm(pr, Rs, ts, X, kayip="kare", delta=1.0, lam0=1e-3, en_cok=100, gn=False, gecmis=None):
    """Levenberg-Marquardt (Ders 13 kuralı): kabulde λ/10, retde 10λ. gn=True: λ = 0, hep kabul."""
    F = maliyet(pr, Rs, ts, X, kayip, delta)
    lam = 0.0 if gn else lam0
    if gecmis is not None:
        gecmis.append(F)
    for it in range(en_cok):
        Jt, W, Hpp, Hpc, Hcc, g = normal_denklem(pr, Rs, ts, X, kayip, delta)
        while True:
            d, _ = coz_schur(Hpp, Hpc, Hcc, g, lam)
            R2, t2, X2 = pr.guncelle(Rs, ts, X, d)
            F2 = maliyet(pr, R2, t2, X2, kayip, delta)
            if gn or F2 < F:
                break
            lam *= 10
            if lam > 1e12:
                return Rs, ts, X, F, it
        dF = F - F2
        Rs, ts, X, F = R2, t2, X2, F2
        if not gn:
            lam = max(lam / 10, 1e-12)
        if gecmis is not None:
            gecmis.append(F)
        if not np.isfinite(F) or abs(dF) < 1e-10 * max(F, 1e-12):
            break
    return Rs, ts, X, F, it + 1


# ================================================================ 2. Dönme parametreleştirmesi
baslik("2. Dönme parametreleştirmesi: tek kamera pozu")
rng = np.random.default_rng(22)
K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
Xt = rng.uniform([-1.5, -1, 4], [1.5, 1, 7], size=(60, 3))
R_g, t_g = exp_so3([0.1, -0.2, 0.05]), np.array([0.2, -0.1, 0.3])
u_g = (Xt @ R_g.T + t_g) @ K.T
u_obs = u_g[:, :2] / u_g[:, 2:] + rng.normal(0, 1.0, (60, 2))


def poz_artik(R, t):
    u = (Xt @ R.T + t) @ K.T
    return (u[:, :2] / u[:, 2:] - u_obs).ravel()


R_bas = exp_so3([0.13, -0.17, 0.08])
t_bas = t_g + 0.05
# (a) tanjant uzayında yerel artım: R = exp([δω]x) R_bas, 6 parametre
a = least_squares(lambda v: poz_artik(exp_so3(v[:3]) @ R_bas, v[3:]), np.r_[np.zeros(3), t_bas],
                  method="lm", xtol=1e-14, ftol=1e-14)
Ra = exp_so3(a.x[:3]) @ R_bas
# (b) R'nin dokuz elemanı serbest: 12 parametre
b = least_squares(lambda v: poz_artik(v[:9].reshape(3, 3), v[9:]), np.r_[R_bas.ravel(), t_bas],
                  method="lm", xtol=1e-14, ftol=1e-14)
Rb = b.x[:9].reshape(3, 3)
# (c) kuaterniyon, izdüşümde normalleştirilir: 7 parametre
qb = np.r_[cv2.Rodrigues(R_bas)[0].ravel(), 0]
th = np.linalg.norm(qb[:3])
qb = np.r_[np.sin(th / 2) * qb[:3] / th, np.cos(th / 2)]
c = least_squares(lambda v: poz_artik(quat_R(v[:4]), v[4:]), np.r_[qb, t_bas],
                  method="lm", xtol=1e-14, ftol=1e-14)
Rc = quat_R(c.x[:4])
for ad, s, R in [("yerel artım (6)", a, Ra), ("9 eleman (12)", b, Rb), ("kuaterniyon (7)", c, Rc)]:
    ozd = np.linalg.eigvalsh(s.jac.T @ s.jac)
    Rn = R / np.cbrt(np.linalg.det(R))               # ölçeği ayıkla: det = 1
    print(f"{ad:16s}: maliyet = {s.cost:.4f}  det R = {np.linalg.det(R):.4g}"
          f"  |R'^T R' - I|_F = {np.linalg.norm(Rn.T @ Rn - np.eye(3)):.2e} (R' = R/det^(1/3))"
          f"  J^TJ en küçük/en büyük özdeğer = {ozd[0] / ozd[-1]:.2e}")
print(f"kuaterniyon normu = {np.linalg.norm(c.x[:4]):.5f}  (izdüşüm q/|q| kullanır; |q| yönü boşta)")
print(f"gerçek pozla dönme farkı: yerel artım {aci_derece(Ra, R_g):.4f}°, kuaterniyon {aci_derece(Rc, R_g):.4f}°")
esik("yerel artım R'si dikgen (|R^T R - I|)", np.linalg.norm(Ra.T @ Ra - np.eye(3)), 1e-12)
Rbn = Rb / np.cbrt(np.linalg.det(Rb))
esik("9 eleman: ölçeği ayıklanmış R' bile dikgen değil", np.linalg.norm(Rbn.T @ Rbn - np.eye(3)), 1e-4, kucuk=False)
esik("kuaterniyon J^TJ tekil (oran)", np.linalg.eigvalsh(c.jac.T @ c.jac)[0]
     / np.linalg.eigvalsh(c.jac.T @ c.jac)[-1], 1e-12)


# ================================================================ 3. Sentetik sahne
def sahne(n, m=10, tohum=22, tut=0.7, sigma=1.0):
    """m kamera yay üstünde, n nokta kutuda. Dünya çerçevesi = kamera 0 çerçevesi."""
    rg = np.random.default_rng(tohum)
    X = rg.uniform([-2, -1.5, -1.5], [2, 1.5, 1.5], size=(n, 3))
    Rs, ts = np.zeros((m, 3, 3)), np.zeros((m, 3))
    for j, phi in enumerate(np.radians(np.linspace(-35, 35, m))):
        Cj = np.array([7 * np.sin(phi), -0.5 + 0.3 * (-1) ** j, -7 * np.cos(phi)])
        zc = -Cj / np.linalg.norm(Cj)                 # orijine bak
        xc = np.cross(zc, [0, -1, 0])
        xc /= np.linalg.norm(xc)
        yc = np.cross(zc, xc)
        Rs[j] = np.stack([xc, yc, zc])
        ts[j] = -Rs[j] @ Cj
    R0, t0 = Rs[0].copy(), ts[0].copy()               # kamera 0 çerçevesine taşı
    X = X @ R0.T + t0
    for j in range(m):
        ts[j] = ts[j] - Rs[j] @ R0.T @ t0
        Rs[j] = Rs[j] @ R0.T
    ci, pi = np.meshgrid(np.arange(m), np.arange(n), indexing="ij")
    ci, pi = ci.ravel(), pi.ravel()
    uv, _, Xc = izdusum(Rs, ts, X, K, ci, pi)
    gor = (Xc[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < 640) & (uv[:, 1] >= 0) & (uv[:, 1] < 480)
    gor &= rg.random(len(ci)) < tut
    sayi = np.bincount(pi[gor], minlength=n)
    gor &= sayi[pi] >= 2                              # en az iki kamerada görünen noktalar
    ci, pi, uv = ci[gor], pi[gor], uv[gor]
    tutulan, pi = np.unique(pi, return_inverse=True)  # hiç görünmeyen noktaları at, yeniden numarala
    X = X[tutulan]
    z = uv + rg.normal(0, sigma, uv.shape)
    return Rs, ts, X, ci, pi, z


def baslangic(Rs, ts, X, olcek_kol, tohum=7, rot_deg=2.0, t_sig=0.1, x_sig=0.1):
    """Gerçek değeri boz; kamera 0 ve kamera 1'in ölçek bileşeni gerçek kalır (ayar)."""
    rg = np.random.default_rng(tohum)
    R0, t0, X0 = Rs.copy(), ts.copy(), X + rg.normal(0, x_sig, X.shape)
    for j in range(1, len(Rs)):
        R0[j] = exp_so3(rg.normal(0, np.radians(rot_deg), 3)) @ Rs[j]
        e = rg.normal(0, t_sig, 3)
        if j == 1:
            e[olcek_kol] = 0.0
        t0[j] = ts[j] + e
    return R0, t0, X0


baslik("3. Sentetik sahne ve Jacobian denetimi")
m = 10
Rs, ts, X, ci, pi, zobs = sahne(500, m)
n = len(X)
k_olcek = int(np.argmax(np.abs(ts[1])))               # kamera 1'in en büyük öteleme bileşeni
pr = Problem(K, ci, pi, zobs, m, n, sabit_kamera=0, olcek=(1, 3 + k_olcek))
print(f"kamera {m}, nokta {n}, gözlem {len(ci)} (nokta başına ortalama {len(ci) / n:.2f} kamera)")
print(f"artık sayısı {2 * len(ci)}, parametre {pr.N} = 3·{n} nokta + {pr.nc} kamera"
      f" (6·{m} − 7 ayar), kamera 1 sabit bileşen t[{k_olcek}] = {ts[1][k_olcek]:.4f}")
Rb0, tb0, Xb0 = baslangic(Rs, ts, X, k_olcek)
Jt, B, C = pr.seyrek_J(Rb0, tb0, Xb0)
print(f"J: {Jt.shape[0]}x{Jt.shape[1]}, sıfır olmayan {Jt.nnz} (yoğunluk %{100 * Jt.nnz / np.prod(Jt.shape):.3f})")
# sonlu farkla denetim: rastgele 40 sütun
r_b = pr.artik(Rb0, tb0, Xb0)
en_buyuk = 0.0
for kol in np.random.default_rng(1).choice(pr.N, 40, replace=False):
    e = np.zeros(pr.N)
    e[kol] = 1e-6
    fd = (pr.artik(*pr.guncelle(Rb0, tb0, Xb0, e)) - pr.artik(*pr.guncelle(Rb0, tb0, Xb0, -e))) / 2e-6
    an = Jt[:, kol].toarray().ravel()
    en_buyuk = max(en_buyuk, np.abs(fd - an).max() / max(np.abs(an).max(), 1e-12))
esik("analitik J ile merkezî fark (göreli en büyük fark, 40 sütun)", en_buyuk, 1e-6)

# ================================================================ 4. Ayar serbestliği
baslik("4. Ayar serbestliği")
pr_serbest = Problem(K, ci, pi, zobs, m, n, sabit_kamera=-1, olcek=None)
Jf = pr_serbest.seyrek_J(Rs, ts, X)[0]
ozd = np.linalg.eigvalsh((Jf.T @ Jf).toarray())
print("bütün kameralar serbest: parametre", pr_serbest.N)
print("en küçük 9 özdeğer / en büyük:", ozd[:9] / ozd[-1])
esik("7. özdeğer / 8. özdeğer", ozd[6] / ozd[7], 1e-8)
ozd2 = np.linalg.eigvalsh((Jt.T @ Jt).toarray())
print(f"kamera 0 + t1[{k_olcek}] sabit: en küçük özdeğer / en büyük = {ozd2[0] / ozd2[-1]:.3e}")
esik("sabitlenmiş sistemin en küçük göreli özdeğeri", ozd2[0] / ozd2[-1], 1e-12, kucuk=False)
# 7 boş yönü elle kur: öteleme (3), dönme (3), ölçek (1); J v ≈ 0 olmalı
bos = []
for a in range(3):                                    # dünya ötelemesi X -> X + e_a, t_j -> t_j - R_j e_a
    v = np.zeros(pr_serbest.N)
    v[3 * np.arange(n) + a] = 1
    for j in range(m):
        v[3 * n + 6 * j + 3:3 * n + 6 * j + 6] = -Rs[j][:, a]
    bos.append(v)
for a in range(3):                                    # dünya dönmesi X -> X + e_a x X, R_j -> R_j exp(-[e_a])
    ea = np.eye(3)[a]
    v = np.zeros(pr_serbest.N)
    v[:3 * n] = np.cross(ea, X).ravel()
    for j in range(m):
        v[3 * n + 6 * j:3 * n + 6 * j + 3] = -Rs[j] @ ea  # sol artım: R exp(-[e]) = exp(-[R e]) R
    bos.append(v)
v = np.zeros(pr_serbest.N)                            # ölçek: X -> (1+ε) X, t -> (1+ε) t
v[:3 * n] = X.ravel()
for j in range(m):
    v[3 * n + 6 * j + 3:3 * n + 6 * j + 6] = ts[j]
bos.append(v)
oran = [np.linalg.norm(Jf @ v) / np.linalg.norm(v) for v in bos]
print("|J v|/|v| (öteleme x3, dönme x3, ölçek):", np.array(oran))
esik("en büyük |J v|/|v| (gerçek durumda)", max(oran), 1e-9)

# ================================================================ 5. LM, GN, SciPy
baslik("5. Kendi LM'imiz (Schur) ve SciPy least_squares")
F_bas = maliyet(pr, Rb0, tb0, Xb0)
gec_lm, gec_gn = [], []
t0 = time.perf_counter()
R_lm, t_lm, X_lm, F_lm, it_lm = lm(pr, Rb0, tb0, Xb0, gecmis=gec_lm)
sure_lm = time.perf_counter() - t0
_, _, _, F_gn, it_gn = lm(pr, Rb0, tb0, Xb0, gn=True, en_cok=30, gecmis=gec_gn)
Ng = len(ci)
rms = np.sqrt(2 * F_lm / (2 * Ng))                   # bileşen başına RMS
print(f"başlangıç maliyeti {F_bas:.1f}; LM: {it_lm} yineleme, {sure_lm:.2f} s, maliyet {F_lm:.4f},"
      f" RMS yeniden izdüşüm {rms:.4f} px")
print(f"GN: {it_gn} yineleme, maliyet {F_gn:.4f}")
beklenen = np.sqrt((2 * Ng - pr.N) / (2 * Ng))
print(f"beklenen RMS ≈ σ·sqrt((2N_g − N)/(2N_g)) = {beklenen:.4f} px")
dn = np.sqrt(((X_lm - X) ** 2).sum(1).mean())
dn0 = np.sqrt(((Xb0 - X) ** 2).sum(1).mean())
dr0 = [aci_derece(Rb0[j], Rs[j]) for j in range(m)]
dr = [aci_derece(R_lm[j], Rs[j]) for j in range(m)]
print(f"nokta RMSE: başlangıç {dn0:.4f} -> {dn:.4f} birim")
print("kamera dönme hatası (°) başlangıç:", np.round(dr0, 3))
print("kamera dönme hatası (°) son      :", np.round(dr, 3))
esik("RMS yeniden izdüşümün beklenenden sapması (px)", abs(rms - beklenen), 0.05)
esik("son / başlangıç en büyük dönme hatası", max(dr) / max(dr0), 0.1)

# SciPy: parametre vektörü = noktalar + serbest kameralar (global eksen-açı + t)
w_bas = np.array([log_so3(R) for R in Rb0])


def paket(Rs_, ts_, X_):
    cam = np.concatenate([np.array([log_so3(R) for R in Rs_]), ts_], 1)
    return np.r_[X_.ravel(), cam[pr.kol >= 0]]


def scipy_artik(x, prb=pr):
    X_ = x[:3 * n].reshape(-1, 3)
    cam = np.concatenate([np.array([log_so3(R) for R in Rb0]), tb0], 1)
    cam[pr.kol >= 0] = x[3 * n:]
    Rs_ = np.array([exp_so3(w) for w in cam[:, :3]])
    return prb.artik(Rs_, cam[:, 3:], X_)


# seyreklik deseni: her gözlemin 2 satırı, kendi noktasının 3 ve kendi kamerasının 6 sütununa bağlı
A_desen = sp.lil_matrix((2 * Ng, pr.N), dtype=np.int8)
for k in range(Ng):
    A_desen[2 * k:2 * k + 2, 3 * pi[k]:3 * pi[k] + 3] = 1
    for c_ in pr.kol[ci[k]][pr.kol[ci[k]] >= 0]:
        A_desen[2 * k:2 * k + 2, 3 * n + c_] = 1
x_bas = paket(Rb0, tb0, Xb0)
t0 = time.perf_counter()
s_sey = least_squares(scipy_artik, x_bas, jac_sparsity=A_desen, method="trf", x_scale="jac",
                      ftol=1e-10, xtol=1e-10)
sure_sey = time.perf_counter() - t0
print(f"SciPy trf + jac_sparsity: {s_sey.nfev} çağrı, {sure_sey:.2f} s, maliyet {s_sey.cost:.4f}")
esik("SciPy ile kendi LM'imizin göreli maliyet farkı", abs(s_sey.cost - F_lm) / F_lm, 1e-4)
t0 = time.perf_counter()
s_yog = least_squares(scipy_artik, x_bas, method="trf", x_scale="jac", ftol=1e-10, xtol=1e-10)
sure_yog = time.perf_counter() - t0
print(f"SciPy trf, seyreklik yok (yoğun J, her sütun için ayrı sonlu fark): {s_yog.nfev} çağrı,"
      f" {sure_yog:.2f} s, maliyet {s_yog.cost:.4f}; süre oranı {sure_yog / sure_sey:.0f}x")

# ================================================================ 6. Seyreklik çizimi
baslik("6. Seyreklik deseni")
n_k = 30                                              # çizim için küçük alt problem
sec = pi < n_k
pr_k = Problem(K, ci[sec], pi[sec], zobs[sec], m, n_k, sabit_kamera=0, olcek=(1, 3 + k_olcek))
Jk = pr_k.seyrek_J(Rs, ts, X[:n_k])[0]
Hk = (Jk.T @ Jk).toarray()
Sk = coz_schur(*normal_denklem(pr_k, Rs, ts, X[:n_k], "kare", 1.0)[2:], 0.0)[1]
H_tam = (Jt.T @ Jt)
print(f"alt problem: J {Jk.shape}, H {Hk.shape}, S {Sk.shape}")
print(f"tam problem: H {H_tam.shape}, sıfır olmayan {H_tam.nnz} (yoğunluk %{100 * H_tam.nnz / np.prod(H_tam.shape):.2f});"
      f" H_pp bloğu köşegen: nokta-nokta blok dışı sıfır olmayan eleman sayısı {np.count_nonzero(H_tam[:3 * n, :3 * n].toarray() * (1 - np.kron(np.eye(n), np.ones((3, 3)))))}")
fig, ax = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.3, 1, 0.7]})
ax[0].spy(Jk, markersize=1.2, aspect="auto")
ax[0].axvline(3 * n_k - 0.5, color="C1", lw=1)
ax[0].set_title(f"J ({Jk.shape[0]}x{Jk.shape[1]}): solda nokta, sağda kamera sütunları", fontsize=9)
ax[1].spy(Hk, markersize=1.5)
ax[1].axvline(3 * n_k - 0.5, color="C1", lw=1)
ax[1].axhline(3 * n_k - 0.5, color="C1", lw=1)
ax[1].set_title("J^T J: ok başı (blok köşegen H_pp + kenar)", fontsize=9)
ax[2].spy(np.abs(Sk) > 1e-9 * np.abs(Sk).max(), markersize=3)
ax[2].set_title(f"Schur tümleyeni S ({Sk.shape[0]}x{Sk.shape[1]})", fontsize=9)
fig.tight_layout()
fig.savefig(CIKTI / "0022_seyreklik.png", dpi=110)
plt.close(fig)
print("yazıldı: 0022_seyreklik.png")

# ================================================================ 7. Schur ile ve Schur'suz süre
baslik("7. Schur tümleyenli ve tümleyensiz çözüm")
Jt_, W_, Hpp_, Hpc_, Hcc_, g_ = normal_denklem(pr, Rb0, tb0, Xb0, "kare", 1.0)
d_s = coz_schur(Hpp_, Hpc_, Hcc_, g_, 1e-3)[0]
H_ = (Jt_.T @ (W_ @ Jt_)).tocsc()
d_y = coz_tam_yogun(H_.toarray(), g_, 1e-3)
d_sy = coz_tam_seyrek(H_, g_, 1e-3)
fark = max(np.abs(d_s - d_y).max(), np.abs(d_s - d_sy).max()) / np.abs(d_y).max()
esik("Schur ile tam çözüm göreli farkı", fark, 1e-8)
satirlar = []
for nn in [500, 1000, 2000, 3000]:
    Rs_n, ts_n, X_n, ci_n, pi_n, z_n = sahne(nn, m)
    nn = len(X_n)
    pr_n = Problem(K, ci_n, pi_n, z_n, m, nn, sabit_kamera=0, olcek=(1, 3 + k_olcek))
    R_n0, t_n0, X_n0 = baslangic(Rs_n, ts_n, X_n, k_olcek)
    parca = normal_denklem(pr_n, R_n0, t_n0, X_n0, "kare", 1.0)
    Jn, Wn, a1, a2, a3, gn_ = parca
    Hs = (Jn.T @ (Wn @ Jn)).tocsc()                  # tam H bir kez kurulur; süreye girmez
    Hy = Hs.toarray()
    t_s = sure_olc(lambda: coz_schur(a1, a2, a3, gn_, 1e-3))
    t_sy = sure_olc(lambda: coz_tam_seyrek(Hs, gn_, 1e-3))
    t_y = sure_olc(lambda: coz_tam_yogun(Hy, gn_, 1e-3), tekrar=3)
    del Hy
    satirlar.append((nn, pr_n.N, t_y, t_sy, t_s))
print(" nokta  parametre  yoğun Cholesky (ms)  seyrek tam LU (ms)  Schur (ms)  yoğun/Schur")
for nn, N_, a_, b_, c_ in satirlar:
    print(f"{nn:6d} {N_:10d} {a_:20.1f} {b_:19.1f} {c_:11.1f} {a_ / c_:11.1f}")
esik("500 noktada Schur hızlanması (yoğun/Schur)", satirlar[0][2] / satirlar[0][4], 1.0, kucuk=False)

# ================================================================ 8. Sağlam kayıp
baslik("8. Sağlam kayıp: %5 aykırı gözlem")
rg = np.random.default_rng(5)
z_ayk = zobs.copy()
ayk = rg.random(Ng) < 0.05
z_ayk[ayk] = rg.uniform([0, 0], [640, 480], (ayk.sum(), 2))
pr_a = Problem(K, ci, pi, z_ayk, m, n, sabit_kamera=0, olcek=(1, 3 + k_olcek))
print(f"aykırı gözlem: {ayk.sum()} / {Ng}")
sonuc = {}
for ad, kayip in [("kare", "kare"), ("Huber δ=2", "huber"), ("Cauchy δ=2", "cauchy")]:
    t0 = time.perf_counter()
    R_, t_, X_, F_, it_ = lm(pr_a, Rb0, tb0, Xb0, kayip=kayip, delta=2.0)
    r_ = pr_a.artik(R_, t_, X_).reshape(-1, 2)
    ic_rms = np.sqrt((r_[~ayk] ** 2).sum(1).mean() / 2)
    e3 = np.linalg.norm(X_ - X, axis=1)               # nokta başına 3B hata
    dr_ = np.mean([aci_derece(R_[j], Rs[j]) for j in range(m)])
    sonuc[ad] = np.median(e3)
    print(f"{ad:11s}: {it_:3d} yineleme, {time.perf_counter() - t0:4.2f} s; iç değer RMS {ic_rms:6.3f} px,"
          f" 3B hata medyanı {np.median(e3):.4f}, hatası > 0.1 olan nokta %{100 * np.mean(e3 > 0.1):.1f},"
          f" ortalama dönme hatası {dr_:.4f}°")
s_hub = least_squares(scipy_artik, x_bas, kwargs={"prb": pr_a}, jac_sparsity=A_desen, method="trf", x_scale="jac", loss="huber", f_scale=2.0)
e3 = np.linalg.norm(s_hub.x[:3 * n].reshape(-1, 3) - X, axis=1)
print(f"SciPy loss='huber', f_scale=2 (bileşen başına): {s_hub.nfev} çağrı, 3B hata medyanı {np.median(e3):.4f},"
      f" hatası > 0.1 olan nokta %{100 * np.mean(e3 > 0.1):.1f}")
print(f"aykırısız veride (5. bölüm) 3B hata medyanı: {np.median(np.linalg.norm(X_lm - X, axis=1)):.4f}")
esik("Cauchy 3B hata medyanı / kare 3B hata medyanı", sonuc["Cauchy δ=2"] / sonuc["kare"], 0.1)

# ================================================================ 9. İlk değerin önemi
baslik("9. İlk değerin önemi")
duzey = [(2, 0.1), (10, 0.5), (20, 1.0), (40, 2.0)]
basari = []
for rot, sig in duzey:
    say = 0
    for tohum in range(5):
        R0_, t0_, X0_ = baslangic(Rs, ts, X, k_olcek, tohum=100 + tohum, rot_deg=rot, t_sig=sig, x_sig=sig)
        R_, t_, X_, F_, it_ = lm(pr, R0_, t0_, X0_, en_cok=60)
        rms_ = np.sqrt(F_ / Ng) if np.isfinite(F_) else np.inf
        say += rms_ < 1.2
    basari.append(say / 5)
    print(f"dönme σ = {rot:2d}°, öteleme/nokta σ = {sig:.1f}: 5 denemeden {say} tanesi yakınsadı (RMS < 1.2 px)")
esik("en kötü başlangıçta başarı oranı (yerel minimum)", basari[-1], basari[0])

fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
ax[0].semilogy(gec_lm, "o-", ms=3, label="LM (Schur)")
ax[0].semilogy(gec_gn, "s--", ms=3, label="GN")
ax[0].axhline(s_sey.cost, color="k", ls=":", label="SciPy son maliyet")
ax[0].set_xlabel("yineleme")
ax[0].set_ylabel("maliyet ½Σ|r|²")
ax[0].legend(fontsize=8)
ax[0].set_title("Yakınsama (10 kamera, 500 nokta)", fontsize=9)
nn_ = [s[0] for s in satirlar]
ax[1].loglog(nn_, [s[2] for s in satirlar], "o-", label="yoğun Cholesky (tam)")
ax[1].loglog(nn_, [s[3] for s in satirlar], "s-", label="seyrek LU (tam)")
ax[1].loglog(nn_, [s[4] for s in satirlar], "^-", label="Schur + 53x53 Cholesky")
ax[1].set_xlabel("nokta sayısı")
ax[1].set_ylabel("bir doğrusal çözüm (ms)")
ax[1].legend(fontsize=8)
ax[1].set_title("Doğrusal çözüm süresi", fontsize=9)
ax[2].bar(range(len(duzey)), basari, color="C2")
ax[2].set_xticks(range(len(duzey)), [f"{r}°/{s}" for r, s in duzey])
ax[2].set_xlabel("başlangıç gürültüsü (dönme / öteleme ve nokta)")
ax[2].set_ylabel("yakınsama oranı")
ax[2].set_ylim(0, 1.05)
ax[2].set_title("İlk değer ve yerel minimum", fontsize=9)
fig.tight_layout()
fig.savefig(CIKTI / "0022_yakinsama_sure.png", dpi=110)
plt.close(fig)
print("yazıldı: 0022_yakinsama_sure.png")
```

Bu makinedeki gerçek çıktı:

```

=== 1. Elle örnek: 1B oyuncak demet ayarı ===
J =
 [[ 1.  0.  0.  0.]
 [ 1.  0.  0. -1.]
 [ 0.  1.  0.  0.]
 [ 0.  1.  0. -1.]
 [ 0.  0.  1.  0.]
 [ 0.  0.  1. -1.]]
r0 = [0.  1.2 0.  0.9 0.  0.9]  F0 = 0.5*|r0|^2 = 1.5300000000000005
H = J^T J =
 [[ 2.  0.  0. -1.]
 [ 0.  2.  0. -1.]
 [ 0.  0.  2. -1.]
 [-1. -1. -1.  3.]]
g = J^T r0 = [ 1.2  0.9  0.9 -3. ]
S = [1.5]  b_c' = [1.5]  Δc2 = [1.]  Δp = [-0.1   0.05  0.05]
tam çözüm Δ = [-0.1   0.05  0.05  1.  ]
x1 = [2.   3.05 4.95 1.  ]  r1 = [-0.1   0.1   0.05 -0.05  0.05 -0.05]  F1 = 0.014999999999999993
  [GEÇTİ] Schur ile tam çözüm farkı: 0 < 1e-12
c1 serbest: H·(1,1,1,1,1) = [0. 0. 0. 0. 0.]  özdeğerler: [-0.  2.  2.  3.  5.]
LM λ=1: Δ = [-0.192857 -0.117857 -0.117857  0.428571]  F = 0.324872  tahmin edilen azalma = 1.205128  gerçek azalma = 1.205128  kazanç oranı = 1.000000
u = [10.  5.]  ∂u/∂X_c =
 [[20.  0. -2.]
 [ 0. 20. -1.]]
-[X_c]x =
 [[-0.    5.   -0.25]
 [-5.   -0.    0.5 ]
 [ 0.25 -0.5  -0.  ]] 
∂u/∂ω =
 [[  -0.5   101.     -5.  ]
 [-100.25    0.5    10.  ]]
|r| = 0.5, δ = 1: Huber ağırlığı = 1.0000, Cauchy ağırlığı = 0.8000
|r| = 3.0, δ = 1: Huber ağırlığı = 0.3333, Cauchy ağırlığı = 0.1000

=== 2. Dönme parametreleştirmesi: tek kamera pozu ===
yerel artım (6) : maliyet = 44.0917  det R = 1  |R'^T R' - I|_F = 2.11e-16 (R' = R/det^(1/3))  J^TJ en küçük/en büyük özdeğer = 8.11e-04
9 eleman (12)   : maliyet = 42.5400  det R = 4.213e+08  |R'^T R' - I|_F = 2.45e-02 (R' = R/det^(1/3))  J^TJ en küçük/en büyük özdeğer = 1.39e-16
kuaterniyon (7) : maliyet = 44.0917  det R = 1  |R'^T R' - I|_F = 1.43e-17 (R' = R/det^(1/3))  J^TJ en küçük/en büyük özdeğer = 2.74e-18
kuaterniyon normu = 86.76095  (izdüşüm q/|q| kullanır; |q| yönü boşta)
gerçek pozla dönme farkı: yerel artım 0.1407°, kuaterniyon 0.1407°
  [GEÇTİ] yerel artım R'si dikgen (|R^T R - I|): 2.11e-16 < 1e-12
  [GEÇTİ] 9 eleman: ölçeği ayıklanmış R' bile dikgen değil: 0.0245 > 0.0001
  [GEÇTİ] kuaterniyon J^TJ tekil (oran): 2.74e-18 < 1e-12

=== 3. Sentetik sahne ve Jacobian denetimi ===
kamera 10, nokta 500, gözlem 3512 (nokta başına ortalama 7.02 kamera)
artık sayısı 7024, parametre 1553 = 3·500 nokta + 53 kamera (6·10 − 7 ayar), kamera 1 sabit bileşen t[0] = -0.9473
J: 7024x1553, sıfır olmayan 58424 (yoğunluk %0.536)
  [GEÇTİ] analitik J ile merkezî fark (göreli en büyük fark, 40 sütun): 1.16e-09 < 1e-06

=== 4. Ayar serbestliği ===
bütün kameralar serbest: parametre 1560
en küçük 9 özdeğer / en büyük: [-0.       -0.       -0.       -0.       -0.        0.        0.
  0.000004  0.000004]
  [GEÇTİ] 7. özdeğer / 8. özdeğer: 4.22e-11 < 1e-08
kamera 0 + t1[0] sabit: en küçük özdeğer / en büyük = 5.745e-09
  [GEÇTİ] sabitlenmiş sistemin en küçük göreli özdeğeri: 5.75e-09 > 1e-12
|J v|/|v| (öteleme x3, dönme x3, ölçek): [0. 0. 0. 0. 0. 0. 0.]
  [GEÇTİ] en büyük |J v|/|v| (gerçek durumda): 8.75e-14 < 1e-09

=== 5. Kendi LM'imiz (Schur) ve SciPy least_squares ===
başlangıç maliyeti 1398683.8; LM: 6 yineleme, 0.07 s, maliyet 2730.2633, RMS yeniden izdüşüm 0.8817 px
GN: 5 yineleme, maliyet 2730.2633
beklenen RMS ≈ σ·sqrt((2N_g − N)/(2N_g)) = 0.8826 px
nokta RMSE: başlangıç 0.1701 -> 0.0193 birim
kamera dönme hatası (°) başlangıç: [0.    4.217 5.62  3.099 1.895 4.924 3.855 2.923 0.978 3.425]
kamera dönme hatası (°) son      : [0.    0.047 0.097 0.143 0.074 0.034 0.028 0.068 0.083 0.118]
  [GEÇTİ] RMS yeniden izdüşümün beklenenden sapması (px): 0.000845 < 0.05
  [GEÇTİ] son / başlangıç en büyük dönme hatası: 0.0254 < 0.1
SciPy trf + jac_sparsity: 15 çağrı, 0.32 s, maliyet 2730.2636
  [GEÇTİ] SciPy ile kendi LM'imizin göreli maliyet farkı: 1.18e-07 < 0.0001
SciPy trf, seyreklik yok (yoğun J, her sütun için ayrı sonlu fark): 6 çağrı, 129.52 s, maliyet 2730.2633; süre oranı 410x

=== 6. Seyreklik deseni ===
alt problem: J (404, 143), H (143, 143), S (53, 53)
tam problem: H (1553, 1553), sıfır olmayan 116853 (yoğunluk %4.85); H_pp bloğu köşegen: nokta-nokta blok dışı sıfır olmayan eleman sayısı 0
yazıldı: 0022_seyreklik.png

=== 7. Schur tümleyenli ve tümleyensiz çözüm ===
  [GEÇTİ] Schur ile tam çözüm göreli farkı: 4.84e-12 < 1e-08
 nokta  parametre  yoğun Cholesky (ms)  seyrek tam LU (ms)  Schur (ms)  yoğun/Schur
   500       1553                174.7                37.3         1.8        97.4
   999       3050                266.5                30.5         3.7        73.0
  2000       6053               1093.5                62.4         9.5       114.6
  2999       9050               2425.8               266.3        10.3       235.4
  [GEÇTİ] 500 noktada Schur hızlanması (yoğun/Schur): 97.4 > 1

=== 8. Sağlam kayıp: %5 aykırı gözlem ===
aykırı gözlem: 196 / 3512
kare       :  40 yineleme, 0.33 s; iç değer RMS 18.960 px, 3B hata medyanı 4.3509, hatası > 0.1 olan nokta %100.0, ortalama dönme hatası 6.9257°
Huber δ=2  : 100 yineleme, 0.75 s; iç değer RMS  3.019 px, 3B hata medyanı 0.0997, hatası > 0.1 olan nokta %49.0, ortalama dönme hatası 0.0863°
Cauchy δ=2 :  27 yineleme, 0.21 s; iç değer RMS  0.885 px, 3B hata medyanı 0.0303, hatası > 0.1 olan nokta %0.2, ortalama dönme hatası 0.0698°
SciPy loss='huber', f_scale=2 (bileşen başına): 36 çağrı, 3B hata medyanı 0.1545, hatası > 0.1 olan nokta %80.4
aykırısız veride (5. bölüm) 3B hata medyanı: 0.0145
  [GEÇTİ] Cauchy 3B hata medyanı / kare 3B hata medyanı: 0.00695 < 0.1

=== 9. İlk değerin önemi ===
dönme σ =  2°, öteleme/nokta σ = 0.1: 5 denemeden 5 tanesi yakınsadı (RMS < 1.2 px)
dönme σ = 10°, öteleme/nokta σ = 0.5: 5 denemeden 5 tanesi yakınsadı (RMS < 1.2 px)
dönme σ = 20°, öteleme/nokta σ = 1.0: 5 denemeden 4 tanesi yakınsadı (RMS < 1.2 px)
dönme σ = 40°, öteleme/nokta σ = 2.0: 5 denemeden 0 tanesi yakınsadı (RMS < 1.2 px)
  [GEÇTİ] en kötü başlangıçta başarı oranı (yerel minimum): 0 < 1
yazıldı: 0022_yakinsama_sure.png
```

Çıktının okunuşu ve doğrulamalar:

- **1. bölüm:** elle örneğin bütün ara sayıları. Schur ile tam çözüm farkı 0 < 10⁻¹²: GEÇTİ. *c*₁ serbestken *H***1** = 0 ve bir sıfır özdeğer.
- **2. bölüm:** tek kamera pozu, 60 nokta, 1 piksel gürültü. Yerel artım dikgen *R* verir (2,11×10⁻¹⁶ < 10⁻¹²: GEÇTİ). Dokuz eleman maliyeti 1,55 düşürür (gürültüye uyum), ölçeği ayıklanmış *R*′ bile dikgen değildir (0,0245 > 10⁻⁴: GEÇTİ). Normalleştirilmiş kuaterniyonda *J*ᵀ*J* tekildir (2,74×10⁻¹⁸ < 10⁻¹²: GEÇTİ).
- **3. bölüm:** 3512 gözlem, nokta başına ortalama 7,02 kamera. *J*: 7024×1553, sıfır olmayan 58 424 eleman (%0,536). Kamera 0'ın sütunu yoktur (sabit); kamera 1'in 5 sütunu vardır. Analitik Jacobian ile merkezî fark farkı 1,16×10⁻⁹ < 10⁻⁶: GEÇTİ.
- **4. bölüm:** bütün kameralar serbestken en küçük 7 özdeğer sıfır, 8.'si 4×10⁻⁶ (göreli). 7./8. oranı 4,22×10⁻¹¹ < 10⁻⁸: GEÇTİ. Elle kurulan 7 yönün hepsinde ‖*Jv*‖/‖*v*‖ ≤ 8,75×10⁻¹⁴: GEÇTİ. Sabitlenince en küçük göreli özdeğer 5,7×10⁻⁹: küçük ama sıfır değil. Bu küçüklük ölçek yönünden gelir: ölçeği yalnız ikinci kameranın tek bir öteleme bileşeni (kodda `t1[k]`) tutar, ölçek değişimi ise 1500 nokta koordinatına yayılır. En küçük özvektör ölçek yönüyle hizalıdır (|cos | = 0,9998). Ayrıca parametre birimleri (piksel/birim) ölçeklenmemiştir: köşegen ölçeklemeden sonra oran 5,3×10⁻⁶'ya çıkar.
- **5. bölüm:** kendi LM'imiz 6 yinelemede 0,07 saniyede bitti. Son RMS 0,8817 piksel; beklenen `σ√((2N_g − N)/(2N_g)) = 0,8826`. Gerekçe: doğrusal en küçük kareler artığı (*I* − *P*)*ε*'dur, *P* rütbesi *N* olan izdüşüm; `E‖r‖^2 = σ^2 (2N_g − N)`. Fark 0,000845 < 0,05: GEÇTİ. En büyük dönme hatası 5,62°'den 0,143°'ye indi (oran 0,0254 < 0,1: GEÇTİ). SciPy (`jac_sparsity`) aynı maliyete ulaştı (göreli fark 1,18×10⁻⁷: GEÇTİ). Seyreklik verilmeyince aynı çözüm 129,5 s sürdü: 410 kat yavaş. "çağrı" sayısı SciPy'nin `nfev`'idir; sayısal Jacobian için yapılan çağrılar bu sayıya girmez. GN de 5 yinelemede aynı maliyete indi: iyi başlangıçta sönüm gerekmez.
- **6. bölüm:** Şekil 4. Tam *H*'de nokta-nokta blok dışı sıfır olmayan eleman sayısı 0: *U* blok köşegendir.
- **7. bölüm:** Schur ile tam çözüm göreli farkı 4,84×10⁻¹² < 10⁻⁸: GEÇTİ. Süre tablosu ve Şekil 5 ortası. Üç çözüm de hazır kurulmuş normal denklemden başlar; tablodaki süre yalnız sönüm ve çözümdür. 500 noktada yoğun Cholesky 174,7 ms, seyrek LU 37,3 ms, Schur 1,8 ms (97 kat; eşik 1: GEÇTİ). 3000 noktada 2426 ms, 266 ms, 10,3 ms. Süreler makine yüküne bağlıdır; çalıştırmadan çalıştırmaya oynar. Yoğun Cholesky'nin kuramsal maliyeti *N*³/3 flop; bu boyutlarda çok çekirdekli BLAS ve kopyalama yüzünden ölçülen eğim yaklaşık 2'dir (bu çalıştırmada 1000 → 3000 noktada ln(2426/266,5)/ln(9050/3050) = 2,03). Schur süresi yaklaşık *n* ile büyür.
- **8. bölüm:** 3512 gözlemden 196'sı (%5,6) görüntüde rastgele bir piksele taşındı. Kare kayıpta çözüm bozuldu: iç değer RMS 18,96 piksel, 3B hata medyanı 4,35 (aykırısız 0,0145), dönme hatası 6,93°. Huber 100 yineleme sınırına ulaştı; iç değer RMS 3,02, noktaların %49'unda hata 0,1'den büyük. Cauchy 27 yinelemede iç değer RMS'yi 0,885'e indirdi (aykırısızdaki 0,8817'ye çok yakın); 3B hata medyanı 0,0303, %0,2 nokta 0,1'den kötü. Oran 0,00695 < 0,1: GEÇTİ. SciPy Huber (bileşen başına) medyan 0,1545. Ders: tek tip dağılmış büyük aykırı gözlemde Huber'in sınırlı ama sıfır olmayan etkisi birikir; Cauchy gibi azalan etkili kayıp gerekir.
- **9. bölüm:** başarı oranı 1,0; 1,0; 0,8; 0,0. Eşik: en kötü başlangıçtaki oran (0) en iyideki oranın (1) altında: GEÇTİ.

![Alt problemde Jacobian deseni, ok başı biçimli JᵀJ ve dolu Schur tümleyeni](gorsel/k2-sek-04.png)

*Şekil 4. Kodun 6. bölümü: ilk 30 nokta ve 10 kameralık alt problem. Solda *J* (404×143): turuncu çizginin solunda nokta sütunları (her satır çiftinde tek 3'lü blok), sağında kamera sütunları (her gözlem kendi kamerasının 6 sütununda; kamera 0 sabit, kamera 1'in 5 sütunu var). Ortada *J*ᵀ*J*: sol üstte 3×3 bloklu köşegen, sağ altta 6×6 bloklu köşegen, kenarlarda nokta-kamera blokları: ok başı. Sağda Schur tümleyeni *S* (53×53): bütün kameralar ortak nokta gördüğü için dolu.*

![LM ve GN yakınsama eğrisi, doğrusal çözüm süresinin nokta sayısıyla değişimi ve başlangıç gürültüsüne göre yakınsama oranı](gorsel/k2-sek-05.png)

*Şekil 5. Solda: maliyet yinelemeye göre (log ölçek); LM ve GN iki yinelemede SciPy'nin son maliyetine iner. Ortada: bir doğrusal çözümün süresi nokta sayısına göre (log-log); yoğun Cholesky'de ölçülen eğim yaklaşık 2'dir (kuramsal 3), Schur yaklaşık doğrusal büyür. Sağda: başlangıç gürültüsü büyüdükçe LM'nin doğru minimuma ulaşma oranı düşer; 40°'de hiçbir deneme yakınsamaz.*

### Sık yapılan hatalar

**Hata 1: R'nin dokuz elemanını ya da kuaterniyonu serbest parametre yapmak.** Belirti: *R* dikgenliğini kaybeder; maliyet gerçek çözümün altına iner; *J*ᵀ*J* tekil, LM yavaşlar ya da sönüm hiç küçülmez. Kodda dokuz elemanla det *M* = 4,2×10⁸, kuaterniyon normu 86,8. Neden: fazladan serbestlik ve ölçek boş yönü. Düzeltme: *R*'yi matris olarak sakla, 3 boyutlu yerel artım *δω* ile `R ← exp([δω]_(×))R` güncelle (Ceres'te manifold).

**Hata 2: Ayarı sabitlememek.** Belirti: GN adımında "tekil matris" hatası; LM'de sönüm tekilliği örttüğü için çözüm yakınsar ama sahne her çalıştırmada başka yere kayar, ölçek büyür ya da küçülür; kovaryans hesaplanamaz. Neden: 7 boyutlu benzerlik belirsizliği (kodda 7 sıfır özdeğer). Düzeltme: ilk kamerayı (6) ve ikinci kameranın sıfırdan uzak bir öteleme bileşenini (1) sabitle. Sıfıra yakın bir bileşeni sabitlemek ölçeği belirlemez.

**Hata 3: SciPy'ye seyreklik vermemek.** Belirti: küçük bir problem dakikalar sürer, bellek dolar. Kodda 1553 parametrede seyreklik varken 0,32 s, yokken 129,5 s. Neden: yoğun sonlu farkta Jacobian başına *N* + 1 çağrı ve `2N_g×N` yoğun matris üzerinde tam çözüm. Düzeltme: `jac_sparsity` ver, `method="trf"` kullan. `method="lm"` `jac_sparsity` ile `ValueError` verir (belge "etkisiz" der; 1.18.1 kodu hata fırlatır) ve sağlam kayıbı desteklemez.

**Hata 4: Kötü ilk değerle başlamak.** Belirti: LM durur ama RMS yeniden izdüşüm hatası gürültü düzeyinin çok üstündedir; bazı noktalar kameranın arkasına geçer. Kodda 40° başlangıç dönme gürültüsünde 0/5 deneme yakınsadı. Neden: maliyet dışbükey değildir; LM yereldir. Düzeltme: kameraları esas matris ve PnP, noktaları üçgenleme ile ilklendir; çözümü artımlı büyüt (Konu 3); sonuçta RMS'yi *σ* ile karşılaştır.

**Hata 5: Aykırı gözlemi kare kayıpla çözmek ya da kayıp ölçeğini yanlış seçmek.** Belirti: %5 yanlış eşleşmede iç değer RMS 19 piksel, dönme hatası 7°. Neden: kare kayıpta bir gözlemin etkisi artıkla doğrusal büyür. Düzeltme: Cauchy (ya da Huber) kullan; *δ*'yı piksel cinsinden gürültünün 1-3 katı seç. SciPy'de `f_scale` piksel cinsindendir ve kayıp *u*, *v* bileşenlerine ayrı uygulanır.

**Hata 6: Jacobian işaretini ya da artık tanımını karıştırmak.** Belirti: LM her adımı reddeder, *λ* sonsuza gider. Neden: *r* = *û* − *z* tanımlanıp *J* *z* − *û*'ya göre yazılmış ya da ∂(*RX*)/∂*δω* için `+[RX]_(×)` kullanılmış. Düzeltme: analitik Jacobian'ı rastgele sütunlarda merkezî farkla karşılaştır (kodda göreli fark 10⁻⁹).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Yerel artım `R ← exp([δω]_(×))R` ile ∂(*RX*)/∂*δω* (*δω* = 0'da) nedir?

a) `[RX]_(×)`

b) `−[RX]_(×)`

c) `R[X]_(×)`

d) *I*₃

**Soru 2.** *H* = *J*ᵀ*J*'de iki farklı noktanın arasındaki 3×3 blok neden sıfırdır?

a) Noktalar birbirinden uzak olduğu için

b) LM sönümü bu blokları siler

c) Ayar serbestliği yüzünden

d) Hiçbir artık iki noktaya birden bağlı değildir; `H_ab = Σ_k J_ka J_kb`'de her terim sıfırdır

**Soru 3.** Tek kameralı demet ayarında ayar serbestliği kaçtır ve neden?

a) 7: 3 dönme, 3 öteleme, 1 ölçek; benzerlik dönüşümü bütün izdüşümleri korur

b) 6: yalnız dünya çerçevesinin dönmesi ve ötelemesi

c) 1: yalnız ölçek

d) 15: izdüşümsel dönüşüm, *K* bilinse bile

**Soru 4.** *m* = 50 kamera (6 parametre), *n* = 20 000 nokta. Ayar sabitlendikten sonra Schur tümleyeni *S*'nin boyutu nedir?

a) 60 000×60 000

b) 60 293×60 293

c) 293×293

d) 3×3

**Soru 5.** Görüntüye rastgele dağılmış büyük aykırı gözlemlerde kodda Cauchy neden Huber'den iyi çıktı?

a) Cauchy dışbükeydir, Huber değildir

b) Cauchy'nin etkisi *ψ*(*e*) = *e*/(1 + *e*²/*δ*²) büyük artıkta sıfıra iner; Huber'inki *δ*'da sabit kalır ve yüzlerce aykırı gözlemin çekişi birikir

c) Huber yalnız SciPy'de çalışır

d) Cauchy ağırlığı her zaman 1'dir

### Kendin yap

1. **Schur'u elle kur.** Elle örneğe üçüncü bir kamera ekle: *c*₃, yalnız *p*₂ ve *p*₃'ü görür; *z*₂₃ = 1,0, *z*₃₃ = 2,9. *c*₁ = 0 sabit, ilk değer *x*₀ = (2,1; 3,0; 4,9; 0; 0), bilinmeyen (*p*₁, *p*₂, *p*₃, *c*₂, *c*₃). *H*, *S* (2×2) ve Δ*c*'yi hesapla. *S*'nin köşegen dışı elemanı neden sıfır değildir? **Cevap:**  Artıklar: *r*₂₃ = 3,0 − 0 − 1,0 = 2,0, *r*₃₃ = 4,9 − 2,9 = 2,0; diğerleri önceki gibi. *U* = diag(2, 3, 3) (*p*₂, *p*₃ artık üç kamerada). *W*: *c*₂ sütunu (−1, −1, −1), *c*₃ sütunu (0, −1, −1). *V* = diag(3, 2). *g*: *p*₁: 1,2; *p*₂: 0,9 + 2,0 = 2,9; *p*₃: 2,9; *c*₂: −3,0; *c*₃: −4,0. *S*₂₂ = 3 − (1/2 + 1/3 + 1/3) = 1,8333; *S*₂₃ = 0 − (1/3 + 1/3) = −0,6667; *S*₃₃ = 2 − 2/3 = 1,3333. *b*ₚ = (−1,2; −2,9; −2,9); *W*ᵀ*U*⁻¹*b*ₚ: *c*₂: 0,6 + 0,9667 + 0,9667 = 2,5333; *c*₃: 1,9333. `b_c′ = (3,0 − 2,5333; 4,0 − 1,9333) = (0,4667; 2,0667)`. Çöz: det *S* = 2,4444 − 0,4444 = 2,0; Δ*c*₂ = (1,3333·0,4667 + 0,6667·2,0667)/2 = 1,0; Δ*c*₃ = (0,6667·0,4667 + 1,8333·2,0667)/2 = 2,05. *S*₂₃ ≠ 0, çünkü kamera 2 ve 3 ortak noktaları (*p*₂, *p*₃) görür: dolgu. Kodla doğrula: elle örnekteki `J`'yi 8 satır, 5 sütunla kur ve aynı satırları çalıştır.
2. **Boyut ve bellek hesabı.** 200 kamera, 100 000 nokta, her nokta ortalama 5 kamerada görünüyor. (a) Artık ve parametre sayısı? (b) *J*'nin sıfır olmayan eleman sayısı? (c) Yoğun *H* kaç GB (float64)? (d) *S*'nin boyutu ve belleği? **Cevap:**  (a) Gözlem 500 000, artık 1 000 000. Parametre 6·200 − 7 + 3·100 000 = 301 193. (b) Gözlem başına 2·9 = 18: 9×10⁶ (sabit kameraları yok sayarak). (c) 301 193²·8 B = 7,26×10¹¹ B ≈ 726 GB: yoğun çözüm olanaksız. (d) 1193×1193, 1193²·8 = 11,4 MB. Schur tümleyeni problemi bir dizüstü bilgisayara sığdırır. Kodun 7. bölümündeki `satirlar` döngüsüne 5000 nokta eklemeden önce yoğun *H*'nin belleğini hesapla (15 053²·8 = 1,8 GB).
3. **Huber ve Cauchy'nin etkisi.** *δ* = 2 piksel. Artık boyu 1, 2, 10 ve 100 piksel olan dört gözlemin Huber ve Cauchy ağırlığını ve etkisini (*ψ* = *we*) hesapla. Cauchy etkisinin en büyük olduğu *e*'yi türet. **Cevap:**  Huber *w* = min(1, 2/*e*): 1; 1; 0,2; 0,02. *ψ*: 1; 2; 2; 2 (sınır *δ* = 2). Cauchy *w* = 1/(1 + *e*²/4): 0,8; 0,5; 0,0385; 0,0004. *ψ*: 0,8; 1,0; 0,385; 0,04. Türet: *ψ*(*e*) = *e*/(1 + *e*²/*δ*²), *ψ*′(*e*) = (1 − *e*²/*δ*²)/(1 + *e*²/*δ*²)² = 0 ⇒ *e* = *δ*, *ψ*(*δ*) = *δ*/2 = 1. 100 piksellik yanlış eşleşme Huber'de iç değer kadar (2) çeker, Cauchy'de 0,04 çeker. Kodla doğrula: `agirlik(np.array([1., 4, 100, 1e4]), "cauchy", 2.0)`.

**Yazı fikri.** Başlık: "500 nokta, 10 kamera, 2 milisaniye: demet ayarında Schur hilesi". Üç şekil: (1) ok başı biçimli *J*ᵀ*J* (Şekil 4), (2) yoğun Cholesky ile Schur süresinin nokta sayısıyla büyümesi (Şekil 5 ortası), (3) %5 aykırı gözlemde kare, Huber ve Cauchy sonuç tablosu.

## Konu 3: Hareketten yapı ve COLMAP

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 4.4](0016-esas-matris-ve-goreli-poz.html)): Kalibre iki görüntüden esas matris *E* bulundu. `recoverPose` ne döndürür? Öteleme hakkında ne bilinmez?

**Soru 2.** Soru 2 ([Ders 4.4](0017-ucgenleme.html)): Üçgenleme açısı *θ* küçülürse derinlik hatası nasıl değişir?

**Soru 3.** Soru 3 ([Konu 2](0022-demet-ayari.html)): Demet ayarında kaç ayar serbestliği vardır? Schur tümleyeni neyi eler?

### Neden gerekli

Ders 4.4 iki görüntüden göreli poz buldu. Ders 4.4 iki ışından nokta buldu. Konu 2 bütün kameraları ve noktaları birlikte iyileştirdi. Ama Konu 2 iyi bir ilk değerle başladı. Elinde 50, 500 ya da 5000 görüntü varsa bu ilk değer nereden gelir? Hareketten yapı (Structure from Motion, SfM) bu sorunun cevabıdır: sırasız ya da sıralı görüntülerden hem kamera pozlarını hem seyrek 3B noktaları bulur (SZ Böl. 7; COLMAP §2).

- **Harita ve ölçüm.** Bir depo, bir mağaza ya da bir otopark bir kez yürüyerek çekilir. SfM kameraların yolunu ve sahnenin seyrek 3B noktalarını verir. Yoğun yeniden yapılandırma, 3B Gauss saçma (Gaussian splatting) ve NeRF hep bu pozlarla başlar.
- **Sabit IP kameraların konumu.** Birkaç sabit kameranın görüntüsü, el kamerasıyla çekilmiş bir videoya PnP ile kaydedilir. Böylece her IP kameranın sahnedeki pozu bulunur.
- **Başvuru yörüngesi.** SLAM sistemi (Konu 4) çevrim içi ve hızlıdır. SfM ise çevrim dışı ve doğrudur. Konu 5'te COLMAP yörüngesi ORB-SLAM3 için başvuru olacaktır.

COLMAP (Schönberger ve Frahm 2016) bu işin açık kaynak standart aracıdır. Bu ders önce artımlı SfM'i NumPy ve OpenCV ile küçük ölçekte yazar. Her adımın neden öyle olduğunu türetir. Sonra aynı 50 kareyi COLMAP'e verir ve iki sonucu yer gerçeğiyle karşılaştırır.

### Sezgi

Bir yapbozu düşün. Önce iki parçanın kesin oturduğu bir yer bulursun. Sonra bu iki parçaya en çok dokunan parçayı eklersin. Her eklemeden sonra biraz geri çekilip bütüne bakar, kaymış parçaları düzeltirsin. Artımlı SfM tam olarak budur: iyi bir başlangıç çifti, sonra tek tek görüntü kaydı, araya sık sık demet ayarı (Şekil 1).

![Artımlı SfM hattı: yazışma araması ve artımlı yeniden yapılandırma döngüsü](gorsel/k3-sek-01.png)

*Şekil 1. Artımlı SfM hattı (COLMAP §2, Şekil 2'den uyarlandı). Solda yazışma araması bir kez çalışır ve sahne grafını üretir. Sağda yeniden yapılandırma döngüsü her yeni görüntü için döner: kayıt (PnP), yeni noktaların üçgenlenmesi, demet ayarı ve aykırı gözlem süzgeci. Mavi oklar döngüdür.*

İkinci sezgi kaymayla ilgilidir. Her yeni kamera, önceki kameraların ürettiği noktalara göre yerleşir. Önceki noktalarda küçük bir hata varsa yeni kamera onu miras alır ve biraz daha ekler. Zincir uzadıkça hata birikir; buna birikimli kayma (drift) denir. Demet ayarı bu zinciri halkalarından tutup gerer: bir görüntü yalnız bir öncekine değil, ortak nokta gördüğü bütün görüntülere bağlanır. Kodda demet ayarsız hattın kamera merkezi hatası (RMSE) 166 mm çıktı; yerel demet ayarıyla 12,0 mm, yerel ve küresel demet ayarıyla 11,6 mm (Şekil 4).

Üçüncü sezgi başlangıçla ilgilidir. İlk iki görüntü bütün modelin ölçeğini ve koordinat çerçevesini belirler. Çok yakın iki kare seçersen noktalar derinlikte bulanık kalır (Ders 4.4). Kamera yalnız döndüyse ya da sahne düzse esas matris bozuk çıkar; homografi her şeyi açıklar. Bu yüzden başlangıç çifti "çok iç değerli ama homografiyle açıklanamayan, yeterli açılı" çifttir.

### Matematik: adım adım

Gösterim. Görüntüler `I = {I_i}`, `i = 1..N_I`. Kamera *c*'nin pozu `P_c = [R_c| t_c] ∈ SE(3)`: dünya noktasını kamera çerçevesine taşır, `X^c = R_c X + t_c`. Kamera merkezi `C_c = −R_c^T t_c`. İç parametre *K* biliniyor (Ders 4.1, 4.3). 3B noktalar *X*ₖ, `k = 1..N_X`. Bir gözlem *x*ⱼ: kamera *c*'de *X*ₖ'nin ölçülen pikseli. İzdüşüm `π(P_c, X_k)`. *K*⁻¹*x̃* normalleştirilmiş koordinattır; *x̂* bu vektörün birim yönüdür (4b). Kaynaklar: COLMAP makalesi (Schönberger, Frahm, CVPR 2016; "COLMAP §n" ve "COLMAP (n)" onun bölüm ve denklemleridir) ve Szeliski (SZ) 2010 taslağı §6.1.5, §6.2, §7.4.3-7.4.4.

#### 1. Problem: hareketten yapı

![Türetme kartı: 1. Problem: hareketten yapı](gorsel/k3-tur-01.png)

*Türetme kartı: Problem: hareketten yapı (adımlar numaralı).*

#### 2. Artımlı hattın yazışma araması

![Türetme kartı: 2. Artımlı hattın yazışma araması](gorsel/k3-tur-02.png)

*Türetme kartı: Artımlı hattın yazışma araması (adımlar numaralı).*

#### 3. Başlangıç çifti

Başlangıç kötüyse yeniden yapılandırma toparlanamayabilir (COLMAP §2.2). Üç ölçüt vardır: çok iç değer, "genel" geometri (düzlem ya da saf dönme değil) ve yeterli paralaks (SZ §7.4.4).

![Türetme kartı: 3. Başlangıç çifti](gorsel/k3-tur-03.png)

*Türetme kartı: Başlangıç çifti (adımlar numaralı, sonuç kutusu en altta).*

#### 4. Yeni görüntünün kaydı: PnP

**Problem** (SZ §6.2; COLMAP §2.2). Yeni görüntüde, modeldeki 3B noktalara eşleşen 2B öznitelikler var: {(*x*ᵢ, *X*ᵢ)}. *K* biliniyor. *R*, *t*'yi bul. Bilinmeyen 6 (3 dönme + 3 öteleme). Her eşleşme iki denklem verir. En az 3 eşleşme gerekir: adı bu yüzden "perspektif-3-nokta" (P3P), genel adı PnP'dir.

4a. Doğrusal DLT (6 nokta)

![Türetme kartı: 4. Yeni görüntünün kaydı: PnP](gorsel/k3-tur-04.png)

*Türetme kartı: Yeni görüntünün kaydı: PnP (adımlar numaralı).*

4b. P3P fikri: kosinüs yasası

![P3P geometrisi: kamera merkezinden üç ışın, bilinmeyen uzaklıklar, bilinen açılar ve nokta arası uzaklıklar; ikinci çözüm](gorsel/k3-sek-02.png)

*Şekil 2. P3P geometrisi (SZ Şekil 6.4'ten uyarlandı). Kamera merkezinden üç ışın (mavi) üç pikselin yönüdür. Işınlar arası açılar ve noktalar arası uzaklıklar bilinir; ışın boyunca uzaklıklar bilinmez. Kesikli turuncu üçgen ikinci bir çözümün biçimini gösterir: nokta ışın 1 üstünde daha uzaktadır, ışın 2 ve 3 üstünde aynı yerdedir (elle örnekte *d*₁ 2 yerine 6, *d*₂ = *d*₃ aynı). Ölçekler temsilidir: kenar uzunlukları 3B'de eşittir, bu düzlem çizimde birebir tutmaz.*

![Türetme kartı: 4. Yeni görüntünün kaydı: PnP](gorsel/k3-tur-05.png)

*Türetme kartı: Yeni görüntünün kaydı: PnP (adımlar numaralı).*

4c. EPnP: *O*(*n*) doğrusal çözüm

EPnP (Moreno-Noguer, Lepetit, Fua 2007; SZ §6.2'nin andığı yöntem) *n* noktayı dört denetim noktasının (control point) ağırlıklı toplamı olarak yazar. Bilinmeyen 3B nokta sayısı *n*'den 4'e iner.

![Türetme kartı: 4. Yeni görüntünün kaydı: PnP](gorsel/k3-tur-06.png)

*Türetme kartı: Yeni görüntünün kaydı: PnP (adımlar numaralı, sonuç kutusu en altta).*

4d. RANSAC ile birleşim: `solvePnPRansac`

1. 2B-3B eşleşmeler aykırı değer içerir: yanlış öznitelik eşleşmesi ya da yanlış üçgenlenmiş nokta. Bu yüzden kalibre kamerada RANSAC + en küçük poz çözücü kullanılır (COLMAP §2.2).
2. Her yinelemede 3 (+1) eşleşme seç, P3P ile pozu bul, bütün noktaları izdüşür, hatası eşikten küçük olanları say. En çok iç değerli pozu tut.
3. OpenCV 5.1.0'da `solvePnPRansac` örnekleme çözücüsü varsayılan olarak EPnP'dir; `flags=SOLVEPNP_P3P` ya da `SOLVEPNP_AP3P` verilirse onlar kullanılır ve son tahmin bütün iç değerlerle EPnP'dir (belge notu). Kodda AP3P + `solvePnPRefineLM` kullanılır.
4. Eşik: COLMAP `abs_pose_max_error = 12` px (gevşek, çünkü sonra demet ayarı gelir), en az `abs_pose_min_num_inliers = 30` iç değer ve `abs_pose_min_inlier_ratio = 0.25`. Kodumuz 4 px ve 30 iç değer kullanır.

#### 5. Sonraki en iyi görüntü

Hangi görüntü sonra kaydedilmeli? Klasik kural: en çok üçgenlenmiş nokta gören (COLMAP §4.2). Ama PnP'nin doğruluğu noktaların görüntüde dağılımına da bağlıdır. COLMAP çok çözünürlüklü bir puan kullanır:

![Türetme kartı: 5. Sonraki en iyi görüntü](gorsel/k3-tur-07.png)

*Türetme kartı: Sonraki en iyi görüntü (adımlar numaralı).*

#### 6. Yeni noktaların üçgenlenmesi ve süzgeç

![Türetme kartı: 6. Yeni noktaların üçgenlenmesi ve süzgeç](gorsel/k3-tur-08.png)

*Türetme kartı: Yeni noktaların üçgenlenmesi ve süzgeç (adımlar numaralı).*

#### 7. Yerel ve küresel demet ayarı sıklığı

![Türetme kartı: 7. Yerel ve küresel demet ayarı sıklığı](gorsel/k3-tur-09.png)

*Türetme kartı: Yerel ve küresel demet ayarı sıklığı (adımlar numaralı).*

#### 8. Birikimli kayma

![Türetme kartı: 8. Birikimli kayma](gorsel/k3-tur-10.png)

*Türetme kartı: Birikimli kayma (adımlar numaralı).*

#### 9. COLMAP: aşamalar, veritabanı, komut satırı, çıktı

1. **Aşamalar.** Şekil 1'deki gibi: `feature_extractor` → `exhaustive_matcher` ya da `sequential_matcher` (eşleme + geometrik doğrulama) → `mapper` (artımlı) ya da `global_mapper` (küresel).
2. **Veritabanı** (SQLite, `database.db`). pycolmap 4.2.1'de tablolar (kod 6. bölüm): `cameras` (model, genişlik, yükseklik, parametreler), `images` (ad, kamera), `keypoints` (her görüntü için *N*×6: konum ve afin biçim), `descriptors` (*N*×128 `uint8`), `matches` (ham eşleşmeler), `two_view_geometries` (doğrulanmış iç değerler, *F*, *E*, *H* ve tür), ayrıca 4.x ile gelen `rigs`, `rig_sensors`, `frames`, `frame_data`, `pose_priors`.
3. **Çift kimliği.** `pair_id` = 2147483647·*i*₁ + *i*₂, `i_1 < i_2`. Kodda (1, 2) → 2147483649; `pycolmap.pair_id_to_image_pair` geri çevirir.
4. **İki görüntü geometrisi türü** (`config`): 2 CALIBRATED (genel sahne, *E* geçerli), 3 UNCALIBRATED, 4 PLANAR, 5 PANORAMIC, 6 PLANAR\_OR\_PANORAMIC. Başlangıç çifti panoramik olmayan çiftlerden seçilir; panoramik çiftlerden üçgenleme yapılmaz (COLMAP §4.1).
5. **Komut satırı** (bu makinede COLMAP ikilisi kurulu değil; aynı aşamalar pycolmap ile çalıştırıldı; komutlar bu makinede çalıştırılmadı):

```
colmap feature_extractor --database_path db.db --image_path goruntu \
    --ImageReader.camera_model PINHOLE --ImageReader.single_camera 1 \
    --ImageReader.camera_params "517.3,516.5,318.6,255.3"
colmap sequential_matcher --database_path db.db --SequentialMatching.overlap 10
# ya da: colmap exhaustive_matcher --database_path db.db
mkdir sparse
colmap mapper --database_path db.db --image_path goruntu --output_path sparse
colmap model_converter --input_path sparse/0 --output_path sparse_txt --output_type TXT
colmap global_mapper --database_path db.db --image_path goruntu --output_path sparse_kuresel
```

Seçenek adları sürüme göre değişir; `colmap <komut> -h` ile denetle.

1. **Çıktı dosyaları.** `cameras.txt`: `CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]`. `images.txt`: görüntü başına iki satır; ilki `IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME` (dünya→kamera dönüşümü, yani *R*, *t*; kamera merkezi −*R*ᵀ*t*), ikincisi `(X, Y, POINT3D_ID)` üçlüleri (−1: noktası yok). `points3D.txt`: `POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]`, iz (görüntü, öznitelik indisi) çiftleridir. İkili sürümler (`.bin`) aynı içeriktir.
2. **Ortalama yeniden izdüşüm hatası.** Bütün gözlemlerin *e*ₙ'lerinin ortalaması (piksel). İyi bir modelde 1 pikselin altındadır. Tek başına yeterli değildir: aşırı süzülmüş bir model düşük hata ama az kayıtlı görüntü verir. Kayıtlı görüntü oranı, nokta sayısı ve ortalama iz uzunluğu ile birlikte okunur (COLMAP Tablo 1'in sütunları).

#### 10. Video için ardışık eşleme ve kare seçimi

![Türetme kartı: 10. Video için ardışık eşleme ve kare seçimi](gorsel/k3-tur-11.png)

*Türetme kartı: Video için ardışık eşleme ve kare seçimi (adımlar numaralı).*

#### 11. Küresel SfM: dönme ve öteleme ortalaması, GLOMAP

Artımlı SfM sıralıdır ve kayar. Küresel (global) SfM bütün görüntü çiftlerinin göreli pozlarını tek seferde birleştirir (COLMAP §1'in andığı küresel yaklaşımlar).

![Türetme kartı: 11. Küresel SfM: dönme ve öteleme ortalaması, GLOMAP](gorsel/k3-tur-12.png)

*Türetme kartı: Küresel SfM: dönme ve öteleme ortalaması, GLOMAP (adımlar numaralı).*

### Elle örnek: P3P, başlangıç çifti, eşikler ve puanlar

Her ara sonuç yazılıdır. Kodun 1. bölümü aynı sayıları üretir.

#### Adım 1: P3P ve iki çözüm

Kamera orijinde, *K* = *I*. Üç nokta (kamera çerçevesinde): *p*₁ = (0, 0, 2), *p*₂ = (2, 0, 4), *p*₃ = (0, 2, 4).

![Türetme kartı: Adım 1: P3P ve iki çözüm](gorsel/k3-tur-13.png)

*Türetme kartı: Adım 1: P3P ve iki çözüm (adımlar numaralı).*

#### Adım 2: başlangıç çifti oranı ve açı

![Türetme kartı: Adım 2: başlangıç çifti oranı ve açı](gorsel/k3-tur-14.png)

*Türetme kartı: Adım 2: başlangıç çifti oranı ve açı (adımlar numaralı).*

#### Adım 3: derinlik ve yeniden izdüşüm hatası

![Türetme kartı: Adım 3: derinlik ve yeniden izdüşüm hatası](gorsel/k3-tur-15.png)

*Türetme kartı: Adım 3: derinlik ve yeniden izdüşüm hatası (adımlar numaralı).*

#### Adım 4: RANSAC yineleme sayısı

*N* = ln(1 − *p*)/ln(1 − *w*ˢ), *p* = 0,99, *w* = 0,5 (Ders 4.3). ln 0,01 = −4,6052.

- *s* = 3: ln(1 − 0,125) = −0,13353; *N* = 34,49 → 35.
- *s* = 4: ln 0,9375 = −0,06454; *N* = 71,4 → 72.
- *s* = 6 (DLT): ln(1 − 1/64) = −0,015748; *N* = 292,4 → 293.
- *s* = 5 (beş nokta *E*): 146; *s* = 8 (sekiz nokta *F*): 1177.

#### Adım 5: sonraki en iyi görüntü puanı

`N_L = 2`: *G*₁ = 2 (*w*₁ = 4), *G*₂ = 4 (*w*₂ = 16). Görüntü koordinatları [0, 1)'e ölçeklenmiş, dört görünür nokta.

- Toplu: (0,1; 0,1), (0,2; 0,15), (0,3; 0,3), (0,15; 0,4). Düzey 1 hücreleri (⌊2*x*⌋): hepsi (0, 0): 1 hücre, katkı 4. Düzey 2 (⌊4*x*⌋): (0, 0), (0, 0), (1, 1), (0, 1): 3 hücre, katkı 48. *S* = 52.
- Dağınık: (0,1; 0,1), (0,9; 0,15), (0,2; 0,8), (0,7; 0,7). Düzey 1: 4 hücre, katkı 16. Düzey 2: 4 hücre, katkı 64. *S* = 80.

Aynı nokta sayısında dağınık görüntü önce kaydedilir.

#### Adım 6: kayma, dönme ve öteleme ortalaması

- %1 sistematik ölçek hatası, 49 kayıt: `1,01^49 = e^(49ln1,01) = e^(0,48756) = 1,6283`. Son kamera %63 yanlış ölçekte.
- Üç kamera: *R*₁ = *I*, *R*₂ = *z* çevresinde 90°, *R*₃ = *x* çevresinde 90°. *G* (9×9) özdeğerleri: altı tane 0, üç tane 3 (= *n*). En büyük üç özvektörden kurulan dönmeler, ilk kamera *I*'ya getirilince gerçekle Frobenius normunda 10⁻¹⁵ mertebesinde aynıdır.
- Öteleme ortalaması, dört kamera: *c* = (0, 0, 0), (1, 0, 0), (1, 1, 0), (0; 1; 0,5); *R*₁ = *I*, *R*₂ = *z* çevresinde 30°, *R*₃ = *x* çevresinde 20°, *R*₄ = *y* çevresinde −15°. Altı çiftte *t̂*ᵢⱼ = *R*ⱼ(*c*ᵢ − *c*ⱼ)/‖·‖, *v*ᵢⱼ = −*R*ⱼᵀ*t̂*ᵢⱼ. Çift (1,2)'de *R*₂ᵀ*t̂*₁₂ ile *c*₁ − *c*₂ yönünün kosinüsü 1,0000; yanlış dönmeyle (*R*₁ᵀ*t̂*₁₂) 0,8660, yani 30° sapma. *A* 18×12; *c*₁ = 0 ile 18×9. En küçük iki tekil değer 0,7619 ve 0: boş uzay tek boyutlu. Boş uzay vektörü ‖*c*₂ − *c*₁‖ = 1 olacak biçimde ölçeklenince merkezler gerçekle 2,2×10⁻¹⁶ farklıdır.

### Kod: EPnP, küçük artımlı SfM, kayma ve COLMAP

Dosya: `asama-4/kod/0023_artimli_sfm_colmap.py`. Ortam: Python 3.12, NumPy 2.5.5, OpenCV (contrib) 5.1.0, Matplotlib, pycolmap 4.2.1 (COLMAP 4.2.1, CUDA'sız); yalnız CPU; bu makinede yaklaşık 11 dakika. Tohum sabit (NumPy 23, OpenCV 23, COLMAP 0). COLMAP adımları tek iş parçacığıyla çalışır (`num_threads = 1`): çok iş parçacığında görüntü kimlikleri ve RANSAC sırası çalıştırmadan çalıştırmaya değişir, nokta sayıları birkaç birim oynar. Tek iş parçacığında iki çalıştırma süreler dışında birebir aynı çıktı. Veri: TUM RGB-D `freiburg1_xyz` sırasının ilk 200 renkli karesi (640×480) ve yer gerçeği (`groundtruth.txt`: zaman, `t_x, t_y, t_z, q_x, q_y, q_z, q_w`; renk kamerasının optik merkezinin dünya çerçevesindeki pozu). Bu derste kamera karesi yerine bu hareketli kamera videosu kullanılır. Kamera: TUM fr1 renk kamerası *f*ₓ = 517,3, `f_y = 516,5`, *c*ₓ = 318,6, `c_y = 255,3`, bozulma *k*₁, *k*₂, *p*₁, *p*₂, *k*₃ = 0,2624; −0,9531; −0,0054; 0,0026; 1,1633 (TUM dosya biçimi sayfası). COLMAP ara dosyaları `asama-4/.denetim/0023_colmap/` altına yazılır. Temel işlevler:

- `rodrigues`: dönme vektöründen matris, çok kamera için vektörleştirilmiş (SZ (2.34)). `procrustes`: mutlak yönelim (SZ (6.32)), det düzeltmeli.
- `epnp`: 4c'nin 1-7. adımları. `M` 2*n*×12; boş uzay vektörü `np.linalg.svd(M)[2][-1]`; *β* altı uzaklıktan.
- `Goruntu`: SIFT (2000 nokta), anahtar noktalar `undistortPoints(..., P=K)` ile bozulmasız piksele çevrilir; `p3` her özniteliğin 3B nokta kimliğidir (−1: yok).
- `ortusme`, `ortusme_ile_sec`: örtüşme oranı ve onunla kare aralığı seçimi (10. bölüm). `esle_dogrula`: oran testi (0,8), `findEssentialMat` (1 px) ve aynı eşikte `findHomography`: `N_E`, `N_H`.
- `Model.ucgenle`: 6. bölümün süzgeci (kiralite, 4 px, 1,5°). `Model.kaydet`: 2B-3B eşleşmeleri toplar, `solvePnPRansac` (AP3P, 4 px) + `solvePnPRefineLM`.
- `Model.demet_ayari`: Konu 2'nin LM + Schur tümleyeni çözücüsü. Dönmede sol küçük artım `R ← exp([δ]_(×))R`; `∂X^c/∂δ = −[RX]_(×)`, ∂*X*ᶜ/∂*t* = *I*, ∂*X*ᶜ/∂*X* = *R*. Cauchy kaybı IRLS ağırlığıyla: *w* = 1/(1 + ‖*r*‖²). Kamera çiftlerinin Schur katkısı `W_a V^(−1) W_b^T` vektörleştirilmiş toplanır. Ölçek için ilk çiftin ikinci kamerasının bir öteleme bileşeni sabitlenir.
- `tam_artimli`: üç strateji: demet ayarı yok; her kayıttan sonra yerel BA (yeni görüntü + en çok nokta paylaşan 5 görüntü); yerel BA + model %10 büyüyünce küresel BA.
- `bolum_colmap`: bozulması giderilmiş 50 kare, `PINHOLE` kamera, öznitelik, eşleme ve mapper'da tek iş parçacığı, `extract_features`, `match_sequential`, `incremental_mapping`, `match_exhaustive`, `global_mapping`; veritabanını `sqlite3` ile okur.

```
"""Ders 0023 — Hareketten yapı ve COLMAP.

Bölümler:
  1. Elle örnek: P3P kosinüs yasası, başlangıç çifti oranı, üçgenleme açısı,
     yeniden izdüşüm hatası, RANSAC yineleme sayısı, sonraki en iyi görüntü puanı, kayma
  2. EPnP (NumPy) ve OpenCV: gürültüsüz/gürültülü sentetik veri, solvePnPRansac ile aykırı değer
  3. Video kare seçimi: bulanıklık (Laplace varyansı) ve örtüşme oranı (TUM fr1_xyz, ilk 200 kare -> 50)
  4. Küçük artımlı SfM (NumPy + OpenCV): başlangıç çifti, üçüncü görüntü PnP, üçgenleme süzgeci
  5. Artımlı SfM'in tamamı: demet ayarı sıklığı ve birikimli kayma (yer gerçeğiyle)
  6. COLMAP (pycolmap): öznitelik, ardışık eşleme, veritabanı, mapper, çıktı dosyaları
  7. COLMAP: tam eşleme süresi, küresel SfM (GLOMAP), bozulma parametresi tuzağı
Veri: TUM RGB-D freiburg1_xyz (asama-4/veri/tum/). Yalnız CPU, birkaç dakika. Tohum sabit.
"""
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf

KOK = Path(__file__).resolve().parent.parent          # asama-4
TUM = KOK / "veri/tum/rgbd_dataset_freiburg1_xyz"
CIKTI = KOK / "kod/cikti"
CALISMA = KOK / ".denetim/0023_colmap"               # COLMAP ara dosyaları (yalnız bu ders)
CIKTI.mkdir(parents=True, exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
RNG = np.random.default_rng(23)
cv2.setRNGSeed(23)

# TUM fr1 renk kamerası (https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)
K = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1.0]])
DIST = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])   # k1 k2 p1 p2 k3


def baslik(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)


# ---------------------------------------------------------------- ortak geometri
def rodrigues(r):
    """N x 3 dönme vektöründen N x 3 x 3 dönme matrisi (SZ (2.34))."""
    r = np.atleast_2d(r)
    th = np.linalg.norm(r, axis=1)[:, None, None]
    k = np.where(th > 1e-12, r[:, :, None] / np.maximum(th, 1e-12), 0)[:, :, 0]
    Kx = np.zeros((len(r), 3, 3))
    Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    Kx[:, 1, 0], Kx[:, 2, 0], Kx[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def izdusur(R, t, X, Kmat=K):
    """X (N x 3) -> piksel (N x 2) ve derinlik (N,)."""
    Xc = X @ R.T + t
    uv = Xc @ Kmat.T
    return uv[:, :2] / uv[:, 2:3], Xc[:, 2]


def ucgen_acisi(c1, c2, X):
    """COLMAP (3): iki kamera merkezinden noktaya ışınlar arası açı (derece)."""
    a = c1 - X
    b = c2 - X
    cosa = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(cosa, -1, 1)))


def ransac_yineleme(p, w, s):
    return int(np.ceil(np.log(1 - p) / np.log(1 - w ** s)))


def procrustes(A, B):
    """B ~ R A + t (SZ §6.1.5, (6.32)): ağırlık merkezi + SVD, det düzeltmesi."""
    ca, cb = A.mean(0), B.mean(0)
    C = (B - cb).T @ (A - ca)
    U, _, Vt = np.linalg.svd(C)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, cb - R @ ca


def aci_farki(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


# ---------------------------------------------------------------- 1. elle örnek
def elle_ornek():
    baslik("1. Elle örnek")
    print("-- 1a. P3P: kosinüs yasası (SZ (6.36)-(6.40))")
    P = np.array([[0, 0, 2.0], [2, 0, 4], [0, 2, 4]])
    d = np.linalg.norm(P, axis=1)
    xh = P / d[:, None]
    print("birim yönler x̂_i:\n", xh)
    print("d_i (gerçek):", d)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        cij = xh[i] @ xh[j]
        dij2 = np.sum((P[i] - P[j]) ** 2)
        f = d[i] ** 2 + d[j] ** 2 - 2 * d[i] * d[j] * cij - dij2
        print(f"  ({i+1},{j+1}): c_ij = {cij:.4f}  d_ij^2 = {dij2:.1f}  f_ij = {f:.2e}")
    # cv2.solveP3P: K = I, piksel = normalleştirilmiş koordinat
    uv = P[:, :2] / P[:, 2:3]
    n, rv, tv = cv2.solveP3P(P, uv, np.eye(3), None, cv2.SOLVEPNP_P3P)
    print(f"cv2.solveP3P çözüm sayısı: {n}")
    for k in range(n):
        R = cv2.Rodrigues(rv[k])[0]
        print(f"  çözüm {k}: dönme açısı = {np.degrees(np.linalg.norm(rv[k])):.3f}°, t = {tv[k].ravel()}, "
              f"derinlikler = {(P @ R.T + tv[k].ravel())[:, 2]}")
    # dördüncü nokta ile ayırt etme
    n2 = cv2.solveP3P(P, uv, np.eye(3), None, cv2.SOLVEPNP_AP3P)[0]
    print(f"cv2.solveP3P (AP3P) çözüm sayısı: {n2}")
    P4 = np.array([1.0, 1.0, 3.0])
    for k in range(n):
        R = cv2.Rodrigues(rv[k])[0]
        q, _ = izdusur(R, tv[k].ravel(), P4[None], np.eye(3))
        print(f"  4. nokta (1, 1, 3) çözüm {k} ile: izdüşüm {q[0]}  (ölçülen {P4[:2]/P4[2]})")

    print("\n-- 1b. Başlangıç çifti: N_H/N_E oranı (COLMAP §4.1, eşik 0,8)")
    for NE, NH in [(420, 380), (400, 200)]:
        r = NH / NE
        print(f"  N_E = {NE}, N_H = {NH}: oran = {r:.3f} -> {'RED (düzlem/dönme)' if r >= 0.8 else 'kabul'}")
    print("\n-- 1c. Üçgenleme açısı, COLMAP (3)")
    ta, tb, X = np.array([0, 0, 0.0]), np.array([0.2, 0, 0]), np.array([0.1, 0, 1.0])
    a, b = ta - X, tb - X
    cosa = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    print(f"  a = {a}, b = {b}, a·b = {a @ b:.4f}, |a||b| = {np.linalg.norm(a)*np.linalg.norm(b):.4f}, "
          f"cos α = {cosa:.4f}, α = {np.degrees(np.arccos(cosa)):.2f}°")
    print("\n-- 1d. Derinlik ve yeniden izdüşüm hatası, COLMAP (4)-(5)")
    Pm = np.hstack([np.eye(3), np.zeros((3, 1))])
    Xh = np.array([0.1, 0.2, 2.0, 1.0])
    xyz = Pm @ Xh
    xbar = np.array([0.052, 0.099])
    e = np.linalg.norm(xbar - xyz[:2] / xyz[2])
    print(f"  derinlik d = {xyz[2]:.1f}, izdüşüm = {xyz[:2]/xyz[2]}, ölçüm = {xbar}, "
          f"e = {e:.6f} (normalleştirilmiş), f = 500 ile {500*e:.3f} px")
    print("\n-- 1e. RANSAC yineleme sayısı N = ln(1-p)/ln(1-w^s), p = 0,99, w = 0,5")
    for s, ad in [(3, "P3P"), (4, "P3P + 1 ayırt edici"), (5, "beş nokta E"), (6, "DLT PnP"), (8, "sekiz nokta F")]:
        print(f"  s = {s} ({ad}): N = {ransac_yineleme(0.99, 0.5, s)}")
    print("\n-- 1f. Sonraki en iyi görüntü puanı (COLMAP §4.2), N_L = 2, G_l = 2^l, w_l = G_l^2")
    for ad, pts in [("toplu", np.array([[0.1, 0.1], [0.2, 0.15], [0.3, 0.3], [0.15, 0.4]])),
                    ("dağınık", np.array([[0.1, 0.1], [0.9, 0.15], [0.2, 0.8], [0.7, 0.7]]))]:
        print(f"  {ad}: puan = {nbv_puan(pts, 2, ayrinti=True)}")
    print("\n-- 1g. Kayma: her adımda %1 ölçek hatası, 49 adım")
    print(f"  1,01^49 = {1.01**49:.4f}")
    print("\n-- 1h. Dönme ortalaması (chordal, spektral): 3 kamera")
    Rs = [np.eye(3), rodrigues(np.array([0, 0, np.pi / 2]))[0], rodrigues(np.array([np.pi / 2, 0, 0]))[0]]
    G = np.zeros((9, 9))
    for i in range(3):
        for j in range(3):
            G[3 * i:3 * i + 3, 3 * j:3 * j + 3] = Rs[i] @ Rs[j].T       # R_i R_j^T (göreli ölçümler)
    w, V = np.linalg.eigh(G)
    print(f"  G özdeğerleri: {np.abs(w).round(6)}")
    Y = V[:, -3:] * np.sqrt(3)
    Rh = []
    for i in range(3):
        U, _, Wt = np.linalg.svd(Y[3 * i:3 * i + 3])
        B = U @ Wt
        Rh.append(B * np.sign(np.linalg.det(B)))
    Q = Rh[0].T                                     # ayar: ilk kamerayı I yap
    print("  kurtarılan R_i Q ile gerçeğin farkı, Frobenius normu: " +
          ", ".join(f"{np.linalg.norm(Rh[i] @ Q - Rs[i]):.2e}" for i in range(3)))

    print("\n-- 1i. Öteleme ortalaması (doğrusal, izdüşüm kısıtı): 4 kamera, 6 çift")
    c = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.5]])
    Rs = [np.eye(3), rodrigues(np.radians([0, 0, 30]))[0], rodrigues(np.radians([20, 0, 0]))[0],
          rodrigues(np.radians([0, -15, 0]))[0]]
    ciftler = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    A = np.zeros((3 * len(ciftler), 12))
    for k, (i, j) in enumerate(ciftler):
        tij = Rs[j] @ (c[i] - c[j])                   # X^j = R_ij X^i + t_ij (Ders 16)
        tij /= np.linalg.norm(tij)                    # yalnız yön bilinir
        v = -Rs[j].T @ tij                            # c_i -> c_j yönü, dünya çerçevesinde
        if (i, j) == (0, 1):
            u = c[j] - c[i]
            print(f"  çift (1,2): R_j^T t̂_ij · (c_i - c_j)/|.| = {(Rs[j].T @ tij) @ -u / np.linalg.norm(u):.4f}; "
                  f"R_i^T t̂_ij ile = {(Rs[i].T @ tij) @ -u / np.linalg.norm(u):.4f}")
        Pv = np.eye(3) - np.outer(v, v)               # v'ye dik bileşeni ölçer
        A[3 * k:3 * k + 3, 3 * j:3 * j + 3] = Pv
        A[3 * k:3 * k + 3, 3 * i:3 * i + 3] = -Pv
    _, sv, Vt = np.linalg.svd(A[:, 3:])               # ayar: c_1 = 0; ölçek: |x| = 1
    x = Vt[-1].reshape(3, 3)
    ch = np.vstack([np.zeros(3), x])
    if sum((ch[j] - ch[i]) @ (c[j] - c[i]) for i, j in ciftler) < 0:   # işaret: yönlerle aynı
        ch = -ch
    print(f"  A boyutu {A.shape} (c_1 atılınca {A[:, 3:].shape}); en küçük iki tekil değer: {sv[-2:]}")
    ch *= np.linalg.norm(c[1]) / np.linalg.norm(ch[1])    # ölçeği |c_2 - c_1| ile karşılaştır
    print("  kurtarılan merkezler (|c_2 - c_1| = 1 ölçeğinde):\n", ch)
    print(f"  gerçekle en büyük fark: {np.abs(ch - c).max():.2e}")


def nbv_puan(pts01, L, ayrinti=False):
    """pts01: [0,1)^2 içinde görünen noktalar. Her düzeyde dolu hücre sayısı x G_l^2."""
    S = 0
    for l in range(1, L + 1):
        Kl = 2 ** l
        hucre = np.unique(np.floor(np.clip(pts01, 0, 1 - 1e-9) * Kl).astype(int), axis=0)
        if ayrinti:
            print(f"    düzey {l}: G = {Kl}, dolu hücre = {len(hucre)}, katkı = {len(hucre)} x {Kl*Kl} = {len(hucre)*Kl*Kl}")
        S += len(hucre) * Kl * Kl
    return S


# ---------------------------------------------------------------- 2. EPnP
def epnp(Xw, uv, Kmat):
    """EPnP, tek boş uzay vektörlü (N = 1) durum. Döner: R, t."""
    n = len(Xw)
    c1 = Xw.mean(0)
    U, S, Vt = np.linalg.svd(Xw - c1, full_matrices=False)
    C = np.vstack([c1, c1 + (S[:, None] / np.sqrt(n)) * Vt])    # 4 x 3 denetim noktası
    Ch = np.vstack([C.T, np.ones(4)])                             # 4 x 4
    alfa = np.linalg.solve(Ch, np.vstack([Xw.T, np.ones(n)])).T   # n x 4, satır toplamı 1
    fu, fv, uc, vc = Kmat[0, 0], Kmat[1, 1], Kmat[0, 2], Kmat[1, 2]
    M = np.zeros((2 * n, 12))
    for j in range(4):
        M[0::2, 3 * j] = alfa[:, j] * fu
        M[0::2, 3 * j + 2] = alfa[:, j] * (uc - uv[:, 0])
        M[1::2, 3 * j + 1] = alfa[:, j] * fv
        M[1::2, 3 * j + 2] = alfa[:, j] * (vc - uv[:, 1])
    v = np.linalg.svd(M)[2][-1].reshape(4, 3)                    # kamera çerçevesinde denetim noktaları (ölçeksiz)
    dv, dw = [], []
    for i in range(4):
        for j in range(i + 1, 4):
            dv.append(np.linalg.norm(v[i] - v[j]))
            dw.append(np.linalg.norm(C[i] - C[j]))
    dv, dw = np.array(dv), np.array(dw)
    beta = dv @ dw / (dv @ dv)
    Cc = beta * v
    Xc = alfa @ Cc
    if np.median(Xc[:, 2]) < 0:                                   # derinlik pozitif olmalı
        Xc = -Xc
    R, t = procrustes(Xw, Xc)
    return R, t, M


def bolum_epnp():
    baslik("2. EPnP (NumPy) ve OpenCV")
    n = 60
    Rg = rodrigues(np.array([0.1, -0.2, 0.05]))[0]
    tg = np.array([0.2, -0.1, 4.0])
    Xw = RNG.uniform([-1.5, -1.0, -1.0], [1.5, 1.0, 1.0], (n, 3))
    uv0, z = izdusur(Rg, tg, Xw)
    print(f"{n} nokta, derinlik aralığı {z.min():.2f}-{z.max():.2f} m, K = TUM fr1")
    R, t, M = epnp(Xw, uv0, K)
    sv = np.linalg.svd(M, compute_uv=False)
    print(f"M boyutu {M.shape}; en küçük üç tekil değer: {sv[-3:]}")
    e_R, e_t = aci_farki(R, Rg), np.linalg.norm(t - tg)
    print(f"gürültüsüz NumPy EPnP: dönme hatası {e_R:.2e}°, öteleme hatası {e_t:.2e} m "
          f"-> eşik 1e-6: {'GEÇTİ' if e_R < 1e-6 and e_t < 1e-6 else 'KALDI'}")
    print(f"{'σ (px)':>7} {'NumPy dönme°':>13} {'NumPy öt. mm':>13} {'cv2 EPnP°':>10} {'cv2 öt. mm':>11} {'cv2+LM°':>8} {'cv2+LM mm':>10}")
    tablo = []
    for s in [0.5, 1.0, 2.0, 4.0]:
        a = []
        for _ in range(200):
            uv = uv0 + RNG.normal(0, s, uv0.shape)
            R1, t1, _ = epnp(Xw, uv, K)
            ok, rv, tv = cv2.solvePnP(Xw, uv, K, None, flags=cv2.SOLVEPNP_EPNP)
            R2 = cv2.Rodrigues(rv)[0]
            rv3, tv3 = cv2.solvePnPRefineLM(Xw, uv, K, None, rv.copy(), tv.copy())
            R3 = cv2.Rodrigues(rv3)[0]
            a.append([aci_farki(R1, Rg), 1e3 * np.linalg.norm(t1 - tg), aci_farki(R2, Rg),
                      1e3 * np.linalg.norm(tv.ravel() - tg), aci_farki(R3, Rg), 1e3 * np.linalg.norm(tv3.ravel() - tg)])
        m = np.median(a, axis=0)
        tablo.append([s, *m])
        print(f"{s:7.1f} {m[0]:13.3f} {m[1]:13.1f} {m[2]:10.3f} {m[3]:11.1f} {m[4]:8.3f} {m[5]:10.1f}")
    print("(200 deneme medyanı)")
    # aykırı değerler: %30 rastgele piksel
    uv = uv0 + RNG.normal(0, 1.0, uv0.shape)
    kotu = RNG.choice(n, 18, replace=False)
    uv[kotu] = RNG.uniform([0, 0], [640, 480], (18, 2))
    ok, rv, tv = cv2.solvePnP(Xw, uv, K, None, flags=cv2.SOLVEPNP_EPNP)
    print(f"\n%30 aykırı değer (18/60), σ = 1 px:")
    print(f"  solvePnP (EPnP, RANSAC yok): dönme hatası {aci_farki(cv2.Rodrigues(rv)[0], Rg):.2f}°, "
          f"öteleme hatası {1e3*np.linalg.norm(tv.ravel()-tg):.0f} mm")
    ok, rv, tv, inl = cv2.solvePnPRansac(Xw, uv, K, None, iterationsCount=1000, reprojectionError=4.0,
                                         confidence=0.999, flags=cv2.SOLVEPNP_AP3P)
    inl = inl.ravel()
    dogru = len(set(inl) & set(np.setdiff1d(np.arange(n), kotu)))
    print(f"  solvePnPRansac (AP3P örnek, EPnP son): iç değer {len(inl)}, bunların {dogru}'i gerçek iç değer; "
          f"dönme hatası {aci_farki(cv2.Rodrigues(rv)[0], Rg):.3f}°, öteleme hatası {1e3*np.linalg.norm(tv.ravel()-tg):.1f} mm")
    return np.array(tablo)


# ---------------------------------------------------------------- 3. veri ve kare seçimi
def tum_oku():
    adlar = [l.split()[1] for l in open(TUM / "rgb.txt") if not l.startswith("#")]
    gt = np.loadtxt(TUM / "groundtruth.txt")
    return adlar, gt


def gt_poz(gt, ts):
    """En yakın zaman damgasındaki yer gerçeği: dünya<-kamera dönmesi ve kamera merkezi."""
    i = np.argmin(np.abs(gt[:, 0] - ts))
    q = gt[i, 4:8] / np.linalg.norm(gt[i, 4:8])      # dosyada 4 basamak: birim yap
    qx, qy, qz, qw = q
    R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                  [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                  [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
    return R, gt[i, 1:4], abs(gt[i, 0] - ts)


def kare_sec(adlar, N=200, grup=4):
    baslik("3. Video kare seçimi (ilk 200 kare -> 50)")
    keskin = np.array([cv2.Laplacian(cv2.imread(str(TUM / a), cv2.IMREAD_GRAYSCALE), cv2.CV_64F).var()
                       for a in adlar[:N]])
    sec = [g * grup + int(np.argmax(keskin[g * grup:(g + 1) * grup])) for g in range(N // grup)]
    print(f"Laplace varyansı: en küçük {keskin.min():.1f}, medyan {np.median(keskin):.1f}, en büyük {keskin.max():.1f}")
    esik = np.percentile(keskin, 20)
    print(f"alt %20 eşiği {esik:.1f}: {np.sum(keskin < esik)} kare bulanık sayılır; seçilenlerden "
          f"{np.sum(keskin[sec] < esik)} tanesi bu eşiğin altında")
    print(f"seçilen 50 karenin ortalama keskinliği {keskin[sec].mean():.1f}, her 4. kare kuralının {keskin[::grup].mean():.1f}")
    print(f"seçilen kare sırası (ilk 10): {sec[:10]}")
    return np.array(sec), keskin


# ---------------------------------------------------------------- 4-5. artımlı SfM
class Goruntu:
    def __init__(self, ad, gri):
        self.ad = ad
        kp, self.des = SIFT.detectAndCompute(gri, None)
        xy = np.array([k.pt for k in kp], np.float64)
        self.xy = cv2.undistortPoints(xy[:, None], K, DIST, P=K)[:, 0]   # bozulmasız piksel
        self.p3 = -np.ones(len(xy), int)                                   # her öznitelik için 3B nokta kimliği


SIFT = cv2.SIFT_create(nfeatures=2000)
MIN_ACI_ILK = 8.0     # COLMAP: 16°, bulamazsa yarıya indirir (16 -> 8)
ESLESTIR = cv2.BFMatcher(cv2.NORM_L2)


def esle_dogrula(a, b):
    """Oran testi + esas matris RANSAC (geometrik doğrulama) + homografi iç değer sayısı."""
    m = ESLESTIR.knnMatch(a.des, b.des, k=2)
    m = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
    if len(m) < 30:
        return None
    ia = np.array([x.queryIdx for x in m])
    ib = np.array([x.trainIdx for x in m])
    try:
        E, me = cv2.findEssentialMat(a.xy[ia], b.xy[ib], K, cv2.RANSAC, 0.999, 1.0)
    except cv2.error:                       # beş nokta polinomu bozuk örnekte hata verebilir
        return None
    if E is None or E.shape != (3, 3):
        return None
    me = me.ravel().astype(bool)
    H, mh = cv2.findHomography(a.xy[ia], b.xy[ib], cv2.RANSAC, 1.0)   # E ile aynı eşik
    nh = int(mh.sum()) if mh is not None else 0
    return dict(ia=ia[me], ib=ib[me], E=E, NE=int(me.sum()), NH=nh, ham=len(m))


def ortusme(G, E, i, j):
    """Örtüşme oranı: doğrulanmış eşleşme (E iç değeri) / öznitelik sayısı; doğrulanmamış çiftte 0."""
    return E[(i, j)]["NE"] / min(len(G[i].xy), len(G[j].xy)) if (i, j) in E else 0.0


def ortusme_ile_sec(G, E, esik=0.25, pencere=10):
    """Kare aralığı seçimi: her adımda örtüşmesi eşiği geçen en uzak kareye atla.

    Yakın kare: oran yüksek ama paralaks az. Uzak kare: paralaks çok ama eşleşme kopabilir.
    En uzak uygun kare ikisini dengeler. Uygun kare yoksa bir sonraki kare alınır.
    """
    secim = [0]
    while secim[-1] < len(G) - 1:
        i = secim[-1]
        uygun = [j for j in range(i + 1, min(i + pencere, len(G) - 1) + 1) if ortusme(G, E, i, j) >= esik]
        secim.append(max(uygun) if uygun else i + 1)
    return np.array(secim)


def poz_ve_aci(a, b, d):
    """recoverPose + medyan üçgenleme açısı (a kamerası orijinde)."""
    _, R, t, mp = cv2.recoverPose(d["E"], a.xy[d["ia"]], b.xy[d["ib"]], K)
    t = t.ravel()
    P0 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = K @ np.hstack([R, t[:, None]])
    X4 = cv2.triangulatePoints(P0, P1, a.xy[d["ia"]].T, b.xy[d["ib"]].T)
    X = (X4[:3] / X4[3]).T
    aci = ucgen_acisi(np.zeros(3), -R.T @ t, X)
    return R, t, float(np.median(aci))


class Model:
    def __init__(self, G):
        self.G = G
        self.poz = {}                      # i -> (R, t) kamera<-dünya
        self.X = np.zeros((0, 3))
        self.gozlem = []                   # (i, öznitelik, nokta)

    def merkez(self, i):
        R, t = self.poz[i]
        return -R.T @ t

    def gozlem_ekle(self, i, f, p):
        self.G[i].p3[f] = p
        self.gozlem.append((i, f, p))

    def ucgenle(self, i, j, d, min_aci=1.5, max_hata=4.0):
        """i ile j arasında yeni noktalar: kiralite, yeniden izdüşüm ve açı süzgeci."""
        a, b = self.G[i], self.G[j]
        if i > j:
            ia, ib = d["ib"], d["ia"]
        else:
            ia, ib = d["ia"], d["ib"]
        yeni = (a.p3[ia] < 0) & (b.p3[ib] < 0)
        ia, ib = ia[yeni], ib[yeni]
        if len(ia) == 0:
            return 0, {}
        Ra, ta = self.poz[i]
        Rb, tb = self.poz[j]
        X4 = cv2.triangulatePoints(K @ np.hstack([Ra, ta[:, None]]), K @ np.hstack([Rb, tb[:, None]]),
                                   a.xy[ia].T, b.xy[ib].T)
        X = (X4[:3] / X4[3]).T
        qa, za = izdusur(Ra, ta, X)
        qb, zb = izdusur(Rb, tb, X)
        ea = np.linalg.norm(qa - a.xy[ia], axis=1)
        eb = np.linalg.norm(qb - b.xy[ib], axis=1)
        aci = ucgen_acisi(self.merkez(i), self.merkez(j), X)
        k_kir = (za > 0) & (zb > 0)
        k_hata = (ea < max_hata) & (eb < max_hata)
        k_aci = aci >= min_aci
        iyi = k_kir & k_hata & k_aci
        p0 = len(self.X)
        self.X = np.vstack([self.X, X[iyi]])
        for n, (fa, fb) in enumerate(zip(ia[iyi], ib[iyi])):
            self.gozlem_ekle(i, fa, p0 + n)
            self.gozlem_ekle(j, fb, p0 + n)
        return int(iyi.sum()), dict(aday=len(X), kiralite=int((~k_kir).sum()), hata=int((k_kir & ~k_hata).sum()),
                                    aci=int((k_kir & k_hata & ~k_aci).sum()), medyan_aci=float(np.median(aci)))

    def kaydet(self, n, eslesmeler, ayrinti=False):
        """2B-3B eşleşmeleri topla, solvePnPRansac (AP3P) + LM iyileştirme."""
        g = self.G[n]
        f2, p3 = [], []
        for m, d in eslesmeler.items():
            if m not in self.poz:
                continue
            fn, fm = (d["ia"], d["ib"]) if n < m else (d["ib"], d["ia"])
            k = self.G[m].p3[fm] >= 0
            f2.extend(fn[k])
            p3.extend(self.G[m].p3[fm][k])
        f2, ind = np.unique(np.array(f2, int), return_index=True)
        p3 = np.array(p3, int)[ind]
        if len(f2) < 30:
            return None
        ok, rv, tv, inl = cv2.solvePnPRansac(self.X[p3], g.xy[f2], K, None, iterationsCount=2000,
                                             reprojectionError=4.0, confidence=0.999, flags=cv2.SOLVEPNP_AP3P)
        if not ok or inl is None or len(inl) < 30:
            return None
        inl = inl.ravel()
        rv, tv = cv2.solvePnPRefineLM(self.X[p3[inl]], g.xy[f2[inl]], K, None, rv, tv)
        R, t = cv2.Rodrigues(rv)[0], tv.ravel()
        self.poz[n] = (R, t)
        for f, p in zip(f2[inl], p3[inl]):
            self.gozlem_ekle(n, f, p)
        q, _ = izdusur(R, t, self.X[p3[inl]])
        hata = np.linalg.norm(q - g.xy[f2[inl]], axis=1)
        return dict(n23=len(f2), inl=len(inl), hata=float(np.mean(hata)))

    def yeniden_izdusum(self):
        o = np.array(self.gozlem)
        e = []
        for i in np.unique(o[:, 0]):
            s = o[o[:, 0] == i]
            q, _ = izdusur(*self.poz[i], self.X[s[:, 2]])
            e.append(np.linalg.norm(q - self.G[i].xy[s[:, 1]], axis=1))
        return float(np.mean(np.concatenate(e)))

    def demet_ayari(self, degisken, sabit_olcek=None, max_iter=10):
        """Seyrek demet ayarı (Ders 22): LM + Schur tümleyeni, Cauchy kaybı (IRLS ağırlığı).

        degisken: pozu ayarlanacak görüntüler; onların gördüğü noktalar da ayarlanır,
        bu noktaları gören öteki görüntüler sabit kalır. sabit_olcek = (görüntü, öteleme bileşeni):
        ölçek ayar serbestliğini sabitler.
        """
        o = np.array(self.gozlem)
        degisken = [i for i in degisken if i in self.poz]
        noktalar = np.unique(o[np.isin(o[:, 0], degisken), 2])
        o = o[np.isin(o[:, 2], noktalar)]
        ci = {c: k for k, c in enumerate(degisken)}
        pi = {p: k for k, p in enumerate(noktalar)}
        oc = np.array([ci.get(c, -1) for c in o[:, 0]])           # -1: sabit kamera
        op = np.array([pi[p] for p in o[:, 2]])
        uv = np.array([self.G[c].xy[f] for c, f in o[:, :2]])
        Rall = np.array([self.poz[c][0] for c in o[:, 0]])
        tall = np.array([self.poz[c][1] for c in o[:, 0]])
        nc, npn, no = len(degisken), len(noktalar), len(o)
        X = self.X[noktalar].copy()
        Rv = np.array([self.poz[c][0] for c in degisken])
        tv = np.array([self.poz[c][1] for c in degisken])
        dg = oc >= 0
        sabit_k = None
        if sabit_olcek is not None and sabit_olcek[0] in ci:
            sabit_k = 6 * ci[sabit_olcek[0]] + 3 + sabit_olcek[1]

        def kur(Rv, tv, X):
            R = Rall.copy(); t = tall.copy()
            R[dg] = Rv[oc[dg]]; t[dg] = tv[oc[dg]]
            Xc = np.einsum("nij,nj->ni", R, X[op]) + t
            q = Xc @ K.T
            return R, Xc, q[:, :2] / q[:, 2:3] - uv

        def maliyet(r):                                            # Cauchy: c^2 log(1 + s/c^2), c = 1 px
            return float(np.sum(np.log1p(np.sum(r * r, axis=1))))

        R, Xc, r = kur(Rv, tv, X)
        c0 = maliyet(r)
        lam = 1e-3
        for it in range(max_iter):
            w = 1.0 / (1.0 + np.sum(r * r, axis=1))                # IRLS ağırlığı rho'(s)
            x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
            Jx = np.zeros((no, 2, 3))                              # d(piksel)/d(Xc)
            Jx[:, 0, 0] = K[0, 0] / z; Jx[:, 0, 2] = -K[0, 0] * x / z ** 2
            Jx[:, 1, 1] = K[1, 1] / z; Jx[:, 1, 2] = -K[1, 1] * y / z ** 2
            Jp = Jx @ R                                            # d/dX = Jx R
            RX = Xc - np.where(dg[:, None], tv[np.maximum(oc, 0)], tall)  # R X
            S = np.zeros((no, 3, 3))                               # -[RX]x : sol küçük dönme
            S[:, 0, 1], S[:, 0, 2], S[:, 1, 2] = RX[:, 2], -RX[:, 1], RX[:, 0]
            S[:, 1, 0], S[:, 2, 0], S[:, 2, 1] = -RX[:, 2], RX[:, 1], -RX[:, 0]
            Jc = np.concatenate([Jx @ S, Jx], axis=2)              # 2 x 6: [dönme | öteleme]
            wr = w[:, None] * r
            U = np.zeros((nc, 6, 6)); bc = np.zeros((nc, 6))
            np.add.at(U, oc[dg], np.einsum("nki,n,nkj->nij", Jc[dg], w[dg], Jc[dg]))
            np.add.at(bc, oc[dg], -np.einsum("nki,nk->ni", Jc[dg], wr[dg]))
            V = np.zeros((npn, 3, 3)); bp = np.zeros((npn, 3))
            np.add.at(V, op, np.einsum("nki,n,nkj->nij", Jp, w, Jp))
            np.add.at(bp, op, -np.einsum("nki,nk->ni", Jp, wr))
            Wn = np.einsum("nki,n,nkj->nij", Jc[dg], w[dg], Jp[dg])   # gözlem başına 6 x 3
            while True:
                Ud = U + lam * np.einsum("nii->ni", U)[:, :, None] * np.eye(6)
                Vd = V + lam * np.einsum("nii->ni", V)[:, :, None] * np.eye(3)
                Vi = np.linalg.inv(Vd + 1e-12 * np.eye(3))
                # Schur: S = U - sum W V^-1 W^T, sağ taraf bc - sum W V^-1 bp
                Sm = np.zeros((6 * nc, 6 * nc))
                for k in range(nc):
                    Sm[6 * k:6 * k + 6, 6 * k:6 * k + 6] = Ud[k]
                rhs = bc.ravel().copy()
                WVi = np.einsum("nij,njk->nik", Wn, Vi[op[dg]])
                np.add.at(rhs.reshape(nc, 6), oc[dg], -np.einsum("nij,nj->ni", WVi, bp[op[dg]]))
                # aynı noktayı gören değişken kamera çiftleri (a, b): S[a, b] -= W_a V^-1 W_b^T
                gi = np.argsort(op[dg], kind="stable")             # Wn sırasında indeksler, noktaya göre
                pts = op[dg][gi]
                bas = np.r_[0, np.nonzero(np.diff(pts))[0] + 1]
                boy = np.diff(np.r_[bas, len(pts)])
                grup = np.repeat(np.arange(len(bas)), boy)
                m = boy[grup]
                a_ = np.repeat(np.arange(len(pts)), m)
                k_ = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)
                b_ = bas[grup[a_]] + k_
                ia, ib = gi[a_], gi[b_]
                B = np.einsum("nij,nmj->nim", WVi[ia], Wn[ib])
                ca, cb = oc[dg][ia], oc[dg][ib]
                Sflat = np.zeros((nc * nc, 6, 6))
                np.add.at(Sflat, ca * nc + cb, B)
                Sm -= Sflat.reshape(nc, nc, 6, 6).transpose(0, 2, 1, 3).reshape(6 * nc, 6 * nc)
                if sabit_k is not None:
                    Sm[sabit_k, :] = 0; Sm[:, sabit_k] = 0; Sm[sabit_k, sabit_k] = 1; rhs[sabit_k] = 0
                dc = np.linalg.solve(Sm, rhs).reshape(nc, 6)
                tmp = bp.copy()
                np.add.at(tmp, op[dg], -np.einsum("nji,nj->ni", Wn, dc[oc[dg]]))
                dp = np.einsum("nij,nj->ni", Vi, tmp)
                Rv2 = np.array([cv2.Rodrigues(dc[k, :3])[0] @ Rv[k] for k in range(nc)])
                tv2 = tv + dc[:, 3:]
                X2 = X + dp
                R2, Xc2, r2 = kur(Rv2, tv2, X2)
                if maliyet(r2) < maliyet(r):
                    Rv, tv, X, R, Xc, r = Rv2, tv2, X2, R2, Xc2, r2
                    lam = max(lam / 10, 1e-7)
                    break
                lam *= 10
                if lam > 1e6:
                    break
            if lam > 1e6:
                break
        for k, c in enumerate(degisken):
            self.poz[c] = (Rv[k], tv[k])
        self.X[noktalar] = X
        self.son_ba = (c0, maliyet(r), it + 1)
        # süzgeç: büyük yeniden izdüşüm hatalı gözlemleri at (COLMAP filter_max_reproj_error = 4 px)
        e = np.linalg.norm(r, axis=1)
        kotu = set(map(tuple, o[e > 4.0]))
        if kotu:
            for (c, f, p) in kotu:
                self.G[c].p3[f] = -1
            self.gozlem = [g for g in self.gozlem if tuple(g) not in kotu]
        return len(o), len(kotu)


def yer_gercegi_hata(model, sec, adlar, gt, hizalama="ilk_cift", ilk=None):
    """Kamera merkezi hataları (m). ilk_cift: ilk çiftin GT pozu ve taban çizgisiyle; sim3: tüm merkezlerle."""
    ids = sorted(model.poz)
    C = np.array([model.merkez(i) for i in ids])
    G = []
    for i in ids:
        Rg, cg, dt = gt_poz(gt, float(Path(adlar[sec[i]]).stem))
        G.append((Rg, cg))
    Cg = np.array([g[1] for g in G])
    if hizalama == "ilk_cift":
        a, b = ilk
        Ra = model.poz[a][0]
        ca = model.merkez(a)
        Rga, cga = G[ids.index(a)]
        s = np.linalg.norm(Cg[ids.index(b)] - cga) / np.linalg.norm(model.merkez(b) - ca)
        # model dünyası -> a kamerası -> GT dünyası
        Ch = (s * (C - ca) @ Ra.T) @ Rga.T + cga
    else:
        import pycolmap
        T = pycolmap.estimate_sim3d(C, Cg)
        Ch = np.array([T * c for c in C])
    return np.array(ids), np.linalg.norm(Ch - Cg, axis=1), Ch, Cg


def artimli_sfm(sec, adlar, gt):
    baslik("4. Küçük artımlı SfM: başlangıç çifti, üçüncü görüntü PnP, üçgenleme")
    t0 = time.perf_counter()
    G = [Goruntu(adlar[i], cv2.imread(str(TUM / adlar[i]), cv2.IMREAD_GRAYSCALE)) for i in sec]
    t1 = time.perf_counter()
    E = {}
    for i in range(len(G)):
        komsu = list(range(i + 1, min(i + 11, len(G)))) + [i + 16, i + 32]   # pencere 10 + iki uzak kare
        for j in [j for j in komsu if j < len(G)]:
            d = esle_dogrula(G[i], G[j])
            if d is not None and d["NE"] >= 30:
                E[(i, j)] = d
    t2 = time.perf_counter()
    print(f"SIFT (2000/kare) 50 kare: {t1-t0:.1f} s; ardışık eşleme (pencere 10 + i+16, i+32) {len(E)} doğrulanmış çift: {t2-t1:.1f} s")
    ort = [E[(i, i + 1)]["NE"] / min(len(G[i].xy), len(G[i + 1].xy)) for i in range(len(G) - 1) if (i, i + 1) in E]
    ort10 = [E[(i, i + 10)]["NE"] / min(len(G[i].xy), len(G[i + 10].xy)) for i in range(len(G) - 10) if (i, i + 10) in E]
    print(f"örtüşme oranı (E iç değeri / öznitelik): komşu karelerde medyan {np.median(ort):.3f} (en küçük {min(ort):.3f}); "
          f"10 kare arayla medyan {np.median(ort10):.3f} ({len(ort10)} çift)")
    print("aralık k için medyan örtüşme oranı: " + ", ".join(
        f"{k}: {np.median([ortusme(G, E, i, i + k) for i in range(len(G) - k)]):.3f}" for k in range(1, 11)))
    anahtar = ortusme_ile_sec(G, E)
    print(f"örtüşmeyle kare aralığı seçimi (oran ≥ 0,25 olan en uzak kare, pencere 10): {len(anahtar)} anahtar kare; "
          f"aralıklar {np.diff(anahtar).tolist()}; videoda ortalama aralık {np.diff(sec[anahtar]).mean():.1f} kare")

    # başlangıç çifti tablosu
    print("\nBaşlangıç çifti adayları (bütün doğrulanmış çiftler; N_E'ye göre ilk 5 ve açıya göre ilk 5):")
    print(f"{'çift':>8} {'N_E':>5} {'N_H':>5} {'N_H/N_E':>8} {'medyan açı°':>11}  karar")
    aday = []
    for (i, j), d in E.items():
        R, t, aci = poz_ve_aci(G[i], G[j], d)
        aday.append((i, j, d["NE"], d["NH"], d["NH"] / d["NE"], aci, R, t))
    aday.sort(key=lambda x: -x[2])
    goster = aday[:5] + sorted(aday, key=lambda x: -x[5])[:5]
    for i, j, ne, nh, r, aci, _, _ in goster:
        print(f"{i:3d}-{j:<4d} {ne:5d} {nh:5d} {r:8.3f} {aci:11.2f}  "
              f"{'uygun' if (r < 0.8 and aci >= MIN_ACI_ILK and ne >= 100) else 'red'}")
    uygun = [a for a in aday if a[4] < 0.8 and a[5] >= MIN_ACI_ILK and a[2] >= 100]
    print(f"uygun aday sayısı {len(uygun)} / {len(aday)} (koşul: N_E ≥ 100, N_H/N_E < 0,8, medyan açı ≥ {MIN_ACI_ILK:.0f}°)")
    i0, j0, ne, nh, r, aci, R, t = max(uygun, key=lambda x: x[2])
    print(f"seçilen çift: {i0}-{j0} (N_E = {ne}, oran {r:.3f}, açı {aci:.2f}°); ölçüt: uygunlar içinde en büyük N_E")

    M = Model(G)
    M.poz[i0] = (np.eye(3), np.zeros(3))
    M.poz[j0] = (R, t)
    n, s = M.ucgenle(i0, j0, E[(i0, j0)])
    print(f"ilk üçgenleme: aday {s['aday']}, kiralite ile atılan {s['kiralite']}, hata > 4 px {s['hata']}, "
          f"açı < 1,5° {s['aci']}, kalan {n}; medyan açı {s['medyan_aci']:.2f}°")
    Rg0, cg0, _ = gt_poz(gt, float(Path(adlar[sec[i0]]).stem))
    Rg1, cg1, _ = gt_poz(gt, float(Path(adlar[sec[j0]]).stem))
    R_gt = Rg1.T @ Rg0                                # kamera1 <- kamera0
    t_gt = Rg1.T @ (cg0 - cg1)
    print(f"göreli poz yer gerçeğiyle: dönme farkı {aci_farki(R, R_gt):.3f}°, öteleme yönü farkı "
          f"{np.degrees(np.arccos(np.clip(t @ t_gt / np.linalg.norm(t_gt), -1, 1))):.2f}°, gerçek taban çizgisi "
          f"{1000*np.linalg.norm(cg1-cg0):.1f} mm")
    nb, nk = M.demet_ayari([j0], sabit_olcek=(j0, int(np.argmax(np.abs(t)))))
    print(f"iki görüntülü demet ayarı: {nb} gözlem, süzülen {nk}; ortalama yeniden izdüşüm {M.yeniden_izdusum():.3f} px")

    # üçüncü görüntü
    adaylar = [k for k in range(len(G)) if k not in M.poz]

    def eslesmeler(k):
        return {m: E[(min(k, m), max(k, m))] for m in M.poz if (min(k, m), max(k, m)) in E}

    def puan(k):
        es = eslesmeler(k)
        xy = []
        for m, d in es.items():
            fk, fm = (d["ia"], d["ib"]) if k < m else (d["ib"], d["ia"])
            xy.append(G[k].xy[fk[G[m].p3[fm] >= 0]])
        if not xy:
            return 0, 0
        xy = np.unique(np.vstack(xy), axis=0)
        return nbv_puan(xy / [640, 480], 6), len(xy)

    p = sorted(((puan(k), k) for k in adaylar), reverse=True)
    print("\nSonraki en iyi görüntü (N_L = 6 piramit puanı), ilk 4 aday: " +
          ", ".join(f"kare {k}: puan {s} ({nv} görünür nokta)" for (s, nv), k in p[:4]))
    k3 = p[0][1]
    r3 = M.kaydet(k3, eslesmeler(k3))
    Rk, tk = M.poz[k3]
    Rgk, cgk, _ = gt_poz(gt, float(Path(adlar[sec[k3]]).stem))
    print(f"üçüncü görüntü {k3}: 2B-3B eşleşme {r3['n23']}, RANSAC iç değer {r3['inl']}, "
          f"ortalama yeniden izdüşüm {r3['hata']:.3f} px")
    print(f"  dönme (kamera {k3} <- kamera {i0}) yer gerçeğiyle farkı {aci_farki(Rk, Rgk.T @ Rg0):.3f}°")
    eklenen = 0
    for m in list(M.poz):
        if m != k3 and (min(k3, m), max(k3, m)) in E:
            n, s = M.ucgenle(min(k3, m), max(k3, m), E[(min(k3, m), max(k3, m))])
            eklenen += n
    print(f"  yeni üçgenlenen nokta {eklenen}; toplam nokta {len(M.X)}, gözlem {len(M.gozlem)}")
    return G, E, (i0, j0), (R, t)


def tam_artimli(G, E, ilk, Rt, sec, adlar, gt, strateji):
    """strateji: 'yok' | 'yerel' | 'yerel+kuresel'."""
    i0, j0 = ilk
    M = Model(G)
    for g in G:
        g.p3[:] = -1
    M.poz[i0] = (np.eye(3), np.zeros(3))
    M.poz[j0] = Rt
    M.ucgenle(i0, j0, E[(i0, j0)])
    olcek = (j0, int(np.argmax(np.abs(Rt[1]))))
    if strateji != "yok":
        M.demet_ayari([j0], sabit_olcek=olcek)
    son_kuresel = len(M.poz)
    sira, n_kuresel, sure_ba = [], 0, 0.0
    t0 = time.perf_counter()
    while True:
        ad = [k for k in range(len(G)) if k not in M.poz]
        if not ad:
            break
        en, kbest = -1, None
        for k in ad:
            es = {m: E[(min(k, m), max(k, m))] for m in M.poz if (min(k, m), max(k, m)) in E}
            xy = []
            for m, d in es.items():
                fk, fm = (d["ia"], d["ib"]) if k < m else (d["ib"], d["ia"])
                xy.append(G[k].xy[fk[G[m].p3[fm] >= 0]])
            if xy:
                s = nbv_puan(np.unique(np.vstack(xy), axis=0) / [640, 480], 6)
                if s > en:
                    en, kbest = s, k
        if kbest is None:
            break
        es = {m: E[(min(kbest, m), max(kbest, m))] for m in M.poz if (min(kbest, m), max(kbest, m)) in E}
        r = M.kaydet(kbest, es)
        if r is None:
            break
        sira.append(kbest)
        for m in list(M.poz):
            if m != kbest and (min(kbest, m), max(kbest, m)) in E:
                M.ucgenle(min(kbest, m), max(kbest, m), E[(min(kbest, m), max(kbest, m))])
        tb = time.perf_counter()
        if strateji in ("yerel", "yerel+kuresel"):
            # yerel: yeni görüntü + onunla en çok nokta paylaşan 5 görüntü (COLMAP ba_local_num_images = 6)
            o = np.array(M.gozlem)
            pts = o[o[:, 0] == kbest, 2]
            ort = o[np.isin(o[:, 2], pts) & (o[:, 0] != kbest), 0]
            kom = [c for c, _ in sorted(zip(*np.unique(ort, return_counts=True)), key=lambda x: -x[1])][:5]
            yerel = [c for c in [kbest, *kom] if c != i0]
            M.demet_ayari(yerel, sabit_olcek=olcek if j0 in yerel else None, max_iter=5)
        if strateji == "yerel+kuresel" and len(M.poz) >= 1.1 * son_kuresel:
            M.demet_ayari([c for c in M.poz if c != i0], sabit_olcek=olcek, max_iter=5)
            son_kuresel = len(M.poz)
            n_kuresel += 1
        sure_ba += time.perf_counter() - tb
    if strateji == "yerel+kuresel":
        M.demet_ayari([c for c in M.poz if c != i0], sabit_olcek=olcek, max_iter=15)
        n_kuresel += 1
    sure = time.perf_counter() - t0
    return M, sira, n_kuresel, sure, sure_ba


def bolum_kayma(G, E, ilk, Rt, sec, adlar, gt):
    baslik("5. Artımlı SfM'in tamamı: demet ayarı sıklığı ve kayma")
    sonuc = {}
    print(f"{'strateji':>14} {'kayıtlı':>8} {'nokta':>6} {'yeniden izd. px':>15} {'küresel BA':>10} "
          f"{'süre s':>7} {'BA s':>6} {'ATE ilk çift mm':>15} {'son kare mm':>11} {'ATE Sim3 mm':>11}")
    for st in ["yok", "yerel", "yerel+kuresel"]:
        M, sira, nk, sure, sba = tam_artimli(G, E, ilk, Rt, sec, adlar, gt, st)
        ids, e1, Ch, Cg = yer_gercegi_hata(M, sec, adlar, gt, "ilk_cift", ilk)
        _, e2, Ch2, _ = yer_gercegi_hata(M, sec, adlar, gt, "sim3")
        sonuc[st] = (ids, e1, Ch, Cg, e2, Ch2)
        print(f"{st:>14} {len(M.poz):8d} {len(M.X):6d} {M.yeniden_izdusum():15.3f} {nk:10d} {sure:7.1f} {sba:6.1f} "
              f"{1000*np.sqrt(np.mean(e1**2)):15.1f} {1000*e1[np.argmax(ids)]:11.1f} {1000*np.sqrt(np.mean(e2**2)):11.1f}")
        a, b = ilk
        Ga, Gb = (gt_poz(gt, float(Path(adlar[sec[k]]).stem))[0] for k in (a, b))
        print(f"   ilk çiftin ({a}-{b}) göreli dönmesi, yer gerçeğiyle fark: "
              f"{aci_farki(M.poz[b][0] @ M.poz[a][0].T, Gb.T @ Ga):.3f}°")
        if st == "yok":
            print(f"   kayıt sırası (ilk 12): {sira[:12]}")
    return sonuc


# ---------------------------------------------------------------- 6-7. COLMAP
def colmap_hazirla(sec, adlar, bozuk=False):
    klasor = CALISMA / ("goruntu_bozuk" if bozuk else "goruntu")
    shutil.rmtree(klasor, ignore_errors=True)
    klasor.mkdir(parents=True)
    for i in sec:
        img = cv2.imread(str(TUM / adlar[i]))
        if not bozuk:
            img = cv2.undistort(img, K, DIST)          # yeni K = eski K
        cv2.imwrite(str(klasor / Path(adlar[i]).name), img)
    return klasor


def bolum_colmap(sec, adlar, gt):
    import pycolmap
    baslik("6. COLMAP (pycolmap) ile 50 karelik video")
    print(f"pycolmap {pycolmap.__version__}, COLMAP {pycolmap.COLMAP_version}, CUDA: {pycolmap.has_cuda}")
    pycolmap.set_random_seed(0)
    shutil.rmtree(CALISMA, ignore_errors=True)
    CALISMA.mkdir(parents=True)
    img = colmap_hazirla(sec, adlar)
    db = CALISMA / "database.db"
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "PINHOLE"
    ro.camera_params = "517.3,516.5,318.6,255.3"
    # tek iş parçacığı: image_id'ler ad sırasıyla verilir, RANSAC sırası sabit kalır; çıktı tekrar üretilir
    eo = pycolmap.FeatureExtractionOptions()
    eo.num_threads = 1
    mo = pycolmap.FeatureMatchingOptions()
    mo.num_threads = 1
    sure = {}
    t = time.perf_counter()
    pycolmap.extract_features(db, img, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro,
                              extraction_options=eo, device=pycolmap.Device.cpu)
    sure["öznitelik"] = time.perf_counter() - t
    shutil.copy(db, CALISMA / "database_tam.db")      # tam eşleme için aynı öznitelikler
    t = time.perf_counter()
    pycolmap.match_sequential(db, matching_options=mo, pairing_options=pycolmap.SequentialPairingOptions(overlap=10),
                              device=pycolmap.Device.cpu)
    sure["ardışık eşleme"] = time.perf_counter() - t

    con = sqlite3.connect(db)
    tablolar = [r[0] for r in con.execute("select name from sqlite_master where type='table' order by name")]
    print("veritabanı tabloları:", ", ".join(tablolar))
    for tb in ["cameras", "images", "keypoints", "descriptors", "matches", "two_view_geometries"]:
        print(f"  {tb}: {con.execute(f'select count(*) from {tb}').fetchone()[0]} satır")
    print("  cameras satırı:", con.execute("select camera_id, model, width, height from cameras").fetchone())
    kp = con.execute("select image_id, rows, cols from keypoints order by image_id limit 3").fetchall()
    print("  keypoints (image_id, rows, cols) ilk 3:", kp)
    ds = con.execute("select rows, cols, length(data) from descriptors limit 1").fetchone()
    print(f"  descriptors: {ds[0]} x {ds[1]} uint8, {ds[2]} bayt")
    pid = con.execute("select pair_id, rows from two_view_geometries order by pair_id limit 1").fetchone()
    print(f"  ilk çift pair_id = {pid[0]}: görüntü {pycolmap.pair_id_to_image_pair(pid[0])}, iç değer {pid[1]}")
    print(f"  pair_id formülü: 2147483647 * 1 + 2 = {2147483647 * 1 + 2}")
    adlar_cfg = {0: "UNDEFINED", 1: "DEGENERATE", 2: "CALIBRATED", 3: "UNCALIBRATED", 4: "PLANAR",
                 5: "PANORAMIC", 6: "PLANAR_OR_PANORAMIC", 7: "WATERMARK", 8: "MULTIPLE"}
    cfg = con.execute("select config, count(*), avg(rows) from two_view_geometries group by config").fetchall()
    print("  iki görüntü geometrisi türleri: " + ", ".join(f"{adlar_cfg[c]}: {n} çift (ort. {a:.0f} iç değer)"
                                                          for c, n, a in cfg))
    con.close()

    opt = pycolmap.IncrementalPipelineOptions()
    opt.ba_refine_focal_length = False
    opt.ba_refine_principal_point = False
    opt.ba_refine_extra_params = False
    opt.random_seed = 0
    opt.num_threads = 1
    m = opt.mapper
    print(f"mapper eşikleri: init_min_num_inliers={m.init_min_num_inliers}, init_min_tri_angle={m.init_min_tri_angle}°, "
          f"abs_pose_max_error={m.abs_pose_max_error} px, abs_pose_min_num_inliers={m.abs_pose_min_num_inliers}, "
          f"filter_max_reproj_error={m.filter_max_reproj_error} px, filter_min_tri_angle={m.filter_min_tri_angle}°, "
          f"ba_local_num_images={m.ba_local_num_images}, ba_global_frames_ratio={opt.ba_global_frames_ratio}")
    t = time.perf_counter()
    rec = pycolmap.incremental_mapping(db, img, CALISMA / "sparse", options=opt)
    sure["mapper"] = time.perf_counter() - t
    r = rec[0]
    print(f"\nartımlı mapper: {len(rec)} model; kayıtlı görüntü {r.num_reg_images()}/50, 3B nokta {r.num_points3D()}, "
          f"ortalama iz uzunluğu {r.compute_mean_track_length():.2f}, ortalama yeniden izdüşüm hatası "
          f"{r.compute_mean_reprojection_error():.3f} px, görüntü başına gözlem {r.compute_mean_observations_per_reg_image():.1f}")
    metin = CALISMA / "sparse_metin"
    metin.mkdir(exist_ok=True)
    r.write_text(metin)
    for ad in ["cameras.txt", "images.txt", "points3D.txt"]:
        satirlar = (metin / ad).read_text().splitlines()
        print(f"--- {ad} ({len(satirlar)} satır), ilk satırlar:")
        for s in satirlar[:6]:
            print("   ", s[:150])
    print("süreler (s): " + ", ".join(f"{k} {v:.1f}" for k, v in sure.items()))

    def gt_karsilastir(r, etiket):
        C, Cg = [], []
        for im in sorted(r.images.values(), key=lambda im: im.name):
            if not im.has_pose:
                continue
            C.append(im.projection_center())
            Cg.append(gt_poz(gt, float(Path(im.name).stem))[1])
        C, Cg = np.array(C), np.array(Cg)
        T = pycolmap.estimate_sim3d(C, Cg)
        Ch = np.array([T * c for c in C])
        e = np.linalg.norm(Ch - Cg, axis=1)
        print(f"{etiket}: Sim(3) hizalı kamera merkezi RMSE {1000*np.sqrt(np.mean(e**2)):.1f} mm, "
              f"en büyük {1000*e.max():.1f} mm, ölçek {float(T.scale() if callable(T.scale) else T.scale):.4f}")
        return Ch, Cg, e

    sonuc = {"artımlı": gt_karsilastir(r, "artımlı COLMAP")}
    noktalar = np.array([p.xyz for p in r.points3D.values()])
    hatalar = np.array([p.error for p in r.points3D.values()])
    izler = np.array([p.track.length() for p in r.points3D.values()])
    print(f"points3D hata alanı: medyan {np.median(hatalar):.3f} px, %95 {np.percentile(hatalar,95):.3f} px; "
          f"iz uzunluğu medyan {np.median(izler):.0f}, en büyük {izler.max()}")

    baslik("7. COLMAP: tam eşleme, küresel SfM (GLOMAP) ve bozulma tuzağı")
    db2 = CALISMA / "database_tam.db"
    t = time.perf_counter()
    pycolmap.match_exhaustive(db2, matching_options=mo, device=pycolmap.Device.cpu)
    s_tam = time.perf_counter() - t
    con = sqlite3.connect(db2)
    n_tam = con.execute("select count(*) from two_view_geometries where rows > 0").fetchone()[0]
    con.close()
    con = sqlite3.connect(db)
    n_ard = con.execute("select count(*) from two_view_geometries where rows > 0").fetchone()[0]
    con.close()
    print(f"ardışık eşleme: {sure['ardışık eşleme']:.1f} s, doğrulanmış çift {n_ard}; "
          f"tam eşleme (50·49/2 = 1225 çift): {s_tam:.1f} s, doğrulanmış çift {n_tam}")
    t = time.perf_counter()
    rec2 = pycolmap.incremental_mapping(db2, img, CALISMA / "sparse_tam", options=opt)
    s2 = time.perf_counter() - t
    r2 = rec2[0]
    print(f"tam eşlemeyle artımlı mapper: {s2:.1f} s, kayıtlı {r2.num_reg_images()}, nokta {r2.num_points3D()}, "
          f"iz uzunluğu {r2.compute_mean_track_length():.2f}, hata {r2.compute_mean_reprojection_error():.3f} px")
    sonuc["artımlı (tam eşleme)"] = gt_karsilastir(r2, "artımlı COLMAP, tam eşleme")

    go = pycolmap.GlobalPipelineOptions()
    go.random_seed = 0
    go.num_threads = 1
    go.mapper.bundle_adjustment.refine_focal_length = False
    go.mapper.bundle_adjustment.refine_extra_params = False
    go.mapper.global_positioning.use_gpu = False
    go.mapper.bundle_adjustment.ceres.use_gpu = False
    t = time.perf_counter()
    rec3 = pycolmap.global_mapping(db, img, CALISMA / "sparse_kuresel", options=go)
    s3 = time.perf_counter() - t
    r3 = rec3[0]
    print(f"küresel SfM (GLOMAP, ardışık eşleme): {s3:.1f} s, kayıtlı {r3.num_reg_images()}, nokta {r3.num_points3D()}, "
          f"iz uzunluğu {r3.compute_mean_track_length():.2f}, hata {r3.compute_mean_reprojection_error():.3f} px")
    sonuc["küresel (GLOMAP)"] = gt_karsilastir(r3, "küresel SfM")

    # tuzak: bozulmalı görüntü + FULL_OPENCV, k3 = 1,1633 > max_extra_param = 1
    imgb = colmap_hazirla(sec, adlar, bozuk=True)
    dbb = CALISMA / "database_bozuk.db"
    rob = pycolmap.ImageReaderOptions()
    rob.camera_model = "FULL_OPENCV"
    rob.camera_params = "517.3,516.5,318.6,255.3,0.2624,-0.9531,-0.0054,0.0026,1.1633,0,0,0"
    pycolmap.extract_features(dbb, imgb, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=rob,
                              extraction_options=eo, device=pycolmap.Device.cpu)
    pycolmap.match_sequential(dbb, matching_options=mo, device=pycolmap.Device.cpu)
    rb = pycolmap.incremental_mapping(dbb, imgb, CALISMA / "sparse_bozuk", options=opt)
    print(f"\nFULL_OPENCV, varsayılan max_extra_param = {opt.mapper.max_extra_param}: model sayısı {len(rb)}")
    opt.max_extra_param = 2.0
    opt.mapper.max_extra_param = 2.0
    opt.triangulation.max_extra_param = 2.0
    rb = pycolmap.incremental_mapping(dbb, imgb, CALISMA / "sparse_bozuk2", options=opt)
    print(f"max_extra_param = 2,0 ile: model sayısı {len(rb)}, kayıtlı {rb[0].num_reg_images()}, "
          f"nokta {rb[0].num_points3D()}, hata {rb[0].compute_mean_reprojection_error():.3f} px")
    return sonuc, noktalar


# ---------------------------------------------------------------- şekiller
def sekil_kare(keskin, sec):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(np.arange(len(keskin)), keskin, color="#999", lw=1, label="Laplace varyansı (200 kare)")
    ax.plot(sec, keskin[sec], "o", ms=4, color="#1f77b4", label="seçilen 50 kare (4'lü grupta en keskin)")
    ax.axhline(np.percentile(keskin, 20), ls="--", color="#d62728", lw=1, label="alt %20 eşiği")
    ax.set_xlabel("kare no")
    ax.set_ylabel("keskinlik")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    ax.set_title("Kare seçimi: bulanık kareler grupta elenir")
    fig.tight_layout()
    fig.savefig(CIKTI / "0023_kare_secimi.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("yazıldı: 0023_kare_secimi.png")


def sekil_kayma(sonuc):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    renk = {"yok": "#d62728", "yerel": "#ff7f0e", "yerel+kuresel": "#1f77b4"}
    ids, e1, Ch, Cg, e2, Ch2 = sonuc["yok"]
    o = np.argsort(ids)
    axs[0].plot(Cg[o, 0], Cg[o, 1], "k-", lw=2, label="yer gerçeği")
    for st, (ids, e1, Ch, Cg, e2, Ch2) in sonuc.items():
        o = np.argsort(ids)
        axs[0].plot(Ch[o, 0], Ch[o, 1], ".-", color=renk[st], ms=3, lw=1, label=f"BA: {st}")
        axs[1].plot(ids[o], 1000 * e1[o], ".-", color=renk[st], ms=3, label=f"BA: {st}")
    axs[0].set_aspect("equal")
    axs[0].set_xlabel("x (m)")
    axs[0].set_ylabel("y (m)")
    axs[0].set_title("Kamera merkezleri (ilk çiftle hizalı, üstten)")
    axs[0].legend(fontsize=8)
    axs[1].set_xlabel("seçilen kare no")
    axs[1].set_ylabel("konum hatası (mm)")
    axs[1].set_title("Birikimli kayma: hata kare no ile")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0023_kayma.png", dpi=110)
    plt.close(fig)
    print("yazıldı: 0023_kayma.png")


def sekil_colmap(sonuc, noktalar):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    renk = {"artımlı": "#1f77b4", "artımlı (tam eşleme)": "#2ca02c", "küresel (GLOMAP)": "#ff7f0e"}
    Ch, Cg, e = sonuc["artımlı"]
    axs[0].plot(Cg[:, 0], Cg[:, 1], "k-", lw=2, label="yer gerçeği")
    for k, (Ch, Cg, e) in sonuc.items():
        axs[0].plot(Ch[:, 0], Ch[:, 1], ".", color=renk[k], ms=4, label=f"{k}: RMSE {1000*np.sqrt(np.mean(e**2)):.1f} mm")
    axs[0].set_aspect("equal")
    axs[0].set_xlabel("x (m)")
    axs[0].set_ylabel("y (m)")
    axs[0].set_title("COLMAP kamera merkezleri (Sim(3) hizalı)")
    axs[0].legend(fontsize=8)
    z = noktalar[:, 2]
    k = (z > np.percentile(z, 2)) & (z < np.percentile(z, 98))
    axs[1].scatter(noktalar[k, 0], noktalar[k, 2], s=0.5, c=noktalar[k, 1], cmap="viridis")
    axs[1].set_xlabel("x (COLMAP birimi)")
    axs[1].set_ylabel("z (COLMAP birimi)")
    axs[1].set_title(f"Seyrek nokta bulutu, üstten ({k.sum()} nokta)")
    axs[1].set_aspect("equal")
    fig.tight_layout()
    fig.savefig(CIKTI / "0023_colmap.png", dpi=110)
    plt.close(fig)
    print("yazıldı: 0023_colmap.png")


def main():
    if not (TUM / "rgb.txt").exists():
        print("Veri yok. İndir: https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz "
              f"ve {TUM.parent} altına aç.")
        sys.exit(1)
    T0 = time.perf_counter()
    elle_ornek()
    bolum_epnp()
    adlar, gt = tum_oku()
    sec, keskin = kare_sec(adlar)
    sekil_kare(keskin, sec)
    G, E, ilk, Rt = artimli_sfm(sec, adlar, gt)
    sonuc = bolum_kayma(G, E, ilk, Rt, sec, adlar, gt)
    sekil_kayma(sonuc)
    if "--colmapsiz" not in sys.argv:
        sc, nok = bolum_colmap(sec, adlar, gt)
        sekil_colmap(sc, nok)
    print(f"\ntoplam süre: {time.perf_counter()-T0:.0f} s")


if __name__ == "__main__":
    main()
```

Çıktı (son çalıştırma, birebir):

```

======================================================================
1. Elle örnek
======================================================================
-- 1a. P3P: kosinüs yasası (SZ (6.36)-(6.40))
birim yönler x̂_i:
 [[0.     0.     1.    ]
 [0.4472 0.     0.8944]
 [0.     0.4472 0.8944]]
d_i (gerçek): [2.     4.4721 4.4721]
  (1,2): c_ij = 0.8944  d_ij^2 = 8.0  f_ij = 3.55e-15
  (1,3): c_ij = 0.8944  d_ij^2 = 8.0  f_ij = 3.55e-15
  (2,3): c_ij = 0.8000  d_ij^2 = 8.0  f_ij = 7.11e-15
cv2.solveP3P çözüm sayısı: 2
  çözüm 0: dönme açısı = 109.471°, t = [-1.3333 -1.3333  6.6667], derinlikler = [6. 4. 4.]
  çözüm 1: dönme açısı = 0.000°, t = [-0. -0.  0.], derinlikler = [2. 4. 4.]
cv2.solveP3P (AP3P) çözüm sayısı: 2
  4. nokta (1, 1, 3) çözüm 0 ile: izdüşüm [0.0769 0.0769]  (ölçülen [0.3333 0.3333])
  4. nokta (1, 1, 3) çözüm 1 ile: izdüşüm [0.3333 0.3333]  (ölçülen [0.3333 0.3333])

-- 1b. Başlangıç çifti: N_H/N_E oranı (COLMAP §4.1, eşik 0,8)
  N_E = 420, N_H = 380: oran = 0.905 -> RED (düzlem/dönme)
  N_E = 400, N_H = 200: oran = 0.500 -> kabul

-- 1c. Üçgenleme açısı, COLMAP (3)
  a = [-0.1  0.  -1. ], b = [ 0.1  0.  -1. ], a·b = 0.9900, |a||b| = 1.0100, cos α = 0.9802, α = 11.42°

-- 1d. Derinlik ve yeniden izdüşüm hatası, COLMAP (4)-(5)
  derinlik d = 2.0, izdüşüm = [0.05 0.1 ], ölçüm = [0.052 0.099], e = 0.002236 (normalleştirilmiş), f = 500 ile 1.118 px

-- 1e. RANSAC yineleme sayısı N = ln(1-p)/ln(1-w^s), p = 0,99, w = 0,5
  s = 3 (P3P): N = 35
  s = 4 (P3P + 1 ayırt edici): N = 72
  s = 5 (beş nokta E): N = 146
  s = 6 (DLT PnP): N = 293
  s = 8 (sekiz nokta F): N = 1177

-- 1f. Sonraki en iyi görüntü puanı (COLMAP §4.2), N_L = 2, G_l = 2^l, w_l = G_l^2
    düzey 1: G = 2, dolu hücre = 1, katkı = 1 x 4 = 4
    düzey 2: G = 4, dolu hücre = 3, katkı = 3 x 16 = 48
  toplu: puan = 52
    düzey 1: G = 2, dolu hücre = 4, katkı = 4 x 4 = 16
    düzey 2: G = 4, dolu hücre = 4, katkı = 4 x 16 = 64
  dağınık: puan = 80

-- 1g. Kayma: her adımda %1 ölçek hatası, 49 adım
  1,01^49 = 1.6283

-- 1h. Dönme ortalaması (chordal, spektral): 3 kamera
  G özdeğerleri: [0. 0. 0. 0. 0. 0. 3. 3. 3.]
  kurtarılan R_i Q ile gerçeğin farkı, Frobenius normu: 3.84e-16, 8.70e-16, 7.02e-16

-- 1i. Öteleme ortalaması (doğrusal, izdüşüm kısıtı): 4 kamera, 6 çift
  çift (1,2): R_j^T t̂_ij · (c_i - c_j)/|.| = 1.0000; R_i^T t̂_ij ile = 0.8660
  A boyutu (18, 12) (c_1 atılınca (18, 9)); en küçük iki tekil değer: [0.7619 0.    ]
  kurtarılan merkezler (|c_2 - c_1| = 1 ölçeğinde):
 [[ 0.   0.   0. ]
 [ 1.   0.  -0. ]
 [ 1.   1.   0. ]
 [ 0.   1.   0.5]]
  gerçekle en büyük fark: 2.22e-16

======================================================================
2. EPnP (NumPy) ve OpenCV
======================================================================
60 nokta, derinlik aralığı 3.03-5.09 m, K = TUM fr1
M boyutu (120, 12); en küçük üç tekil değer: [998.0382 772.0832   0.    ]
gürültüsüz NumPy EPnP: dönme hatası 0.00e+00°, öteleme hatası 1.07e-15 m -> eşik 1e-6: GEÇTİ
 σ (px)  NumPy dönme°  NumPy öt. mm  cv2 EPnP°  cv2 öt. mm  cv2+LM°  cv2+LM mm
    0.5         0.149           1.9      0.072         1.8    0.070        1.4
    1.0         0.271           3.9      0.139         3.7    0.124        2.9
    2.0         0.480           7.5      0.262         7.9    0.250        5.6
    4.0         1.050          16.8      0.562        14.1    0.526       13.0
(200 deneme medyanı)

%30 aykırı değer (18/60), σ = 1 px:
  solvePnP (EPnP, RANSAC yok): dönme hatası 35.67°, öteleme hatası 931 mm
  solvePnPRansac (AP3P örnek, EPnP son): iç değer 41, bunların 41'i gerçek iç değer; dönme hatası 0.226°, öteleme hatası 12.6 mm

======================================================================
3. Video kare seçimi (ilk 200 kare -> 50)
======================================================================
Laplace varyansı: en küçük 107.0, medyan 273.4, en büyük 690.7
alt %20 eşiği 195.3: 40 kare bulanık sayılır; seçilenlerden 1 tanesi bu eşiğin altında
seçilen 50 karenin ortalama keskinliği 378.2, her 4. kare kuralının 299.9
seçilen kare sırası (ilk 10): [0, 5, 11, 14, 16, 22, 27, 29, 35, 37]
yazıldı: 0023_kare_secimi.png

======================================================================
4. Küçük artımlı SfM: başlangıç çifti, üçüncü görüntü PnP, üçgenleme
======================================================================
SIFT (2000/kare) 50 kare: 2.7 s; ardışık eşleme (pencere 10 + i+16, i+32) 478 doğrulanmış çift: 15.3 s
örtüşme oranı (E iç değeri / öznitelik): komşu karelerde medyan 0.434 (en küçük 0.205); 10 kare arayla medyan 0.191 (36 çift)
aralık k için medyan örtüşme oranı: 1: 0.434, 2: 0.348, 3: 0.314, 4: 0.260, 5: 0.240, 6: 0.216, 7: 0.198, 8: 0.171, 9: 0.165, 10: 0.161
örtüşmeyle kare aralığı seçimi (oran ≥ 0,25 olan en uzak kare, pencere 10): 11 anahtar kare; aralıklar [4, 10, 10, 10, 9, 1, 1, 2, 1, 1]; videoda ortalama aralık 19.9 kare

Başlangıç çifti adayları (bütün doğrulanmış çiftler; N_E'ye göre ilk 5 ve açıya göre ilk 5):
    çift   N_E   N_H  N_H/N_E medyan açı°  karar
  8-9     1094  1024    0.936        0.11  red
 25-26    1037   944    0.910        0.31  red
  3-4     1036   937    0.904        0.48  red
 40-42    1027   924    0.900        0.44  red
 16-17    1025   934    0.911        0.34  red
 19-27      56    21    0.375       17.63  red
 37-47     128    64    0.500       13.07  uygun
 41-49      85    34    0.400       11.86  red
 16-48      65    27    0.415       11.39  red
 38-47      85    44    0.518       11.34  red
uygun aday sayısı 8 / 478 (koşul: N_E ≥ 100, N_H/N_E < 0,8, medyan açı ≥ 8°)
seçilen çift: 33-36 (N_E = 358, oran 0.659, açı 8.30°); ölçüt: uygunlar içinde en büyük N_E
ilk üçgenleme: aday 358, kiralite ile atılan 0, hata > 4 px 0, açı < 1,5° 0, kalan 358; medyan açı 8.30°
göreli poz yer gerçeğiyle: dönme farkı 6.747°, öteleme yönü farkı 23.39°, gerçek taban çizgisi 192.5 mm
iki görüntülü demet ayarı: 716 gözlem, süzülen 0; ortalama yeniden izdüşüm 0.230 px

Sonraki en iyi görüntü (N_L = 6 piramit puanı), ilk 4 aday: kare 4: puan 1141648 (260 görünür nokta), kare 26: puan 1136128 (258 görünür nokta), kare 35: puan 1124656 (263 görünür nokta), kare 34: puan 1114928 (248 görünür nokta)
üçüncü görüntü 4: 2B-3B eşleşme 274, RANSAC iç değer 269, ortalama yeniden izdüşüm 0.783 px
  dönme (kamera 4 <- kamera 33) yer gerçeğiyle farkı 4.520°
  yeni üçgenlenen nokta 558; toplam nokta 916, gözlem 2101

======================================================================
5. Artımlı SfM'in tamamı: demet ayarı sıklığı ve kayma
======================================================================
      strateji  kayıtlı  nokta yeniden izd. px küresel BA  süre s   BA s ATE ilk çift mm son kare mm ATE Sim3 mm
           yok       50  10555           1.000          0     3.3    0.0           166.0       341.0        31.1
   ilk çiftin (33-36) göreli dönmesi, yer gerçeğiyle fark: 6.747°
   kayıt sırası (ilk 12): [4, 35, 26, 25, 3, 34, 27, 28, 37, 12, 11, 5]
         yerel       50   7817           0.519          0    21.5   18.2            12.0        13.0         8.1
   ilk çiftin (33-36) göreli dönmesi, yer gerçeğiyle fark: 0.938°
 yerel+kuresel       50   7572           0.489         22   176.0  110.0            11.6         2.9         7.0
   ilk çiftin (33-36) göreli dönmesi, yer gerçeğiyle fark: 0.575°
yazıldı: 0023_kayma.png

======================================================================
6. COLMAP (pycolmap) ile 50 karelik video
======================================================================
pycolmap 4.2.1, COLMAP COLMAP 4.2.1, CUDA: False
veritabanı tabloları: cameras, descriptors, frame_data, frames, images, keypoints, matches, pose_priors, rig_sensors, rigs, sqlite_sequence, two_view_geometries
  cameras: 1 satır
  images: 50 satır
  keypoints: 50 satır
  descriptors: 50 satır
  matches: 237 satır
  two_view_geometries: 237 satır
  cameras satırı: (1, 1, 640, 480)
  keypoints (image_id, rows, cols) ilk 3: [(1, 2803, 6), (2, 2951, 6), (3, 2720, 6)]
  descriptors: 2803 x 128 uint8, 358784 bayt
  ilk çift pair_id = 2147483649: görüntü (1, 2), iç değer 1273
  pair_id formülü: 2147483647 * 1 + 2 = 2147483649
  iki görüntü geometrisi türleri: CALIBRATED: 20 çift (ort. 222 iç değer), UNCALIBRATED: 2 çift (ort. 20 iç değer), PLANAR_OR_PANORAMIC: 215 çift (ort. 760 iç değer)
mapper eşikleri: init_min_num_inliers=100, init_min_tri_angle=16.0°, abs_pose_max_error=12.0 px, abs_pose_min_num_inliers=30, filter_max_reproj_error=4.0 px, filter_min_tri_angle=1.5°, ba_local_num_images=6, ba_global_frames_ratio=1.1

artımlı mapper: 1 model; kayıtlı görüntü 50/50, 3B nokta 6044, ortalama iz uzunluğu 12.56, ortalama yeniden izdüşüm hatası 0.643 px, görüntü başına gözlem 1518.1
--- cameras.txt (4 satır), ilk satırlar:
    # Camera list with one line of data per camera:
    #   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]
    # Number of cameras: 1
    1 PINHOLE 640 480 517.29999999999995 516.5 318.60000000000002 255.30000000000001
--- images.txt (104 satır), ilk satırlar:
    # Image list with two lines of data per image:
    #   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
    #   POINTS2D[] as (X, Y, POINT3D_ID)
    # Number of images: 50, mean observations per image: 1518.0599999999999
    13 0.99795150547559408 0.0588845375669532 0.021822829873693331 0.012213437305916272 0.097925830967199354 -0.24548328797004396 -2.5955767855344152 1 13
    117.98988342285156 11.404289245605469 -1 324.66305541992188 13.179751396179199 -1 43.220710754394531 17.005041122436523 -1 41.397468566894531 19.97161
--- points3D.txt (6047 satır), ilk satırlar:
    # 3D point list with one line of data per point:
    #   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)
    # Number of points: 6044, mean track length: 12.558405029781602
    1 -3.6181328488906797 -6.7234652584085888 38.167875036456813 243 226 213 0.5924033145098786 21 518 13 18 5 41 4 919 36 902 37 1354 12 762 6 959 7 15 8
    2 -2.2625690565004617 -5.2867723342208484 35.286460657727744 43 36 81 0.66303458971568408 21 540 13 46 37 43 36 921 4 67 9 34 7 50 14 36 3 34 11 580 3
    4 -17.666052840476414 -5.2490062251128196 37.278510474682029 194 139 157 0.64221807353917304 21 534 13 54 5 64 37 724 4 931 36 39 12 786 7 47 8 1033 9
süreler (s): öznitelik 15.5, ardışık eşleme 36.6, mapper 32.9
artımlı COLMAP: Sim(3) hizalı kamera merkezi RMSE 6.7 mm, en büyük 16.4 mm, ölçek 0.0440
points3D hata alanı: medyan 0.514 px, %95 1.590 px; iz uzunluğu medyan 6, en büyük 76

======================================================================
7. COLMAP: tam eşleme, küresel SfM (GLOMAP) ve bozulma tuzağı
======================================================================
ardışık eşleme: 36.6 s, doğrulanmış çift 237; tam eşleme (50·49/2 = 1225 çift): 140.9 s, doğrulanmış çift 1219
tam eşlemeyle artımlı mapper: 55.7 s, kayıtlı 50, nokta 7322, iz uzunluğu 13.65, hata 0.763 px
artımlı COLMAP, tam eşleme: Sim(3) hizalı kamera merkezi RMSE 6.9 mm, en büyük 15.9 mm, ölçek 0.0442
küresel SfM (GLOMAP, ardışık eşleme): 48.3 s, kayıtlı 50, nokta 5918, iz uzunluğu 12.74, hata 0.635 px
küresel SfM: Sim(3) hizalı kamera merkezi RMSE 6.7 mm, en büyük 16.6 mm, ölçek 0.0442

FULL_OPENCV, varsayılan max_extra_param = 1.0: model sayısı 0
max_extra_param = 2,0 ile: model sayısı 1, kayıtlı 50, nokta 6048, hata 0.654 px
yazıldı: 0023_colmap.png

toplam süre: 644 s
```

Çıktının bölüm bölüm okunuşu:

- **1. bölüm:** elle örneğin bütün ara sonuçları. P3P iki çözüm verdi; dördüncü nokta gerçeğini seçti. Dönme ortalamasında özdeğerler (0 ×6, 3 ×3). Öteleme ortalamasında (1i) *A*'nın en küçük tekil değeri 0, merkezler 2,2×10⁻¹⁶ farkla kurtarıldı; *R*ⱼᵀ yerine *R*ᵢᵀ ile dönen yön 30° sapar (kosinüs 0,8660).
- **2. bölüm:** gürültüsüz veride NumPy EPnP'nin dönme hatası 0°, öteleme hatası 1,07×10⁻¹⁵ m; eşik 10⁻⁶: GEÇTİ. *M*'nin en küçük tekil değeri 0, bir sonraki 772: boş uzay tek boyutlu. Gürültüde bizim tek boşluklu EPnP'miz OpenCV'nin EPnP'sinden yaklaşık iki kat kötü dönme verir; OpenCV 1-3 boyutlu boş uzayı dener ve Gauss-Newton ile iyileştirir. LM iyileştirmesi bir adım daha kazandırır. %30 aykırı değerde RANSAC'sız EPnP 35,67° hata verdi; `solvePnPRansac` 41 iç değer buldu, hepsi gerçek iç değer, hata 0,226°.
- **3. bölüm:** Laplace varyansı 107-691 arası. Seçilen 50 karenin yalnız biri alt %20 eşiğinin altında; ortalama keskinlik her 4. kare kuralından %26 yüksek (378,2 / 299,9). Şekil 3.
- **4. bölüm:** küçük artımlı SfM (aşağıda ayrıntılı).
- **5. bölüm:** demet ayarı sıklığı ve kayma (aşağıda, Şekil 4).
- **6-7. bölüm:** COLMAP (aşağıda, Şekil 5).

![200 karede Laplace varyansı, seçilen 50 kare ve alt yüzde 20 eşiği](gorsel/k3-sek-03.png)

*Şekil 3. Kodun 3. bölümü. Gri: ilk 200 karenin keskinliği (Laplace varyansı). Kamera hareket ettikçe bulanık kareler (çukurlar) gelir. Mavi noktalar her 4'lü gruptan seçilen en keskin kare. Kırmızı kesikli çizgi alt %20 eşiği; seçilenlerden yalnız biri altında kalır.*

#### Küçük artımlı SfM: iki görüntüden üçüncüye

![Türetme kartı: Küçük artımlı SfM: iki görüntüden üçüncüye](gorsel/k3-tur-16.png)

*Türetme kartı: Küçük artımlı SfM: iki görüntüden üçüncüye (adımlar numaralı).*

#### Demet ayarı sıklığı ve birikimli kayma

Aynı başlangıçla 50 karenin hepsi üç stratejiyle kaydedilir. "ATE ilk çift": her kamera merkezi, ilk çiftin yer gerçeği pozu ve taban çizgisi uzunluğuyla dünya çerçevesine taşınır; sonra hata ölçülür. Bu hizalama sonradan düzeltme yapmaz: kaymayı olduğu gibi gösterir. "ATE Sim3": bütün merkezlerle en iyi benzerlik dönüşümü (Konu 4), COLMAP ile karşılaştırma için.

- **BA yok:** 3 s, yeniden izdüşüm 1,000 px, ilk çift hizalı RMSE 166,0 mm. Hata büyük ve düzensizdir (Şekil 4 sağ). Kamera *x* boyunca gidip geldiği için hata kare numarasına değil konuma bağlıdır: ilk çifte (33-36) yakın konumdaki kareler (6-10, 29-33) birkaç mm, uzak konumdakiler (kare 21: yaklaşık 285 mm) çok kayar. En büyük hata 341 mm (kare 49; tabloda "son kare" sütunu en büyük kare numarasıdır, son kaydedilen kare değildir).
- **Yerel BA:** RMSE 12,0 mm, kare 49'da 13,0 mm. İlk çiftin göreli dönme hatası 6,75°'den 0,94°'ye iner: yeni görüntüler ilk çiftin hatasını da düzeltir.
- **Yerel + küresel BA:** 22 küresel BA, toplam 176 s (110 s BA). RMSE 11,6 mm, kare 49'da 2,9 mm; Sim3 hizalı 7,0 mm; ilk çiftin dönme hatası 0,58°. Küresel BA burada az kazandırır: 50 karelik kısa ve yoğun bağlı video. Uzun videoda fark büyür.
- Kayıt sırası kare 4, 35, 26, 25, 3, ...: puan, karelerin zaman sırasını izlemez; zincir kare numarasıyla değil, görüş örtüşmesiyle büyür. Bu yüzden kare 49 zincirin son halkası değildir.

![Üç demet ayarı stratejisinde kamera merkezleri ve kare numarasına göre konum hatası](gorsel/k3-sek-04.png)

*Şekil 4. Kodun 5. bölümü. Solda: üstten kamera merkezleri, ilk çiftle hizalı; siyah yer gerçeği. Kamera önce *x* boyunca gidip gelir, sonra *y* boyunca yükselir. Kırmızı (BA yok) yörünge hem kayar hem büzülür. Sağda: kare numarasına göre konum hatası. BA'sız hata düzensizdir: ilk çifte konumca yakın karelerde (6-10, 29-33) küçük, uzak karelerde büyük (kare 21'de yaklaşık 285 mm, kare 49'da 341 mm). Yerel BA ile 30 mm'nin altında kalır.*

#### COLMAP ile 50 karelik video

![Türetme kartı: COLMAP ile 50 karelik video](gorsel/k3-tur-17.png)

*Türetme kartı: COLMAP ile 50 karelik video (adımlar numaralı).*

![COLMAP artımlı, tam eşlemeli ve küresel kamera merkezleri yer gerçeğiyle; seyrek nokta bulutu üstten](gorsel/k3-sek-05.png)

*Şekil 5. Kodun 6-7. bölümü. Solda: üç COLMAP çalıştırmasının kamera merkezleri, Sim(3) ile yer gerçeğine (siyah çizgi, zaman sırasıyla) hizalı; üçü üst üste biner. Sağda: artımlı modelin seyrek nokta bulutu üstten (*x*-*z*, COLMAP birimi), renk yükseklik. Önde masa, arkada duvar ve dolaplar.*

### Sık yapılan hatalar

**Hata 1: Büyük bozulma katsayısını COLMAP'e sabit vermek.** Belirti: mapper "Discarding reconstruction due to bad initial pair" yazar, koşulları gevşetir, yine de model çıkmaz (kodda FULL\_OPENCV ile 0 model); deneme çalıştırmasında küresel mapper da "no 3D points" ile durdu. Neden: TUM fr1'de *k*₃ = 1,1633; COLMAP `max_extra_param = 1.0`'dan büyük ek parametreli kamerayı "sahte" (bogus) sayar ve kaydı reddeder. Düzeltme: görüntüleri önce `cv2.undistort` ile düzelt ve `PINHOLE` ver; ya da `max_extra_param`'ı (pipeline, mapper ve triangulation seçeneklerinde) büyüt. Kodda 2,0 ile 50/50 kayıt, 6048 nokta, 0,654 px. COLMAP günlüğü (`.denetim/0023_colmap_log.txt`) başarısız çalıştırmada "Relaxing the initialization constraints" satırını 4 kez yazdı.

**Hata 2: En çok iç değerli çifti başlangıç seçmek.** Belirti: model çok yassı ya da eğik çıkar, sonraki kayıtlar başarısız olur. Neden: komşu karelerde `N_E` en büyüktür ama paralaks yoktur: kodda 8-9 çiftinde 1094 iç değer, 0,11° medyan açı, `N_H/N_E = 0,936`. Düzeltme: `N_H/N_E < 0,8` ve yeterli açıyı (COLMAP 16°) birlikte iste. `N_H` ve `N_E`'yi aynı eşikle say; kodda ilk sürüm *H* için 4 px, *E* için 1 px kullanınca oran hep 1'in üstünde çıktı.

**Hata 3: Küçük yeniden izdüşüm hatasını doğru poz sanmak.** Belirti: iki görüntülü BA hatası 0,23 px, ama yer gerçeğiyle dönme farkı 6,75°, öteleme yönü 23,4°. Neden: küçük taban çizgisi ve dar görüş alanında dönme ile öteleme birbirinin yerine geçer (SZ §7.4.3). Düzeltme: başlangıçta yeterli açı iste; yeni görüntüler ve BA ile çiftin hatası düzelir (kodda yerel BA ile 0,94°, küresel BA ile 0,58°). Doğruluğu yer gerçeği, bilinen uzunluk ya da ikinci bir sensörle ölç.

**Hata 4: Demet ayarını yalnız sonda yapmak.** Belirti: uzun videoda son kareler metrelerce kayar, bazı görüntüler PnP'de başarısız olur. Neden: her PnP önceki hatayı miras alır (rastgele yürüyüş, ölçek çarpımı). Kodda BA'sız hatta kamera merkezi RMSE 166 mm, en büyük hata 341 mm (kare 49). Düzeltme: her kayıttan sonra yerel BA, model %10 büyüyünce küresel BA (COLMAP §4.4).

**Hata 5: images.txt'deki TX, TY, TZ'yi kamera konumu sanmak.** Belirti: yörünge garip biçimde döner ve kayar; yer gerçeğiyle hizalanmaz. Neden: dosyadaki (*q*, *t*) dünya→kamera dönüşümüdür. Düzeltme: merkez *C* = −*R*ᵀ*t* (pycolmap'te `image.projection_center()`). TUM `groundtruth.txt` ise tersidir: kamera→dünya, yani doğrudan merkezdir.

**Hata 6: TUM kuaterniyonunu birim varsaymak.** Belirti: dönme farkı 0,000° gibi imkânsız değerler, `arccos`'a 1'den büyük sayı. Neden: dosyada 4 basamak var; ‖*q*‖ 1'den biraz farklı, matris tam dik değil (bir denemede det = 1,0004). Düzeltme: *q*/‖*q*‖ ile birim yap.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir çiftte `N_E = 950`, `N_H = 930` (aynı eşik). Bu çift başlangıç için neden uygun değildir?

a) İç değer sayısı 100'den az

b) Homografi neredeyse bütün eşleşmeleri açıklıyor: kamera yalnız dönüyor ya da sahne düz; *E* ve üçgenleme kararsız

c) Esas matrisin iki tekil değeri eşit değil

d) Oran 1'e yakınsa kameralar çok uzaktır

**Soru 2.** P3P neden en çok dört çözüm verir ve pratikte nasıl tek çözüme inilir?

a) Üç nokta altı denklem verir; fazlası ortalanır

b) Dönme matrisinin dört serbestliği vardır

c) SVD dört tekil vektör döndürür; en küçüğü seçilir

d) Kosinüs yasası denklemlerinden değişken elenince dördüncü derece polinom çıkar; dördüncü bir nokta adaylardan ölçüme uyanı seçer

**Soru 3.** EPnP'de bilinmeyen sayısı neden *n*'den bağımsız olarak 12'dir?

a) Her nokta dört denetim noktasının sabit ağırlıklı toplamıdır; ağırlıklar rijit dönüşümde değişmez, yalnız denetim noktalarının kamera koordinatları bilinmez

b) *P* matrisinin 12 elemanı çözülür

c) Dört nokta yeterlidir, öteki noktalar atılır

d) *K* 12 parametrelidir

**Soru 4.** Küresel demet ayarı model her %10 büyüdüğünde çalışıyor; tek BA'nın maliyeti model boyuyla doğrusal. Toplam maliyet son boy *N* ile nasıl büyür?

a) *N*²

b) *N* log *N*

c) *N*: toplam en çok *N*·*r*/(*r* − 1) = 11*N*

d) *N*⁴

**Soru 5.** COLMAP `images.txt`'de bir satır `QW QX QY QZ TX TY TZ` içerir. Kamera merkezi nedir?

a) `(T_X, T_Y, T_Z)`

b) −*R*ᵀ*t*, *R* kuaterniyondan, `t = (T_X, T_Y, T_Z)`

c) *R* *t*

d) −*t*

### Kendin yap

1. **P3P'nin öteki dalı.** Elle örnekte *u* ≠ *v* dalını incele. Birinci ve ikinci Grunert denkleminden 1 + *u*² − 2*uc*₁₂ = 1 + *v*² − 2*vc*₁₃ çıkar (*d*₁₂² = *d*₁₃²). *c*₁₂ = *c*₁₃ iken bu, *u* = *v* ya da *u* + *v* = 2*c*₁₂ demektir. İkinci durumda gerçek çözüm var mı? **Cevap:**  (*u* − *v*)(*u* + *v* − 2*c*₁₂) = 0. *u* + *v* = 1,7889. Üçüncü denklemi birinciye eşitle: 1 + *u*² − 1,7889*u* = *u*² + *v*² − 1,6*uv*. *v* = 1,7889 − *u* koy: sağ taraf *u*² + (1,7889 − *u*)² − 1,6*u*(1,7889 − *u*) = 3,6*u*² − 6,4400*u* + 3,2. Eşitlik: 2,6*u*² − 4,6511*u* + 2,2 = 0. Ayırtaç `4,6511² − 4·2,6·2,2 = 21,633 − 22,88 = −1,247 < 0`: gerçek kök yok. Dört kökten ikisi gerçek (*u* = *v* dalı), ikisi karmaşık. `cv2.solveP3P`'nin 2 çözüm döndürmesi bununla tutarlıdır.
2. **Ardışık eşleme bütçesi.** 30 FPS, 10 dakikalık video. Her 6. kare seçilir. Örtüşme *o* = 10, doğrusal pencere (`quadratic_overlap = False`). Kaç çift eşlenir? Tam eşleme kaç çifttir? Bir çift 25 ms sürerse süreler nedir? **Cevap:**  Kare: 30·600/6 = 3000. Ardışık: yaklaşık 3000·10 = 30 000 çift (sondaki eksik komşular ihmal), 750 s = 12,5 dakika. Tam: 3000·2999/2 = 4 498 500 çift, 112 463 s ≈ 31,2 saat. Döngü varsa ardışık eşlemeye `loop_detection` ekle; kelime ağacı her kareye birkaç uzak aday getirir.
3. **Başlangıç açısını değiştir.** Kodda `MIN_ACI_ILK`'yı 4'e indir ve 4. ve 5. bölümleri yeniden çalıştır. Hangi çift seçilir? İlk çiftin göreli poz hatası ve son ATE nasıl değişir? Neden? **Cevap:**  Daha çok çift uygun olur (bir önceki denemede 167/478); en çok iç değerli olan seçilir, ama açısı 4-8° arasıdır. Bu makinedeki bir denemede 6-12 çifti (`N_E = 783`, 6,16°) seçildi; iki görüntülü öteleme yönü hatası 34,7° oldu ve BA'sız ATE büyüdü. Açı küçüldükçe derinlik hatası 1/sin(*θ*/2) ile büyür ve dönme-öteleme karışması artar; yerel BA bunu büyük ölçüde düzeltir. Sayıları kendi çalıştırmandan yaz.

**Yazı fikri.** Başlık: "50 karede SfM: kendi hattım ve COLMAP aynı videoda". Üç şekil: (1) artımlı SfM hattı (Şekil 1), (2) başlangıç çifti tablosu: en çok iç değerli çift neden en kötü başlangıçtır, (3) demet ayarı sıklığına göre kayma (Şekil 4) ve COLMAP karşılaştırması (Şekil 5).

## Konu 4: Görsel SLAM ve ORB-SLAM3

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0016](0016-esas-matris-ve-goreli-poz.html)): Tek kamerayla iki kareden *E* kestirip (*R*, *t*) çıkardın. ‖*t*‖ neden bulunamaz?

**Soru 2.** Soru 2 ([Ders 0023](0023-sfm-ve-colmap.html)): Artımlı SfM'de yeni bir görüntü haritaya nasıl eklenir? Hata neden birikir?

**Soru 3.** Soru 3 ([Ders 0022](0022-demet-ayari.html)): Tek kameralı demet ayarında kaç ayar serbestliği (gauge freedom) vardır? Nasıl sabitlenir?

### Neden gerekli

Bir robot, dron ya da artırılmış gerçeklik gözlüğü her an "neredeyim?" sorusunu cevaplamalıdır. Aynı anda çevrenin haritasını da kurmalıdır. Bu iki işin birlikte yapılmasına eş zamanlı konum belirleme ve haritalama (Simultaneous Localization and Mapping, SLAM) denir. Kamera ucuz, hafif ve zengin bilgi verir. Bu yüzden görsel SLAM (visual SLAM) yaygındır.

- **SfM yetmez.** COLMAP (Ders 0023) bütün görüntüleri önceden ister ve dakikalarca çalışır. Robot ise her kareye 30 ms içinde cevap ister. Sonraki kareleri bilmez.
- **Görsel odometri (VO) kayar.** Ardışık kareleri zincirlemek her adımın hatasını toplar. Kod 3. bölümde 800 adımda mutlak hata 13 cm'ye çıkar; adım başına hata ise hep 3,5 mm'dir.
- **Tek kamera ölçeği unutur.** Ölçek videonun ortasında bile değişir. TUM verisinde kendi VO'muzun ölçeği son 40 karede %75 değişir (kod 7. bölüm). Sim(3) ile döngü kapatma bu kaymayı düzeltir; SE(3) düzeltemez (kod 4. bölüm).
- **Ölçmeden karşılaştırılmaz.** İki SLAM sistemini karşılaştırmak için ortak bir ölçü gerekir: mutlak yörünge hatası (ATE) ve göreli poz hatası (RPE). İkisi de önce bir hizalama ister: Umeyama. Ders 0025'teki proje bu ölçümleri kullanır.

Bu derste kamera videosu yerine TUM RGB-D veri kümesinin `freiburg1_xyz` dizisi kullanılır: elde tutulan bir Kinect, masa üstünde x, y ve z yönlerinde gidip geliyor; hareket yakalama sisteminden gelen yer gerçeği (ground truth) yörüngesi var. ORB-SLAM3'ün Windows için derlenmiş paketi yoktur; **bu makinede çalıştırılmadı**. Linux adımları derste yazılır. Ölçümler OpenCV ile kurduğumuz küçük bir görsel odometride yapılır. Aynı değerlendirme betiği ORB-SLAM3'ün çıktı dosyasını da okur.

### Sezgi

Karanlık bir evde el fenerle yürüdüğünü düşün. Her adımda önündeki birkaç eşyaya bakarak ne kadar ilerlediğini tahmin edersin. Bu görsel odometridir. Küçük hatalar birikir: on odadan sonra kendini mutfakta sanırken salonda olabilirsin. Sonra bir tablo görürsün: "Bunu daha önce gördüm!" Bu yer tanımadır. O tabloya göre konumunu düzeltirsin ve düzeltmeyi geçtiğin bütün yola yayarsın. Bu döngü kapatmadır. Tek gözle yürüyorsan bir şey daha olur: adımlarının boyunu da yavaş yavaş yanlış tahmin edersin. Tablo yalnız yeri değil, adım boyunu da düzeltmelidir. Bu, Sim(3)'tür.

ORB-SLAM3 bu işleri ayrı iş parçacıklarına (thread) böler (Şekil 1). İzleme her kareyi işler ve hızlı olmalıdır. Yerel haritalama yalnız ana karelerde çalışır ve daha yavaş olabilir. Döngü kapatma ve harita birleştirme daha da seyrek çalışır. Tam demet ayarı ayrı bir iş parçacığında arka planda çalışır.

![ORB-SLAM3 iş parçacıkları ve Atlas](gorsel/k4-sek-01.png)

*Şekil 1. ORB-SLAM3'ün ana bileşenleri (ORBS3 Şekil 1 ve §III'ün sadeleştirilmiş çizimi). İzleme her kareyi etkin haritaya göre konumlar ve ana kare kararını verir. Yerel haritalama ana kareyi haritaya işler. Döngü ve birleştirme iş parçacığı her ana karede Atlas'ın tamamında ortak bölge arar. Ortak bölge etkin haritadaysa döngü düzeltilir; başka haritadaysa iki harita birleşir. Döngüden sonra tam demet ayarı ayrı bir iş parçacığında çalışır ve gerçek zamanlı izlemeyi durdurmaz.*

İkinci sezgi kaymanın biçimidir (Şekil 2). Kayma iki türdür. Konum ve yön kayması yörüngeyi büker. Ölçek kayması yörüngeyi büzer ya da şişirir. Döngü kapanınca iki uç aynı yere gelmelidir. SE(3) düzeltmesi yalnız döndürüp kaydırabilir; büzülmüş yolu açamaz. Sim(3) düzeltmesi her düğümün ölçeğini de değiştirir.

![Ölçek kayması ve döngü kapatma: SE(3) ve Sim(3) düzeltmesi](gorsel/k4-sek-02.png)

*Şekil 2. (a) Tek kameralı VO'nun yerel ölçeği *λ*ᵢ yavaşça küçülür; yörünge içe doğru kıvrılır ve döngü açık kalır. (b) SE(3) poz grafı döngü kısıtını dönme ve ötelemeyle karşılar; uçlar yaklaşır ama ölçek hatası kalır. (c) Sim(3) poz grafında her düğümün bir ölçeği vardır; döngü kısıtının ölçek oranı *λ*ₛₒₙ/*λ*ᵢₗₖ yola yayılır. Kod 4. bölüm bunu ölçer: doğrudan konum hatası 0,630 m'den (SE(3)) 0,049 m'ye (Sim(3)) iner. Şekil 5'in sağ paneli gerçek çıktıdır.*

Üçüncü sezgi değerlendirmedir (Şekil 3). Kestirilen yörünge kendi koordinat sisteminde yaşar. Yer gerçeği başka bir sistemdedir. Önce iki yörüngeyi en iyi biçimde üst üste koyarız (hizalama). Sonra artık uzaklıklara bakarız. ATE bütün yolun küresel tutarlılığını ölçer. RPE kısa aralıklardaki yerel doğruluğu ölçer: kayma hızı gibi.

![ATE ve RPE'nin farkı](gorsel/k4-sek-03.png)

*Şekil 3. Solda ATE: tahmin bir benzerlik dönüşümüyle yer gerçeğine hizalanır; her kare için konum farkı alınır. Sağda RPE: her *i* için Δ adımlık göreli hareket iki yörüngede ayrı ayrı hesaplanır ve karşılaştırılır; hizalama gerekmez (tek kamerada yalnız ölçek gerekir). Elle örnek 1c'de tek bir hatalı adım RPE'de bir terime, ATE'de dört terime dağılır.*

### Matematik: adım adım

#### 1. Gösterim ve varsayımlar

`T_cw ∈ SE(3)`: dünyadan kameraya dönüşüm, `X_c = R_cw X_w + t_cw`. `T_wc = T_cw^(−1)`: kameradan dünyaya; dördüncü sütunu kamera merkezidir, `c = −R_cw^T t_cw` (Ders 0001). TUM yer gerçeği `T_wc` verir: optik merkezin konumu ve yönelimi, satır biçimi `zaman tx ty tz qx qy qz qw`. *Q*ᵢ: *i*. karenin yer gerçeği pozu (`T_wc`). *P*ᵢ: kestirilen poz (`T_wc`). *q*ᵢ, *p*ᵢ ∈ ℝ³: bunların konum kısımları. *K*: iç parametre matrisi; `π(K, T_cw, X)`: izdüşüm (Ders 0001). Benzerlik dönüşümü *S* = (*s*, *R*, *t*), *S*(*x*) = *sRx* + *t*, *s* > 0, *R* ∈ *SO*(3). Metinde ondalık ayırıcı virgüldür; kod çıktısında noktadır.

Varsayımlar: kamera kalibre (*K* ve bozulma katsayıları biliniyor; Ders 0013); sahne çoğunlukla durağan; kare zaman damgaları yer gerçeğiyle aynı saatte. TUM fr1 için *f*ₓ = 517,3, `f_y = 516,5`, *c*ₓ = 318,6, `c_y = 255,3`, *d*₀..*d*₄ = 0,2624; −0,9531; −0,0054; 0,0026; 1,1633 (TUM dosya biçimleri sayfası; OpenCV sırası *k*₁, *k*₂, *p*₁, *p*₂, *k*₃, Ders 0002).

#### 2. SLAM ile SfM farkı

İkisi de aynı geometriyi çözer: kamera pozları ve 3B noktalar, yeniden projeksiyon hatasının en küçüklenmesiyle (Ders 0022). Fark, verinin nasıl geldiği ve cevabın ne zaman gerektiğidir.

![Tablo](gorsel/k4-tab-01.png)

"Gerçek zamanlı" kesin bir koşuldur: kare hızı 30 Hz ise izleme 33 ms'yi aşmamalıdır. Aşarsa kareler birikir ve gecikme büyür (Ders 0008). Bu yüzden SLAM işi böler: pahalı işler (BA, döngü) ayrı iş parçacığına gider; izleme yalnız poz bulur.

#### 3. Görsel odometri ve kayma

Görsel odometri (visual odometry, VO) kameranın kendi hareketini (ego-motion) kestirir; harita kurmayı amaçlamaz (ORBS3 §I). Her adımda göreli hareket Δₖ = *P*ₖ₋₁⁻¹*P*ₖ kestirilir ve zincirlenir: *P*ₖ = *P*ₖ₋₁Δ̂ₖ. Hata neden birikir? İki basit modelle türetelim.

**Model 1: yalnız öteleme gürültüsü.** Yön kusursuz; her adımın konumuna bağımsız *ε*ⱼ ∼ *N*(0, *σ*²*I*₃) eklenir.

![Türetme kartı: 3. Görsel odometri ve kayma](gorsel/k4-tur-01.png)

*Türetme kartı: Görsel odometri ve kayma (adımlar numaralı).*

**Model 2: yön gürültüsü.** Kamera düz bir doğru boyunca adım boyu ℓ ile ilerler. Her adımda yön açısına bağımsız `η_j ∼ N(0, σ_η^2)` eklenir.

![Türetme kartı: 3. Görsel odometri ve kayma](gorsel/k4-tur-02.png)

*Türetme kartı: Görsel odometri ve kayma (adımlar numaralı).*

Gerçek VO'da ikisi birlikte vardır. Log-log grafikte eğim 0,5 ile 1,5 arasında çıkar. Kod 3. bölümde (2 mm ve 0,1° adım gürültüsü) eğim 1,06'dır. Adım başına hata (RPE) ise sabit kalır: 3,5 mm. Bu fark, ATE ile RPE'yi neden ayrı ayrı ölçtüğümüzü gösterir.

**Model 3: ölçek kayması (yalnız tek kamera).** Tek kamerada her yeni nokta, ölçeği önceki noktalardan alan pozlarla üçgenlenir. Her üçgenleme ölçeğe küçük bir çarpımsal hata ekler: `λ_k = λ_(k−1) e^(ξ_k)`, `ξ_k ∼ N(0, σ_ξ^2)`. Logaritma alınınca ln *λ*ₖ = Σⱼ *ξ*ⱼ: yine rastgele yürüyüş, standart sapma `σ_ξ √k`. Ölçek kareden kareye değil, yavaşça kayar; ama sınırsız kayar. Tek bir küresel ölçek (Sim(3) hizalaması) bunu silemez. Kod 3. bölümde `σ_ξ = 0,01`, 400 adım: SE(3) hizalamasıyla ATE 0,834 m, Sim(3) ile 0,259 m kalır.

#### 4. Veri ilişkilendirmenin üç türü

ORB-SLAM3 makalesi bir SLAM sisteminin doğruluğunu üç tür veri ilişkilendirmeyle (data association) açıklar (ORBS3 §I):

- **Kısa vadeli:** son birkaç saniyede görülen harita öğeleriyle eşleme. Çoğu VO yalnız bunu yapar; öğe görüş alanından çıkınca unutulur. Aynı bölgede dolaşılsa bile kayma sürer.
- **Orta vadeli:** kameranın yakınındaki, birikmiş kayması hâlâ küçük olan harita öğeleriyle eşleme. Bunlar demet ayarına kısa vadeli gözlemler gibi girer. Haritalanmış bölgede kayma sıfıra iner.
- **Uzun vadeli:** daha önce gezilen bölgelerle yer tanıma yoluyla eşleme; birikmiş kaymadan bağımsız. Döngü kapatma, harita birleştirme ve yeniden konumlama (relocalization) bunu kullanır.

Bizim VO'muz (kod 6. bölüm) kısa vadeli ve kısmen orta vadeli ilişkilendirme yapar: harita noktaları silinmedikçe yeniden görülürse eşlenir. Uzun vadeli ilişkilendirme yapmaz.

#### 5. ORB-SLAM3'ün iş parçacıkları

ORB-SLAM3 (Campos ve ark., 2020; IEEE T-RO 2021) ORB-SLAM2 ve ORB-SLAM-VI üzerine kurulur (ORBS3 §III). Bileşenler Şekil 1'dedir:

1. **Atlas:** birbirine bağlı olmayan haritalar kümesi. Bir etkin harita vardır; izleme ona göre konumlar, yerel haritalama onu büyütür. Ötekiler etkin olmayan haritalardır. Bütün haritalar için tek bir DBoW2 ana kare veritabanı tutulur.
2. **İzleme (tracking):** her kareyi gerçek zamanlı işler; eşlenen harita noktalarının yeniden projeksiyon hatasını en küçükleyerek pozu bulur; karenin ana kare olup olmayacağına karar verir. Görsel-ataletsel modda hız ve IMU sapmaları da kestirilir. İzleme kaybolursa bütün Atlas haritalarında yeniden konumlanmayı dener; olmazsa bir süre sonra etkin haritayı saklar ve sıfırdan yeni harita başlatır.
3. **Yerel haritalama (local mapping):** ana kareleri ve noktaları ekler, gereksizleri siler, haritayı geçerli kareye yakın ana karelerden oluşan yerel pencerede görsel ya da görsel-ataletsel demet ayarıyla iyileştirir. Ataletsel modda IMU parametrelerini başlatır ve iyileştirir.
4. **Döngü ve harita birleştirme (loop and map merging):** her ana karede etkin harita ile bütün Atlas arasında ortak bölge arar. Ortak bölge etkin haritadaysa döngü düzeltir; başka haritadaysa iki haritayı birleştirir ve sonuç etkin harita olur. Döngü düzeltmesinden sonra tam demet ayarı bağımsız bir iş parçacığında başlar.

İş bölümünün nedeni süredir. Makaledeki ölçümde izleme 30-40 kare/s, yerel haritalama 3-6 ana kare/s çalışır; yer tanıma ana kare başına 10 ms; döngü ve birleştirme bir saniyenin altında kalır (ORBS3 §VII-D, Tablo VI-VII; Intel i7-7700, yalnız CPU).

#### 6. ORB ve ızgara dağılımının rolü

ORB (Ders 0010) üç nedenle seçilir: (1) hızlıdır: FAST köşe + 256 bitlik ikili tanımlayıcı, Hamming uzaklığı XOR + popcount ile; (2) piramit ile ölçeğe, yoğunluk merkezi ile dönmeye dayanıklıdır; (3) aynı tanımlayıcı izlemede, haritalamada ve DBoW2 yer tanımada kullanılır (ORBS3 §II-A: kısa ve orta vadeli ilişkilendirme ORB tanımlayıcısıyla).

Izgaranın rolü geometriktir. Köşeler dokulu bir bölgede toplanırsa PnP koşulu kötüleşir: noktalar küçük bir açıda kalır ve öteleme-dönme karışması büyür (Ders 0016, Bölüm 13). Görüntü hücrelere bölünür ve her hücreden en güçlü köşeler tutulur; dokusuz hücrede FAST eşiği düşürülür (Ders 0010'daki ORB-SLAM yaklaşımı). Kod 6. bölümde TUM kare 0'da varsayılan `ORB_create(1000)` 48 hücrenin 29'unu, ızgaralı seçim 39'unu doldurur.

#### 7. Sabit hız modeli ve harita noktalarının izdüşümüyle izleme

**Sabit hız modeli.** Kamera kısa sürede ivmelenmez varsayılır. Son iki kare arasındaki göreli hareket bir sonraki adımda tekrarlanır.

![Türetme kartı: 7. Sabit hız modeli ve harita noktalarının izdüşümüyle izleme](gorsel/k4-tur-03.png)

*Türetme kartı: Sabit hız modeli ve harita noktalarının izdüşümüyle izleme (adımlar numaralı).*

**İzdüşümle yönlendirilmiş arama (guided search).** Her harita noktası *X*ⱼ tahmini poza izdüşürülür: `û_j = π(K, T̂_cw^((k)), X_j)`. Yalnız *û*ⱼ çevresindeki *r* piksellik pencerede kalan anahtar noktalar aday olur; en küçük Hamming uzaklıklı aday seçilir. Kaba kuvvet eşlemeye göre iki kazanç: (1) aday sayısı binlerden birkaça iner; (2) benzer görünen ama uzak noktalar (tekrarlı doku) elenir. ORB-SLAM3 yer tanıma dışında bütün kısa ve orta vadeli eşlemeyi "birkaç piksellik pencerede" böyle yapar (ORBS3 §VI). Eşleşme azsa pencere büyütülür. Kod 6. bölümde *r* = 15 px; 50'den az eşleşmede *r* = 60 px (tek kamerada 6 kare, RGB-D'de 0 kare).

**Poz iyileştirme (yalnız hareket BA'sı).** Harita noktaları sabit tutulur; yalnız poz için yeniden projeksiyon hatası en küçüklenir (ORBS3 (3)'ün görsel terimi):

![Formül: T_{cw}^{(k)} = \arg\min_{T} \sum_{j} \rho_{\text{Hub}}\!\left( \big\| u_{kj} - \pi(K, T, X_j) \big\|_{\Sigma_{kj}^{-1}} \right).](gorsel/k4-form-01.png)

`ρ_Hub` Huber çekirdeğidir: küçük artıkta karesel, büyük artıkta doğrusal; yanlış eşleşmenin etkisini sınırlar (Ders 0022). Σₖⱼ gözlem kovaryansıdır; ORB'de piramit düzeyiyle büyür. Bizim VO'muz bunun yerine `solvePnPRansac` (aykırı değerleri atar) + `solvePnPRefineLM` (iç değerlerde Levenberg-Marquardt) kullanır. Sonra ORB-SLAM yerel haritayı izler: geçerli kareyle ortak nokta gören ana karelerin noktaları da izdüşürülür ve poz bir kez daha iyileştirilir.

#### 8. Ana kare seçim ölçütleri

Her kareyi haritaya eklemek pahalıdır ve gereksizdir: ardışık kareler neredeyse aynı şeyi görür. Ana kare (keyframe) yalnız yeni bilgi getiren karedir. ORB-SLAM'in (Mur-Artal ve ark., 2015; ORBS3 kaynak [2]) ölçütleri dört koşulun birlikte sağlanmasıdır:

1. Son küresel yeniden konumlamadan beri en az 20 kare geçmiş olmalı (konum güvenilir).
2. Yerel haritalama boşta olmalı ya da son ana kareden beri 20 kare geçmiş olmalı.
3. Geçerli kare en az 50 nokta izlemeli (iyi izleme).
4. Geçerli kare, referans ana karenin noktalarının %90'ından azını izlemeli (görüş yeterince değişti).

Bu sayılar kaynak notundaki ORB-SLAM3 makalesinde yazmaz; ORB-SLAM (2015) makalesinden aktarılmıştır ve bu derste o makaleyle doğrulanmadı. Fikir sayılardan önemlidir: (3) kötü kareyi eler; (4) yeni bilgi ister; (1)-(2) yerel haritalamayı boğmamak içindir. ORB-SLAM ana kareyi "cömertçe" ekler ve fazlasını sonra eler (Bölüm 9). Görsel-ataletsel başlatmada ana kareler 4 Hz ile eklenir (ORBS3 §V-B). Bizim VO'muz basitleştirilmiş ölçüt kullanır: PnP iç değer sayısı referans karedekinin %90'ının altına inerse ya da 20 kare geçerse. Sonuç: 200 karede tek kamera 44, RGB-D 73 ana kare.

#### 9. Yerel demet ayarı ve gereksiz ana kare eleme

Yeni ana kare *K*ₐ gelince yerel haritalama sırayla şunları yapar (Şekil 1):

![Türetme kartı: 9. Yerel demet ayarı ve gereksiz ana kare eleme](gorsel/k4-tur-04.png)

*Türetme kartı: Yerel demet ayarı ve gereksiz ana kare eleme (adımlar numaralı).*

Ortak görünürlük grafı: düğümler ana kareler; iki ana kare en az belirli sayıda (ORB-SLAM'de 15) ortak nokta görüyorsa aralarında kenar vardır, ağırlığı ortak nokta sayısıdır. Öz graf (essential graph) bunun seyrek alt kümesidir: kapsayan ağaç + çok güçlü ortak görünürlük kenarları + döngü kenarları. Poz grafı optimizasyonu öz grafta yapılır (ORBS3 §VI-B adım 4).

Bizim VO'muz yerel demet ayarı yapmaz. Bu, kaymasının önemli bir nedenidir (Bölüm 16'daki karşılaştırma).

#### 10. DBoW2 kelime torbası ile yer tanıma

İzleme bir başlangıç poz tahmini kullanır. Yer tanıma kullanamaz: döngüde kayma büyüktür, izdüşüm yanlış yere düşer. Bunun yerine görüntünün içeriği bir vektöre çevrilir ve benzer vektörlü ana kareler aranır (ORBS3 §VI).

**Sözlük.** Çok sayıda görüntüden ORB tanımlayıcıları toplanır ve kümelenir; her küme merkezi bir görsel kelimedir. DBoW2 (Gálvez-López ve Tardós, 2012; ORBS3 kaynak [9]) hiyerarşik bir ağaç kurar: her düğümde *k*-ortanca kümeleme, *H* düzey; *k*ᴴ yaprak (ORB-SLAM sözlüğünde *k* = 10, *H* = 6: bir milyon kelime; doğrulanmadı). İkili tanımlayıcıda merkez bit çoğunluğudur: her bit, kümedeki tanımlayıcıların yarısından fazlasında 1 ise 1. Bir tanımlayıcı ağaçta kökten yaprağa *k*·*H* Hamming karşılaştırmasıyla iner; düz sözlükteki *k*ᴴ karşılaştırma yerine.

**tf-idf ağırlığı.** *N* görüntü, kelime *w*. `n_wd`: görüntü *d*'de *w*'ye düşen tanımlayıcı sayısı; `n_d`: görüntüdeki toplam tanımlayıcı; `N_w`: *w*'yi içeren görüntü sayısı.

![Formül: v_d(w) = \underbrace{\frac{n_{wd}}{n_d}}_{\text{tf}} \cdot \underbrace{\ln\frac{N}{N_w}}_{\text{idf}}.](gorsel/k4-form-02.png)

tf: kelime bu görüntüde ne kadar sık. idf: kelime ne kadar ayırt edici; her görüntüde geçen kelimenin ağırlığı ln 1 = 0 olur. Kodda 256 kelimeli düz sözlükte idf 0 ile 1,366 arasındadır.

**L1 skoru.** Vektörler L1 normuyla birim yapılır: *v̄* = *v*/‖*v*‖₁. Skor:

![Formül: s(v_1, v_2) = 1 - \tfrac{1}{2}\left\| \bar v_1 - \bar v_2 \right\|_1 \in [0, 1].](gorsel/k4-form-03.png)

Neden [0, 1]? Ağırlıklar negatif değil. Üçgen eşitsizliğiyle ‖*v̄*₁ − *v̄*₂‖₁ ≤ ‖*v̄*₁‖₁ + ‖*v̄*₂‖₁ = 2; eşitlik ortak kelime yoksa olur (skor 0). Aynı vektörde fark 0'dır (skor 1). Hesap hızlıdır: yalnız iki görüntüde de geçen kelimeler için |*a* − *b*| = *a* + *b* − 2 min(*a*, *b*) özdeşliği kullanılır; `Σ_w|a_w − b_w| = 2 − 2 Σ_(w:a_w,b_w>0) min(a_w, b_w)` olur ve skor `Σ min(a_w, b_w)`'ye eşittir.

**Ters indeks ve doğrudan indeks.** Ters indeks (inverted index) her kelime için o kelimeyi içeren ana kareleri tutar: sorgu yalnız ortak kelimeli kareleri tarar. Doğrudan indeks (direct index) her ana kare için ağacın belirli bir düzeyindeki düğümlere düşen tanımlayıcıları tutar: aday eşleşmeler yalnız aynı düğümdeki tanımlayıcılar arasında aranır. ORBS3 §VI-A adım 2 bu doğrudan indeksi kullanır.

**ORB-SLAM3 yer tanıma adımları (ORBS3 §VI-A).**

1. DBoW2 veritabanından etkin ana kare *K*ₐ'ya en benzer üç ana kare alınır; *K*ₐ ile ortak görünür olanlar dışlanır. Her aday *K*ₘ.
2. Yerel pencere: *K*ₘ, en iyi ortak görünür komşuları ve gördükleri noktalar. Doğrudan indeks 2B-2B aday eşleşme verir; her biri aynı zamanda 3B-3B eşleşmedir.
3. 3B hizalama: RANSAC ile *T*ₐₘ kestirilir. Tek kamerada (ya da IMU'lu ama harita henüz olgun değilken) *T*ₐₘ ∈ Sim(3); öteki durumlarda *SE*(3). Her hipotez Horn yöntemiyle üç 3B-3B eşleşmeden kurulur; hipotez, yeniden projeksiyon hatası eşik altında kalan eşleşmelerden oy alır.
4. Yönlendirilmiş eşleme ve iyileştirme: penceredeki bütün noktalar *T*ₐₘ ile taşınıp yeni eşleşme aranır; arama ters yönde de yapılır; *T*ₐₘ iki yönlü yeniden projeksiyon hatasıyla, Huber ile doğrusal olmayan biçimde iyileştirilir.
5. Üç ortak görünür ana karede doğrulama: DBoW2 eskiden üç ardışık ana karede tetiklenmeyi beklerdi. ORB-SLAM3, *K*ₐ'nın haritada zaten olan iki ortak görünür ana karesinde eşleşme sayısına bakar. Bulamazsa gelen yeni ana karelerle doğrulamayı sürdürür.
6. Görsel-ataletselde yerçekimi yönü denetimi: *T*ₐₘ'nin yunuslama ve yatış açıları eşiğin altında olmalıdır.

Neden bu kadar denetim? Yanlış döngü haritayı bozar. Ham DBoW2 ilk adayla %50-80 kesinlik ve duyarlılık verir; zaman ve geometri denetimleriyle %100 kesinlik ve %30-40 duyarlılık elde edilir (ORBS3 §VI). ORB-SLAM3'ün katkısı, zaman denetimini geometri denetiminden sonraya alıp haritadaki bilgiyle yapmaktır: duyarlılık artar, gecikme azalır.

DBoW2 ayrıca skoru normalleştirir: sorgunun bir önceki kareyle skoru `s(v_t, v_(t−Δt))` ölçek alınır, `η = s(v_t, v_j)/s(v_t, v_(t−Δt))`. Böylece dokusu az ya da çok olan sahnelerde aynı eşik kullanılır (Gálvez-López ve Tardós, 2012; bu derste makaleden doğrulanmadı).

#### 11. Sim(3), ölçek kayması ve döngü kapatma

**Grup.** Sim(3) benzerlik dönüşümleri grubudur:

![Formül: S = \begin{pmatrix} sR & t \\ 0^\top & 1 \end{pmatrix}, \qquad S_aS_b = (s_as_b,\ R_aR_b,\ s_aR_at_b + t_a), \qquad S^{-1} = \left(\tfrac{1}{s},\ R^\top,\ -\tfrac{1}{s}R^\top t\right).](gorsel/k4-form-04.png)

Serbestlik 3 + 3 + 1 = 7. Çarpım kuralı `S_a (S_b (x)) = s_a R_a (s_b R_b x + t_b) + t_a`'dan çıkar. Ters, *S*⁻¹(*S*(*x*)) = (1/*s*)*R*ᵀ(*sRx* + *t*) − (1/*s*)*R*ᵀ*t* = *x* ile doğrulanır. Kodda `sim_carp` ve `sim_ters` bu iki formüldür.

**Teorem (tek kameranın değişmezliği).** Tek kameralı gözlemler, bütün kamera pozlarına ve noktalara aynı benzerlik dönüşümü uygulanınca değişmez.

![Türetme kartı: 11. Sim(3), ölçek kayması ve döngü kapatma](gorsel/k4-tur-05.png)

*Türetme kartı: Sim(3), ölçek kayması ve döngü kapatma (adımlar numaralı).*

Sonuç: tek kamerada harita 7 serbestlikle belirsizdir. Bu bütün harita için tek bir belirsizlik olsaydı zararsızdı. Ama yerel haritalama yalnız bir pencereyi optimize eder; pencerenin ölçeği önceki pencereden üçgenleme hatasıyla biraz farklı gelir. Her pencere kendi *λ*ᵢ'sine sahiptir: ölçek kayması. Uzak bölgeleri bağlayan döngü, iki uçtaki ölçek oranını *λ*ₛₒₙ/*λ*ᵢₗₖ gözlenir kılar: aynı 3B noktalar iki farklı ölçekte iki kez haritalanmıştır. Bu oranı ölçmek ve yaymak için düğümler ve kısıtlar Sim(3) olmalıdır (Strasdat ve ark., "Scale drift-aware large scale monocular SLAM", 2010; ORBS3 kaynak [56]).

**Sim(3) poz grafı.** Düğümler *S*ᵢ (ana karenin yerel koordinatından dünyaya). Kenarlar ölçülen göreli benzerlikler *Z*ᵢⱼ. Hata:

![Formül: e_{ij} = \mathrm{Log}\!\left( Z_{ij}^{-1}\, S_i^{-1} S_j \right) \in \mathbb{R}^7, \qquad \min_{\{S_i\}} \sum_{(i,j)} e_{ij}^\top \Lambda_{ij}\, e_{ij}.](gorsel/k4-form-05.png)

Kodda Log yerine basit bir yedi bileşenli artık kullanılır: hata benzerliğinin `(eksen-açı(R_E), t_E, ln s_E)`'si. Küçük hatada ikisi birinci mertebede aynıdır. Ardışık kenarlar VO'dan gelir: tek kamera ölçek oranını göremez, *s* = 1 yazar; öteleme yerel ölçekte *λ*ᵢΔ*t*'dir. Döngü kenarı 3B-3B eşleşmeden gelir ve ölçek oranını taşır. Düğüm 0 sabittir (ayar serbestliği). SE(3) grafı aynı problemdir ama ln *s* değişkenleri ve döngünün ölçek oranı yoktur.

**ORB-SLAM3 döngü kapatma (ORBS3 §VI-D).** (1) Yer tanıma *T*ₐₘ'yi verir. (2) Kaynak penceresi (welding window) kurulur; yinelenen noktalar birleştirilir; ortak görünürlük ve öz grafa yeni kenarlar eklenir. (3) Poz grafı optimizasyonu düzeltmeyi haritanın geri kalanına yayar. (4) Döngünün orta ve uzun vadeli eşleşmeleriyle küresel BA en olası kestirimi bulur. Görsel-ataletselde küresel BA yalnız ana kare sayısı eşiğin altındaysa yapılır.

#### 12. Umeyama hizalaması: tam türetme

**Problem.** Eşlenmiş noktalar *p*ᵢ (tahmin) ve *q*ᵢ (yer gerçeği), *i* = 1..*n*. Bul:

![Formül: (s^*, R^*, t^*) = \arg\min_{s > 0,\ R \in SO(3),\ t} \; e^2(s, R, t), \qquad e^2 = \frac{1}{n}\sum_{i=1}^{n}\left\| q_i - (sRp_i + t)\right\|^2.](gorsel/k4-form-06.png)

Tanımlar: *μ*ₚ = (1/*n*) Σ *p*ᵢ, `μ_q = (1/n) Σ q_i`, *p̃*ᵢ = *p*ᵢ − *μ*ₚ, `q̃_i = q_i − μ_q`, *σ*ₚ² = (1/*n*) Σ ‖*p̃*ᵢ‖², `σ_q^2 = (1/n) Σ ‖q̃_i‖^2`, Σ = (1/*n*) Σ *q̃*ᵢ*p̃*ᵢᵀ (3×3), SVD Σ = *UDV*ᵀ, *D* = diag(*d*₁, *d*₂, *d*₃), *d*₁ ≥ *d*₂ ≥ *d*₃ ≥ 0. Varsayım: rank Σ ≥ 2 (noktalar bir doğru üzerinde değil).

**Adım 1: öteleme.**

![Türetme kartı: 12. Umeyama hizalaması: tam türetme](gorsel/k4-tur-06.png)

*Türetme kartı: Umeyama hizalaması: tam türetme (adımlar numaralı).*

**Adım 2: kareyi aç.** ‖*a* − *b*‖² = ‖*a*‖² − 2*a*ᵀ*b* + ‖*b*‖² ve ‖*Rp̃*‖ = ‖*p̃*‖ (dönme uzunluğu korur):

![Formül: e^2 = \sigma_q^2 - \frac{2s}{n}\sum_i \tilde q_i^\top R\tilde p_i + s^2\sigma_p^2.](gorsel/k4-form-07.png)

Orta terim izle yazılır: *q̃*ᵀ*Rp̃* = iz(*q̃*ᵀ*Rp̃*) = iz(*Rp̃q̃*ᵀ) (izin döngüselliği). Toplam: (1/*n*) Σᵢ iz(*Rp̃*ᵢ*q̃*ᵢᵀ) = iz(*R*Σᵀ) = iz(*R*ᵀΣ) (devrik izi değiştirmez). Sonuç:

![Formül: e^2(s, R) = \sigma_q^2 - 2s\,\mathrm{iz}(R^\top\Sigma) + s^2\sigma_p^2.](gorsel/k4-form-08.png)

**Adım 3: dönme.** *s* > 0 sabitken *e*²'yi küçültmek iz(*R*ᵀΣ)'yı büyütmektir; en iyi *R*, *s*'ye bağlı değildir.

![Türetme kartı: 12. Umeyama hizalaması: tam türetme](gorsel/k4-tur-07.png)

*Türetme kartı: Umeyama hizalaması: tam türetme (adımlar numaralı).*

*S* neden gerekli? *S* = *I* alınsaydı *R* = *UV*ᵀ, det = det *U* det *V* = −1 olabilir: bir yansıma. Gürültülü ya da düzleme yakın veride bu sık olur. Kod 2. bölümde ayna veride naif *UV*ᵀ'nin determinantı −1'dir; *S* düzeltmeli *R*'nin +1. Teklik: rank Σ = 3 ise *R*\* tektir; ancak det *U* det *V* = −1 durumunda ayrıca *d*₂ > *d*₃ gerekir (*d*₂ = *d*₃ ise *Z* = diag(1, 1, −1) ve diag(1, −1, 1) aynı izi verir). rank Σ = 2 ise *d*₃ = 0 ve *S* yine det *U* det *V* ile seçilir; *R*\* yine tektir. rank Σ = 1 (doğrusal yörünge) ise *R* doğru çevresinde belirsizdir (elle örnek 1c).

**Adım 4: ölçek.** *R*\* yerine konunca `e^2 (s) = σ_q^2 − 2s iz(DS) + s^2 σ_p^2`: *s*'de parabol. Türev sıfır:

![Formül: s^* = \frac{\mathrm{iz}(DS)}{\sigma_p^2}, \qquad e^2_{\min} = \sigma_q^2 - \frac{\mathrm{iz}(DS)^2}{\sigma_p^2}, \qquad t^* = \mu_q - s^*R^*\mu_p.](gorsel/k4-form-09.png)

SE(3) hizalaması (ölçeksiz) aynı türetmedir; yalnız *s* = 1 sabittir: *R*\* = *USV*ᵀ, `t* = μ_q − R*μ_p`. Bu kapalı çözüm Umeyama (1991) adıyla bilinir (kaynak notu: makale indirilmedi, formül burada türetildi). ORB-SLAM3'ün kullandığı Horn (1987) yöntemi aynı problemi birim kuaterniyonla çözer (ORBS3 kaynak [77]).

**Yön asimetrisi.** *p*'yi *q*'ya hizalamak ile *q*'yu *p*'ye hizalamak aynı ölçeği vermez: `s_pq = iz(DS)/σ_p^2`, `s_qp = iz(DS)/σ_q^2` (Σ devrilir, tekil değerler aynı). Çarpım `s_pq s_qp = iz(DS)^2/(σ_p^2 σ_q^2) ≤ 1`; eşitlik yalnız *e*ₘᵢₙ² = 0'da. Değerlendirmede gelenek: tahmin yer gerçeğine hizalanır.

#### 13. Atlas ve çok haritalı yapı

Hızlı harekette, karanlıkta ya da kamera kapanınca izleme kaybolur. Eski sistemler burada durur ya da yeniden konumlanmayı bekler. ORB-SLAM3 Atlas'ı kullanır (ORBS3 §III, §VI-B):

1. İzleme kaybolur. Bütün haritalarda yeniden konumlanma denenir (MLPnP; ORBS3 §IV-A).
2. Olmazsa bir süre sonra etkin harita etkin olmayan olarak saklanır; sıfırdan yeni bir etkin harita başlar.
3. Yer tanıma etkin haritanın bir ana karesini başka haritanın bir ana karesine bağlarsa iki harita birleştirilir. Adımlar (ORBS3 §VI-B): (a) kaynak penceresi: *K*ₐ, *K*ₘ, ortak görünür komşuları ve noktaları; *M*ₐ'nın öğeleri *T*ₘₐ ile *M*ₘ'nin çerçevesine taşınır. (b) Haritaların birleştirilmesi: yinelenen noktalar silinir, gözlemleri kalan noktaya aktarılır. (c) Kaynak demet ayarı: penceredeki ana kareler ve noktalar optimize edilir; pencere dışında kalıp yerel noktaları gören *M*ₘ ana kareleri sabit tutulur ("to fix gauge freedom"). (d) Öz graf optimizasyonu: düzeltme haritanın geri kalanına yayılır; kaynak penceresi sabit.

Çok oturumlu (multi-session) kullanım aynı mekanizmadır: önceki oturumun haritası Atlas'a yüklenir; yeni oturum yeni harita olarak başlar ve ilk ortak bölgede birleşir (ORBS3 §VII-C). Görsel-ataletselde, harita olgunsa *T*ₘₐ ∈ *SE*(3), değilse Sim(3) kullanılır (ORBS3 §VI-C).

#### 14. Görsel-ataletsel mod ve ölçeğin gözlenebilmesi

**Durum.** Görsel SLAM'de durum yalnız kamera pozudur. Görsel-ataletselde (visual-inertial) her ana karenin durumu (ORBS3 (1)):

![Formül: S_i = \{T_i,\ v_i,\ b_i^g,\ b_i^a\},](gorsel/k4-form-10.png)

gövde pozu *T*ᵢ = [*R*ᵢ, *p*ᵢ], dünya çerçevesinde hız *v*ᵢ, jiroskop ve ivmeölçer sapmaları. İki ana kare arasındaki IMU ölçümleri önceden tümlenir (preintegration): Δ*R*ᵢⱼ, Δ*v*ᵢⱼ, Δ*p*ᵢⱼ. Ataletsel artıklar (ORBS3 (2)):

![Formül: r_{\Delta v} = R_i^\top(v_j - v_i - g\Delta t_{ij}) - \Delta v_{ij}, \qquad r_{\Delta p} = R_i^\top\!\left(p_j - p_i - v_i\Delta t_{ij} - \tfrac12 g\Delta t_{ij}^2\right) - \Delta p_{ij}.](gorsel/k4-form-11.png)

**Teorem (ölçek ancak ivmeyle gözlenir).** Tek kamera konumları ölçeğe kadar verir: *p*ₖ = *s* *p̄*ₖ. Sapmalar bilinsin, yerçekimi yönü `R_wg` bilinsin (yani `g = R_wg g_I` görsel dünya çerçevesinde bilinir), ana kareler eşit aralıklı (Δ*t*) olsun.

![Türetme kartı: 14. Görsel-ataletsel mod ve ölçeğin gözlenebilmesi](gorsel/k4-tur-08.png)

*Türetme kartı: Görsel-ataletsel mod ve ölçeğin gözlenebilmesi (adımlar numaralı).*

Yorum: sabit hızla giden araçta IMU ölçeği vermez; hızlanma, yavaşlama ya da dönme gerekir. Teorem `R_wg`'yi bilinir varsaydı. Gerçekte *g*'nin büyüklüğü bilinir ama görsel çerçevedeki yönü bilinmez: *s* ile `R_wg` birlikte kestirilir (ORBS3 (5)); ivme sıfırsa *s* yine gözlenmez. Yerçekimi çevresinde dönme (yaw açısı) hiç gözlenmez. ORBS3 (9) bu yüzden yerçekimi yönünü yalnız iki açıyla günceller: `R_wg^(yeni) = R_wg^(eski) Exp(δα_g, δβ_g, 0)`. Ölçek pozitif kalsın diye *s*ʸᵉⁿⁱ = *s*ᵉˢᵏⁱ exp(*δs*) (ORBS3 (10)).

**ORB-SLAM3 IMU başlatması (ORBS3 §V-B).** (1) Yalnız görsel MAP: tek kameralı SLAM 2 s çalışır, ana kareler 4 Hz ile: *k* = 10 poz ve yüzlerce nokta; ölçeğe kadar. (2) Yalnız ataletsel MAP: görsel yörünge sabit; değişkenler `Y_k = {s, R_wg, b, v̄_(0:k)}` (ORBS3 (5)); maliyet `‖b‖_(Σ_b^(−1))^2 + Σ ‖r_(I_(i−1,i))‖^2` (ORBS3 (8)). (3) Ortak görsel-ataletsel MAP. Sonuç: 2 s'de %5 ölçek hatası; 5 s ve 15 s sonraki BA'larla %1. Stereo-ataletselde *s* = 1 sabitlenir.

#### 15. Tek kamera, stereo ve RGB-D modlarının farkı

![Tablo](gorsel/k4-tab-02.png)

ORB-SLAM3 stereo çifti düzeltilmiş (rectified) varsaymaz: iki kamerayı sabit bir SE(3) ile bağlı iki tek kamera olarak ele alır; örtüşen bölgede noktalar ilk görüldüklerinde gerçek ölçekle üçgenlenir; örtüşmeyen bölge tek kamera bilgisi olarak kullanılır (ORBS3 §IV-B). Değerlendirmede tek kamera için Sim(3), öteki yapılandırmalar için SE(3) hizalaması kullanılır; ölçek hatası |1 − *s*| (ORBS3 §VII). Kod 7. bölüm aynı kuralı izler: RGB-D'de Sim(3) bile *s* = 1,009 verir (|1 − *s*| = 0,009); tek kamerada *s* = 0,0846 VO birimini metreye çevirir.

#### 16. Değerlendirme: ATE ve RPE

**Zaman eşleme.** Tahmin ve yer gerçeği farklı zamanlarda örneklenir. Her tahmin zamanına en yakın yer gerçeği zamanı seçilir; fark eşikten (TUM'da 20 ms) büyükse çift atılır. TUM fr1\_xyz'de yer gerçeği 100 Hz'dir; en büyük fark 4,8 ms çıkar (kod 5. bölüm).

**Mutlak yörünge hatası (Absolute Trajectory Error, ATE).** Sturm ve ark. (2012) TUM ölçütü; ORBS3 §VII aynı tanımı kullanır (kaynak [81]). Hizalama *S* Umeyama ile bulunur. Kare başına hata *F*ᵢ = *Q*ᵢ⁻¹*SP*ᵢ; öteleme kısmının RMS'i:

![Formül: \mathrm{ATE} = \left( \frac{1}{n}\sum_{i=1}^{n} \left\| \mathrm{trans}(F_i) \right\|^2 \right)^{1/2} = \left( \frac{1}{n}\sum_{i=1}^{n} \left\| q_i - (sRp_i + t) \right\|^2 \right)^{1/2} = e_{\min}.](gorsel/k4-form-12.png)

İkinci eşitlik: `trans(Q_i^(−1) SP_i) = R_(q_i)^T ((sRp_i + t) − q_i)`; dönme uzunluğu korur. Yani ATE, Umeyama'nın en küçüklediği büyüklüğün kareköküdür (Bölüm 12).

**Göreli poz hatası (Relative Pose Error, RPE).** Aralık Δ seçilir. Her *i* için:

![Formül: E_i = \left(Q_i^{-1}Q_{i+\Delta}\right)^{-1}\left(P_i^{-1}P_{i+\Delta}\right), \qquad \mathrm{RPE}_{\text{öt}} = \left(\frac{1}{m}\sum_{i=1}^{m}\left\|\mathrm{trans}(E_i)\right\|^2\right)^{1/2}, \quad m = n - \Delta.](gorsel/k4-form-13.png)

Dönme kısmı `∠(E_i) = arccos((iz R_(E_i) − 1)/2)` ile ölçülür. `P_i^(−1) P_(i+Δ)` başlangıç çerçevesine bağlı değildir: `(AP_i)^(−1) (AP_(i+Δ)) = P_i^(−1) P_(i+Δ)`. Bu yüzden RPE'de dönme ve öteleme hizalaması gerekmez. Ölçek gerekir: tek kamerada *P*'nin öteleme kısmı önce *s* ile çarpılır.

- Δ = 1 kare: titreşim ve kare başına gürültü.
- Δ = 1 s (TUM'da yaygın): saniye başına kayma (m/s, °/s).
- ATE ile RPE farkı: ATE küresel tutarlılık, RPE yerel doğruluk. Döngü kapatma ATE'yi çok, RPE'yi az iyileştirir. Tek bir büyük sıçrama RPE'de bir terimi, ATE'de bütün yolu bozar (hizalama hatayı yayar; Alıştırma 2).

**Pratik kurallar.** (1) Tahmin yer gerçeğine hizalanır, tersi değil (Bölüm 12 asimetrisi). (2) Yalnız ana kareleri yazan sistem (ORB-SLAM3 tek kamera `KeyFrameTrajectory.txt`) ile her kareyi yazan sistem aynı ATE'yi vermez; kaç kare kullanıldığı yazılır. Kodda tek kamera tüm karelerde 3,94 cm, yalnız 44 ana karede 4,74 cm. (3) ORB-SLAM3 belirlenimci değildir (iş parçacığı zamanlaması); makale 10 çalıştırmanın medyanını verir (ORBS3 §VII-A).

### Elle örnek

Üç küçük örnek. Kod 1. bölüm her ara sonucu basar.

**1a) Umeyama'nın bütün adımları.** Tahmin noktaları kare köşeleri; yer gerçeği bunların *s* = 2, z çevresinde 90° dönme ve (1, 2, 3) ötelemesiyle taşınmışı.

![Türetme kartı: ](gorsel/k4-tur-09.png)

*Türetme kartı:  (adımlar numaralı).*

**1b) ATE ve kapalı biçim artık.** Tahmin: kare köşeleri (±1, ±1, 0), sırayla (1, 1), (1, −1), (−1, −1), (−1, 1). Yer gerçeği: köşegendeki iki köşe 1,1 kat, öteki ikisi 0,9 kat uzakta (*q*ᵢ = *c*ᵢ*p*ᵢ, *c* = 1,1; 0,9; 1,1; 0,9).

![Türetme kartı: ](gorsel/k4-tur-10.png)

*Türetme kartı:  (adımlar numaralı).*

**1c) ATE ile RPE'nin farkı; Sim(3) ölçeğin bir kısmını gizler.** x ekseninde gerçek konumlar 0, 1, 2, 3; tahmin 0, 1; 2,2; 3,2 (ikinci adım 0,2 fazla). Dönmeler birim.

![Türetme kartı: ](gorsel/k4-tur-11.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod: Umeyama, ATE/RPE ve TUM verisinde görsel odometri

Dosya: `asama-4/kod/0024_slam_degerlendirme.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0024_slam_degerlendirme.py`. Bu makinede 30-50 saniye (makinedeki öteki yüke bağlı), yalnız CPU. Tohumlar sabit (`default_rng(0)`, `(3)`, `(7)`, `(100..119)`; `Rotation.random(random_state=0)`; `cv2.setRNGSeed(0)`). Ortam: Python 3.12, NumPy 2.5.5, SciPy 1.18.1, OpenCV contrib 5.1.0, pycolmap 4.2.1. Girdi: `asama-4/veri/tum/rgbd_dataset_freiburg1_xyz/` (`rgb.txt`, `depth.txt`, `groundtruth.txt`, `rgb/`, `depth/`); yoksa kod indirme adresini yazar ve durur. Süreler (ms) makinedeki yüke göre değişir; öteki sayılar iki çalıştırmada aynıdır. İkinci argüman verilirse ORB-SLAM3'ün TUM biçimli yörünge dosyası da aynı ölçümden geçer.

**Yardımcı fonksiyonlar.**

- `umeyama(P, Q, olcek)`: Bölüm 12. Merkezleme, `Sigma = Qc.T @ Pc / n`, SVD; `det(U) det(V) < 0` ise `S[2, 2] = -1`; `R = U S Vt`; `s = iz(D S) / sigma_p^2` (ölçeksizde 1); `t = mu_q - s R mu_p`. Ara sonuçları sözlükte döndürür (elle örnek için).
- `ate(P, Q, olcek)`: hizalar, artık vektörlerinin RMS'ini ve kare başına artık uzunluklarını döndürür (Bölüm 16).
- `rpe(Tq, Tp, adim, s)`: Bölüm 16'daki *E*ᵢ; tahminin öteleme kısmı önce `s` ile çarpılır; öteleme RMSE ve ortalama dönme açısı.
- `poz(R, t)`: 4×4 matris. `aci(Ra, Rb)`: `R_a R_b^T`'nin eksen-açı büyüklüğü (derece). `arccos` yerine bu kullanılır: `arccos` 1'e yakın değerde yuvarlamadan 10⁻⁶° düzeyinde sahte açı verir. `rpe()` dönme açısını yine `arccos` ile hesaplar; oradaki açılar bu düzeyden çok büyük olduğu için fark yoktur.
- `sentetik_yorunge`: 0,05 m adımlı, hafif dalgalı gerçek yörünge ve gürültülü odometri zinciri (Bölüm 3'ün üç modeli: öteleme gürültüsü, yön gürültüsü, log-ölçek rastgele yürüyüşü).
- `sim_carp`, `sim_ters`: Bölüm 11'in Sim(3) çarpımı ve tersi. `artiklar(x, sim3)`: her kenar için `(eksen-açı, t_E, ln s_E)`. `seyreklik()`: her kenar yalnız iki düğüme bağlı; `least_squares(..., jac_sparsity=A, method="trf")` (Ders 0022).
- `oku_liste`, `eslestir`: TUM metin dosyaları ve en yakın zaman eşlemesi (eşik 20 ms; `searchsorted` ile iki komşudan yakını).
- `izgara_orb`: Bölüm 6; düşük eşikle 3000 FAST köşesi, 8 × 6 hücrenin her birinden en güçlü ⌈1000/48⌉ = 21 nokta, en güçlü 1000'i kalır.
- `hamming_matris`: 32 baytı dört `uint64` olarak okur; XOR + `np.bitwise_count` (Ders 0010).
- `yonlendirilmis_arama`: Bölüm 7. Tahmini poza izdüşür; görüntü içindekiler için Hamming matrisi; yarıçap dışını ∞ yap; satır başına en küçük; Hamming ≤ 60; bir kare noktası yalnız en yakın harita noktasına verilir.
- `pnp`: `solvePnPRansac` (başlangıç sabit hız tahmini, 3 px eşik, 200 yineleme) + iç değerlerde `solvePnPRefineLM`. 15'ten az iç değer: başarısız.
- `ucgenle`: `triangulatePoints` (Ders 0017), sonra kiralite, iki görüntüde 2 px'ten küçük yeniden projeksiyon hatası, 1°'den büyük paralaks.
- `odometri(kip)`: Bölüm 7-9'un sadeleştirilmiş hâli. Tek kamerada başlangıç: kare 0 ile medyan kayması 20 px'i geçen ve en az 100 nokta üçgenlenen ilk kare (`findEssentialMat` + `recoverPose`, Ders 0016); aradaki kareler PnP ile. RGB-D'de başlangıç: kare 0'ın derinliğinden (0,1-5 m) geri izdüşüm. Her karede: sabit hız tahmini, yönlendirilmiş arama (15 px, gerekirse 60 px), PnP. Ana kare: iç değer referansın %90'ının altında ya da 20 kare geçti. Ana karede yeni noktalar (RGB-D: derinlikten; tek kamera: son ana kareyle üçgenleme) ve yeni nokta eleme. Yerel demet ayarı yok.
- `degerlendir`: zaman eşleme, ATE (Sim(3) ya da SE(3)), RPE (1 kare ve 1 s). `oku_tum`: TUM biçimli yörünge (ORB-SLAM3'ün yazdığı biçim).
- `k_cogunluk`: Bölüm 10'un ikili *k*-ortanca kümelemesi; düz sözlük (ağaç değil).

**Bölümler.**

1. Elle örnek: 1a, 1b, 1c'nin bütün ara sonuçları.
2. Doğrulama: 100 noktalı rastgele Sim(3) (*s* = 0,7); gürültüsüz hata eşiği; 0,01 gürültüde beklenen ATE; `pycolmap.estimate_sim3d` ve `cv2.estimateAffine3D(..., force_rotation=True)` ile fark (eşik 10⁻⁹); ayna veride *S* düzeltmesi; yön asimetrisi.
3. Sentetik kayma: 50-800 adımda ATE ve RPE (20 tekrar); log-log eğim; yalnız ölçek kayması.
4. Sentetik döngü kapatma: 80 düğümlü daire, yerel ölçek `λ_i = e^(−0,006i)`, 0,3° dönme gürültüsü; ölü hesap, SE(3) grafı, Sim(3) grafı.
5. TUM: 200 kare, zaman eşleme, yol uzunluğu.
6. Görsel odometri: ızgara doluluğu, kare başına ms, tek kamera ve RGB-D çalıştırması; yörüngeler TUM biçiminde `cikti/0024_vo_mono.txt` ve `0024_vo_rgbd.txt`'ye yazılır.
7. Değerlendirme: tek kamera Sim(3) ve (yanlış) SE(3); RGB-D SE(3) ve Sim(3); yalnız ana kareler; dosyadan okuma denetimi; 40 karelik pencerelerde ölçek.
8. Yer tanıma: 20 000 tanımlayıcıdan 256 kelimelik sözlük; tf-idf ve L1 skoru; 30 kareden eski adaylar arasında en benzer kare; yer gerçeğiyle denetim (< 10 cm ve < 10°).
9. ORB-SLAM3 dosyası verilirse aynı ölçüm.

```
"""Ders 0024 — Görsel SLAM ve ORB-SLAM3: Umeyama hizalaması, ATE ve RPE.

Bölümler:
  1. Elle örnek: Umeyama adımları; kare örneğinde ATE; doğru üzerinde ATE ve RPE
  2. Umeyama doğrulaması: rastgele Sim(3), gürültü, yansıma; pycolmap ve OpenCV ile karşılaştırma
  3. Sentetik kayma: öteleme ve yön gürültüsünde ATE ve RPE'nin uzunlukla büyümesi
  4. Sentetik döngü kapatma: ölçek kayması; SE(3) ve Sim(3) poz grafı
  5. TUM fr1_xyz: ilk 200 kare, yer gerçeği ve derinlik zaman eşlemesi
  6. Görsel odometri (ORB + esas matris + PnP): tek kamera ve RGB-D; sabit hız modeli; ana kare
  7. Değerlendirme: Sim(3) / SE(3) hizalama, ATE, RPE, pencere ölçeği (ölçek kayması)
  8. Kelime torbası ile yer tanıma (küçük, düz sözlük; DBoW2 fikri)
  9. ORB-SLAM3 çıktısı (TUM biçimi) verilirse aynı ölçüm: python 0024_slam_degerlendirme.py <yorunge.txt> [mono|rgbd]
ORB-SLAM3 bu makinede çalıştırılmadı (Windows paketi yok); yerine 6. bölümdeki OpenCV görsel odometrisi ölçülür.
Yalnız CPU. Tohum sabit.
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
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf
KOK = Path(__file__).resolve().parent.parent
TUM = KOK / "veri" / "tum" / "rgbd_dataset_freiburg1_xyz"
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
cv2.setRNGSeed(0)
TUM_ADRES = "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz"

# TUM fr1 RGB kamerası (TUM file_formats sayfası)
K = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])
DIST = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])
DERINLIK_OLCEK = 5000.0                    # TUM: derinlik PNG değeri / 5000 = metre


def baslik(metin):
    print(f"\n=== {metin} ===")


# ---------------------------------------------------------------- hizalama ve hata
def umeyama(P, Q, olcek=True):
    """Q ~ s R P + t. P: tahmin (n x 3), Q: yer gerçeği (n x 3).
    Dönüş: s, R, t ve ara sonuçlar (Sigma'nın tekil değerleri d, S)."""
    n = len(P)
    mp, mq = P.mean(0), Q.mean(0)
    Pc, Qc = P - mp, Q - mq
    sp2 = (Pc ** 2).sum() / n                          # sigma_p^2
    Sigma = Qc.T @ Pc / n                              # (1/n) sum q~ p~^T
    U, d, Vt = np.linalg.svd(Sigma)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:       # yansımayı önle
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(d) @ S) / sp2 if olcek else 1.0
    t = mq - s * R @ mp
    return s, R, t, dict(mp=mp, mq=mq, sp2=sp2, sq2=(Qc ** 2).sum() / n, Sigma=Sigma, U=U, d=d, Vt=Vt, S=S)


def ate(P, Q, olcek=True):
    """Mutlak yörünge hatası (RMSE) ve hizalama."""
    s, R, t, _ = umeyama(P, Q, olcek)
    artik = Q - (s * P @ R.T + t)
    return np.sqrt((artik ** 2).sum(1).mean()), s, R, t, np.linalg.norm(artik, axis=1)


def rpe(Tq, Tp, adim, s=1.0):
    """Göreli poz hatası. Tq, Tp: (n, 4, 4) kameradan dünyaya pozlar (yer gerçeği, tahmin).
    Tahminin öteleme kısmı s ile ölçeklenir. Dönüş: öteleme RMSE ve ortalama dönme hatası (derece)."""
    Tp = Tp.copy()
    Tp[:, :3, 3] *= s
    et, er = [], []
    for i in range(len(Tq) - adim):
        dq = np.linalg.inv(Tq[i]) @ Tq[i + adim]
        dp = np.linalg.inv(Tp[i]) @ Tp[i + adim]
        E = np.linalg.inv(dq) @ dp
        et.append(np.linalg.norm(E[:3, 3]))
        er.append(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1))))
    et, er = np.array(et), np.array(er)
    return np.sqrt((et ** 2).mean()), er.mean(), et


def poz(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def aci(Ra, Rb):
    """İki dönme arasındaki açı (derece). arccos yerine eksen-açı büyüklüğü: küçük açıda da doğru."""
    return np.degrees(Rotation.from_matrix(Ra @ Rb.T).magnitude())


# ================================================================ 1. elle örnek
baslik("1. Elle örnek")
Rz90 = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
P = np.array([[0.0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]])
Q = 2 * P @ Rz90.T + np.array([1.0, 2, 3])
s, R, t, a = umeyama(P, Q)
print("1a) Q = 2 Rz90 P + (1, 2, 3)")
print("Q =\n", Q)
print("mu_p =", a["mp"], " mu_q =", a["mq"], " sigma_p^2 =", a["sp2"], " sigma_q^2 =", a["sq2"])
print("Sigma =\n", a["Sigma"])
print("tekil değerler d =", a["d"], " det(U) det(V) =", round(np.linalg.det(a["U"]) * np.linalg.det(a["Vt"]), 6))
print("S = diag", np.diag(a["S"]))
print("R =\n", R)
print(f"s = {s:.6f}   t = {t}")

print("\n1b) Kare: gerçek = tahmin, köşegen noktalar 1,1 ve 0,9 kat uzakta")
Pk = np.array([[1.0, 1, 0], [1, -1, 0], [-1, -1, 0], [-1, 1, 0]])
Qk = Pk * np.array([[1.1], [0.9], [1.1], [0.9]])
hata, s, R, t, artik = ate(Pk, Qk)
_, _, _, a = umeyama(Pk, Qk)
print("Sigma =\n", a["Sigma"])
print("d =", a["d"], " sigma_p^2 =", a["sp2"], f" sigma_q^2 = {a['sq2']:.4f}")
print(f"s = {s:.6f}   R = I mi: {np.allclose(R, np.eye(3))}   t = {t}")
print("nokta artıkları =", artik)
e2 = a["sq2"] - np.trace(np.diag(a["d"]) @ a["S"]) ** 2 / a["sp2"]
print(f"ATE = {hata:.6f}   formül sqrt(sigma_q^2 - tr(DS)^2/sigma_p^2) = {np.sqrt(e2):.6f}")

print("\n1c) Doğru üzerinde yürüyüş: gerçek adımlar 1, 1, 1; tahmin adımları 1, 1,2, 1")
xq = np.array([0.0, 1, 2, 3])
xp = np.array([0.0, 1, 2.2, 3.2])
Pl = np.c_[xp, 0 * xp, 0 * xp]
Ql = np.c_[xq, 0 * xq, 0 * xq]
Tq = np.array([poz(np.eye(3), q) for q in Ql])
Tp = np.array([poz(np.eye(3), p) for p in Pl])
r_t, r_r, et = rpe(Tq, Tp, 1)
print("RPE (adım 1) öteleme hataları =", et, f" RMSE = {r_t:.4f}")
h3, s3, R3, t3, art3 = ate(Pl, Ql, olcek=False)
print(f"ATE SE(3) = {h3:.4f}  artıklar = {art3}")
h7, s7, R7, t7, art7 = ate(Pl, Ql, olcek=True)
print(f"ATE Sim(3) = {h7:.4f}  s = {s7:.5f}  artıklar = {art7}")
print("Sigma'nın tekil değerleri:", umeyama(Pl, Ql, False)[3]["d"], "-> rank 1; R doğru çevresinde belirsiz; det R =",
      round(np.linalg.det(R3), 6))

# ================================================================ 2. doğrulama
baslik("2. Umeyama doğrulaması ve karşılaştırma")
rng = np.random.default_rng(0)
n = 100
P = rng.normal(size=(n, 3)) * np.array([3, 2, 1])
R_g = Rotation.random(random_state=0).as_matrix()
s_g, t_g = 0.7, np.array([1.0, -2, 0.5])
Q = s_g * P @ R_g.T + t_g
s, R, t, _ = umeyama(P, Q)
es, er, et_ = abs(s - s_g), aci(R, R_g), np.linalg.norm(t - t_g)
print(f"gürültüsüz: |s - s_g| = {es:.2e}, dönme hatası = {er:.2e} derece, |t - t_g| = {et_:.2e}")
print("eşikler 1e-9 (s, t), 1e-6 derece (R):", es < 1e-9 and er < 1e-6 and et_ < 1e-9)

Qn = Q + rng.normal(0, 0.01, Q.shape)
hata, s, R, t, _ = ate(P, Qn)
print(f"gürültü sigma = 0.01: s = {s:.5f}, dönme hatası = {aci(R, R_g):.4f} derece, "
      f"ATE = {hata:.5f} (beklenen yaklaşık sigma*sqrt(3*(n-7)/n) = {0.01 * np.sqrt(3 * (n - 7) / n):.5f})")

A_biz = np.c_[s * R, t]
sim = __import__("pycolmap").estimate_sim3d(P, Qn)
A_pc = sim.matrix()
A_cv, s_cv = cv2.estimateAffine3D(P, Qn, force_rotation=True)
A_cv = np.c_[s_cv * A_cv[:, :3], A_cv[:, 3]]
print(f"pycolmap.estimate_sim3d farkı (en büyük eleman) = {np.abs(A_biz - A_pc).max():.2e}")
print(f"cv2.estimateAffine3D(force_rotation=True) farkı = {np.abs(A_biz - A_cv).max():.2e}")
print("eşik 1e-9 altında:", np.abs(A_biz - A_pc).max() < 1e-9 and np.abs(A_biz - A_cv).max() < 1e-9)

# yansıma durumu: Q, P'nin ayna görüntüsü
M = np.diag([1.0, 1, -1])
Qy = 0.7 * P @ (R_g @ M).T + t_g + rng.normal(0, 0.01, P.shape)
_, _, _, a = umeyama(P, Qy)
R_naif = a["U"] @ a["Vt"]
print(f"yansıma: det(U)det(V) = {np.linalg.det(a['U']) * np.linalg.det(a['Vt']):+.0f}; "
      f"naif R = U V^T için det = {np.linalg.det(R_naif):+.3f}")
s, R, t, _ = umeyama(P, Qy)
print(f"S düzeltmeli R: det = {np.linalg.det(R):+.3f}, ATE = {ate(P, Qy)[0]:.4f}  (dönmeyle aynayı açıklayamaz)")

# asimetri
Qn2 = Q + rng.normal(0, 0.3, Q.shape)
s_pq = umeyama(P, Qn2)[0]
s_qp = umeyama(Qn2, P)[0]
print(f"yön asimetrisi (gürültü 0,3): s(P->Q) = {s_pq:.4f}, 1/s(Q->P) = {1 / s_qp:.4f}, çarpım = {s_pq * s_qp:.4f}")

# ================================================================ 3. sentetik kayma
baslik("3. Sentetik kayma: ATE ve RPE")


def sentetik_yorunge(n, rng, sig_t=0.0, sig_r=0.0, olcek_kayma=0.0):
    """Düz ilerleyen gerçek yörünge (adım 0,05 m, x yönü, hafif dalga) ve gürültülü odometri zinciri.
    sig_t: adım başına öteleme gürültüsü (m), sig_r: adım başına dönme gürültüsü (derece),
    olcek_kayma: adım başına log-ölçek rastgele yürüyüş std."""
    Tg = [np.eye(4)]
    for k in range(n - 1):
        d = poz(Rotation.from_rotvec([0, 0, 0.02 * np.sin(k / 15)]).as_matrix(), [0.05, 0, 0])
        Tg.append(Tg[-1] @ d)
    Tg = np.array(Tg)
    Te = [np.eye(4)]
    lam = 1.0
    for k in range(n - 1):
        d = np.linalg.inv(Tg[k]) @ Tg[k + 1]
        lam *= np.exp(rng.normal(0, olcek_kayma)) if olcek_kayma else 1.0
        dn = d.copy()
        dn[:3, :3] = Rotation.from_rotvec(np.radians(rng.normal(0, sig_r, 3))).as_matrix() @ d[:3, :3]
        dn[:3, 3] = lam * d[:3, 3] + rng.normal(0, sig_t, 3)
        Te.append(Te[-1] @ dn)
    return Tg, np.array(Te)


print("öteleme gürültüsü 2 mm/adım, dönme gürültüsü 0,1 derece/adım; 20 tekrarın ortalaması")
print(f"{'uzunluk':>8s} {'ATE SE(3) m':>12s} {'RPE(1) m':>10s} {'RPE(1) derece':>14s}")
kayma_tablo = []
for n_ in (50, 100, 200, 400, 800):
    a_l, r_l, rr_l = [], [], []
    for tekrar in range(20):
        Tg, Te = sentetik_yorunge(n_, np.random.default_rng(100 + tekrar), 0.002, 0.1)
        a_l.append(ate(Te[:, :3, 3], Tg[:, :3, 3], olcek=False)[0])
        r_t, r_r, _ = rpe(Tg, Te, 1)
        r_l.append(r_t)
        rr_l.append(r_r)
    kayma_tablo.append((n_, np.mean(a_l), np.mean(r_l)))
    print(f"{n_:8d} {np.mean(a_l):12.4f} {np.mean(r_l):10.4f} {np.mean(rr_l):14.4f}")
kt = np.array(kayma_tablo)
egim = np.polyfit(np.log(kt[:, 0]), np.log(kt[:, 1]), 1)[0]
print(f"log ATE - log uzunluk eğimi = {egim:.2f} (yalnız öteleme gürültüsünde 0,5; yön gürültüsü baskınsa 1,5'e yaklaşır)")

Tg, Te = sentetik_yorunge(400, np.random.default_rng(7), 0.0, 0.0, olcek_kayma=0.01)
h_se3 = ate(Te[:, :3, 3], Tg[:, :3, 3], olcek=False)[0]
h_sim3, s_sim3 = ate(Te[:, :3, 3], Tg[:, :3, 3], olcek=True)[:2]
print(f"yalnız ölçek kayması (log-ölçek std 0,01/adım, 400 adım): ATE SE(3) = {h_se3:.3f} m, "
      f"ATE Sim(3) = {h_sim3:.3f} m (s = {s_sim3:.3f}); tek ölçek kaymayı silmez")
sentetik_sk = (Tg, Te)

# ================================================================ 4. döngü kapatma
baslik("4. Sentetik döngü kapatma: SE(3) ve Sim(3) poz grafı")


def sim_carp(a, b):
    """(s, R, t) benzerlikleri: a b. x -> s R x + t."""
    return (a[0] * b[0], a[1] @ b[1], a[0] * a[1] @ b[2] + a[2])


def sim_ters(a):
    return (1 / a[0], a[1].T, -(a[1].T @ a[2]) / a[0])


N_D = 80
aci_d = np.linspace(0, 2 * np.pi, N_D, endpoint=False)
gercek = [(1.0, Rotation.from_rotvec([0, 0, f + np.pi / 2]).as_matrix(),
           np.array([2 * np.cos(f), 2 * np.sin(f), 0.0])) for f in aci_d]
lam = np.exp(-0.006 * np.arange(N_D))                 # yerel ölçek düzenli küçülüyor (son düğümde 0,62)
rng = np.random.default_rng(3)
olcum = []                                            # (i, j, Z_ij)
for i in range(N_D - 1):
    Z = sim_carp(sim_ters(gercek[i]), gercek[i + 1])  # gerçek göreli hareket (s = 1)
    Rn = Rotation.from_rotvec(np.radians(rng.normal(0, 0.3, 3))).as_matrix()
    olcum.append((i, i + 1, (1.0, Rn @ Z[1], lam[i] * Z[2])))   # tek kamera: öteleme yerel ölçekte, s = 1 sanılır
# döngü: son düğümden ilk düğüme; 3B-3B eşleşmeden gelen Sim(3) (ölçek oranı gözlenir)
Zl = sim_carp(sim_ters(gercek[-1]), gercek[0])
olcum.append((N_D - 1, 0, (lam[-1] / lam[0], Zl[1], lam[-1] * Zl[2])))

# ölü hesap (yalnız odometri)
olu = [gercek[0]]
for i, j, Z in olcum[:-1]:
    olu.append(sim_carp(olu[-1], Z))


def paket_ac(x):
    x = x.reshape(-1, 7)
    return [(np.exp(v[6]), Rotation.from_rotvec(v[:3]).as_matrix(), v[3:6]) for v in x]


def artiklar(x, sim3):
    dugum = [gercek[0]] + paket_ac(x)                 # düğüm 0 sabit (ayar serbestliği)
    r = []
    for i, j, Z in olcum:
        if not sim3:
            Z = (1.0, Z[1], Z[2])                     # SE(3): ölçek oranı yok sayılır
        E = sim_carp(sim_ters(Z), sim_carp(sim_ters(dugum[i]), dugum[j]))
        r.append(np.r_[Rotation.from_matrix(E[1]).as_rotvec(), E[2], np.log(E[0]) * (1 if sim3 else 0)])
    return np.concatenate(r)


def baslangic(dugumler, sim3):
    return np.concatenate([np.r_[Rotation.from_matrix(d[1]).as_rotvec(), d[2], 0.0 if not sim3 else np.log(d[0])]
                           for d in dugumler[1:]])


def seyreklik():
    A = lil_matrix((7 * len(olcum), 7 * (N_D - 1)), dtype=int)
    for e, (i, j, _) in enumerate(olcum):
        for k in (i, j):
            if k > 0:
                A[7 * e:7 * e + 7, 7 * (k - 1):7 * k] = 1
    return A


sonuc = {}
for ad, sim3 in (("SE(3)", False), ("Sim(3)", True)):
    x0 = baslangic(olu, sim3)
    t0 = time.perf_counter()
    if sim3:
        r = least_squares(artiklar, x0, args=(True,), jac_sparsity=seyreklik(), method="trf", x_scale="jac")
    else:
        # SE(3): ölçek değişkeni log s = 0'da sabit; yalnız 6 bileşen optimize edilir
        def art6(y):
            return artiklar(np.c_[y.reshape(-1, 6), np.zeros(N_D - 1)].ravel(), False)
        A6 = seyreklik().tocsr()[:, [c for c in range(7 * (N_D - 1)) if c % 7 != 6]]
        r = least_squares(art6, x0.reshape(-1, 7)[:, :6].ravel(), jac_sparsity=A6, method="trf", x_scale="jac")
        r.x = np.c_[r.x.reshape(-1, 6), np.zeros(N_D - 1)].ravel()
    sonuc[ad] = [gercek[0]] + paket_ac(r.x)
    print(f"{ad} poz grafı: {r.nfev} değerlendirme, {time.perf_counter() - t0:.2f} s")
Pg = np.array([g[2] for g in gercek])
for ad, d in (("ölü hesap", olu), ("SE(3) grafı", sonuc["SE(3)"]), ("Sim(3) grafı", sonuc["Sim(3)"])):
    Pe = np.array([v[2] for v in d])
    print(f"{ad:13s}: doğrudan konum RMSE = {np.sqrt(((Pe - Pg) ** 2).sum(1).mean()):.3f} m, "
          f"ATE Sim(3) = {ate(Pe, Pg)[0]:.3f} m, son-ilk açıklık = {np.linalg.norm(Pe[-1] - Pe[0]):.3f} m")
s_kestirim = np.array([v[0] for v in sonuc["Sim(3)"]])
print(f"Sim(3) grafının düğüm ölçekleri: ilk {s_kestirim[0]:.3f}, orta {s_kestirim[N_D // 2]:.3f}, "
      f"son {s_kestirim[-1]:.3f} (gerçek 1/lambda: {1 / lam[N_D // 2]:.3f}, {1 / lam[-1]:.3f})")
dongu = (Pg, np.array([v[2] for v in olu]), np.array([v[2] for v in sonuc["SE(3)"]]),
         np.array([v[2] for v in sonuc["Sim(3)"]]))

# ================================================================ 5. TUM verisi
baslik("5. TUM fr1_xyz: ilk 200 kare")
if not (TUM / "rgb.txt").exists():
    print(f"{TUM} yok. İndir ve aç: {TUM_ADRES}")
    sys.exit(1)


def oku_liste(yol):
    satir = [l.split() for l in open(yol, encoding="utf-8") if not l.startswith("#") and l.strip()]
    return np.array([float(s[0]) for s in satir]), [s[1:] for s in satir]


def eslestir(ta, tb, esik=0.02):
    """ta'daki her zamana tb'deki en yakını; |fark| < esik değilse -1."""
    j = np.clip(np.searchsorted(tb, ta), 1, len(tb) - 1)
    j = np.where(np.abs(tb[j - 1] - ta) < np.abs(tb[j] - ta), j - 1, j)
    return np.where(np.abs(tb[j] - ta) < esik, j, -1)


t_rgb, rgb_ad = oku_liste(TUM / "rgb.txt")
t_der, der_ad = oku_liste(TUM / "depth.txt")
t_gt, gt_deg = oku_liste(TUM / "groundtruth.txt")
gt_deg = np.array(gt_deg, float)
N_KARE = 200
t_rgb, rgb_ad = t_rgb[:N_KARE], rgb_ad[:N_KARE]
j_gt = eslestir(t_rgb, t_gt)
j_der = eslestir(t_rgb, t_der)
print(f"kare: {N_KARE}, süre {t_rgb[-1] - t_rgb[0]:.2f} s, yer gerçeği eşleşen {np.sum(j_gt >= 0)}, "
      f"derinlik eşleşen {np.sum(j_der >= 0)}")
print(f"en büyük zaman farkı: yer gerçeği {np.max(np.abs(t_gt[j_gt] - t_rgb)) * 1000:.1f} ms, "
      f"derinlik {np.max(np.abs(t_der[j_der] - t_rgb)) * 1000:.1f} ms")
T_gt = np.array([poz(Rotation.from_quat(g[3:7]).as_matrix(), g[:3]) for g in gt_deg[j_gt]])  # TUM: qx qy qz qw
yol_uzun = np.linalg.norm(np.diff(T_gt[:, :3, 3], axis=0), axis=1).sum()
print(f"yer gerçeği yol uzunluğu {yol_uzun:.3f} m, toplam dönme "
      f"{aci(T_gt[0, :3, :3], T_gt[-1, :3, :3]):.2f} derece (ilk-son)")

# ================================================================ 6. görsel odometri
baslik("6. Görsel odometri: ORB + esas matris + PnP")
orb_genis = cv2.ORB_create(3000, scaleFactor=1.2, nlevels=8, fastThreshold=12)


def izgara_orb(img, N=1000, sut=8, sat=6):
    """Izgara: her hücreden en güçlü ceil(N/48) nokta (Ders 0010'daki ORB-SLAM yaklaşımı)."""
    kp = orb_genis.detect(img, None)
    h, w = img.shape
    hucre = np.array([min(int(k.pt[1] * sat / h), sat - 1) * sut + min(int(k.pt[0] * sut / w), sut - 1) for k in kp])
    yanit = np.array([k.response for k in kp])
    kota = -(-N // (sut * sat))
    tut = []
    for h_ in np.unique(hucre):
        idx = np.where(hucre == h_)[0]
        tut += list(idx[np.argsort(-yanit[idx])][:kota])
    tut = sorted(tut, key=lambda i: -yanit[i])[:N]
    kp, des = orb_genis.compute(img, [kp[i] for i in tut])
    return kp, des


def hucre_doluluk(kp, sut=8, sat=6, h=480, w=640):
    return len({min(int(k.pt[1] * sat / h), sat - 1) * sut + min(int(k.pt[0] * sut / w), sut - 1) for k in kp})


t0 = time.perf_counter()
kareler = []
for i in range(N_KARE):
    img = cv2.imread(str(TUM / rgb_ad[i][0]), cv2.IMREAD_GRAYSCALE)
    kp, des = izgara_orb(img)
    ham = np.array([k.pt for k in kp], np.float32)
    duz = cv2.undistortPoints(ham.reshape(-1, 1, 2), K, DIST, P=K).reshape(-1, 2)
    der = cv2.imread(str(TUM / der_ad[j_der[i]][0]), cv2.IMREAD_UNCHANGED).astype(np.float64) / DERINLIK_OLCEK
    z = der[np.clip(np.round(ham[:, 1]).astype(int), 0, 479), np.clip(np.round(ham[:, 0]).astype(int), 0, 639)]
    kareler.append(dict(kp=duz, des=des, z=z, seviye=np.array([k.octave for k in kp])))
sure_orb = (time.perf_counter() - t0) / N_KARE * 1000
kp_v = cv2.ORB_create(1000).detect(cv2.imread(str(TUM / rgb_ad[0][0]), cv2.IMREAD_GRAYSCALE), None)
kp_g, _ = izgara_orb(cv2.imread(str(TUM / rgb_ad[0][0]), cv2.IMREAD_GRAYSCALE))
print(f"kare 0: varsayılan ORB(1000) dolu hücre {hucre_doluluk(kp_v)}/48; ızgaralı ORB dolu hücre {hucre_doluluk(kp_g)}/48")
print(f"okuma + ORB + bozulma giderme: kare başına {sure_orb:.1f} ms; ortalama nokta {np.mean([len(k['kp']) for k in kareler]):.0f}; "
      f"geçerli derinlikli oran {np.mean([np.mean(k['z'] > 0) for k in kareler]):.3f}")

bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


def hamming_matris(A, B):
    a64 = np.ascontiguousarray(A).view(np.uint64)
    b64 = np.ascontiguousarray(B).view(np.uint64)
    return np.bitwise_count(a64[:, None, :] ^ b64[None, :, :]).sum(-1)


def izdus(T_cw, X):
    Xc = X @ T_cw[:3, :3].T + T_cw[:3, 3]
    u = Xc @ K.T
    return u[:, :2] / u[:, 2:3], Xc[:, 2]


def yonlendirilmis_arama(T_tahmin, harita_X, harita_des, kare, yaricap, esik_ham=60):
    """Sabit hız tahminiyle harita noktalarını izdüşür; yarıçap içindeki en yakın Hamming eşleşme."""
    u, z = izdus(T_tahmin, harita_X)
    gor = (z > 0.05) & (u[:, 0] >= 0) & (u[:, 0] < 640) & (u[:, 1] >= 0) & (u[:, 1] < 480)
    gi = np.where(gor)[0]
    if len(gi) == 0:
        return np.zeros(0, int), np.zeros(0, int), gor
    D = hamming_matris(harita_des[gi], kare["des"]).astype(float)
    uz = np.linalg.norm(u[gi][:, None, :] - kare["kp"][None, :, :], axis=2)
    D[uz > yaricap] = np.inf
    j = D.argmin(1)
    iyi = D[np.arange(len(gi)), j] <= esik_ham
    hi, kj, dd = gi[iyi], j[iyi], D[np.arange(len(gi)), j][iyi]
    sira = np.argsort(dd)                                  # bir kare noktası bir kez kullanılır
    _, ilk = np.unique(kj[sira], return_index=True)
    sec = sira[ilk]
    return hi[sec], kj[sec], gor


def pnp(T_tahmin, X, u):
    rv, _ = cv2.Rodrigues(T_tahmin[:3, :3])
    ok, rv, tv, ic = cv2.solvePnPRansac(X, u, K, None, rv.copy(), T_tahmin[:3, 3].reshape(3, 1).copy(),
                                        useExtrinsicGuess=True, iterationsCount=200, reprojectionError=3.0,
                                        confidence=0.999, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or ic is None or len(ic) < 15:
        return None, np.zeros(0, int)
    ic = ic.ravel()
    rv, tv = cv2.solvePnPRefineLM(X[ic], u[ic], K, None, rv, tv)
    return poz(cv2.Rodrigues(rv)[0], tv.ravel()), ic


def ucgenle(T1, T2, u1, u2):
    P1, P2 = K @ T1[:3], K @ T2[:3]
    Xh = cv2.triangulatePoints(P1, P2, u1.T.astype(float), u2.T.astype(float))
    X = (Xh[:3] / Xh[3]).T
    v1, z1 = izdus(T1, X)
    v2, z2 = izdus(T2, X)
    c1, c2 = -T1[:3, :3].T @ T1[:3, 3], -T2[:3, :3].T @ T2[:3, 3]
    r1, r2 = X - c1, X - c2
    cos_a = np.sum(r1 * r2, 1) / (np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1) + 1e-12)
    iyi = ((z1 > 0) & (z2 > 0) & (np.linalg.norm(v1 - u1, axis=1) < 2.0) & (np.linalg.norm(v2 - u2, axis=1) < 2.0)
           & (cos_a < np.cos(np.radians(1.0))))           # paralaks açısı > 1 derece
    return X, iyi


def odometri(kip):
    """kip: 'mono' ya da 'rgbd'. Dönüş: T_cw listesi (kare başına), ana kare indisleri, istatistik."""
    T = [None] * N_KARE
    ist = dict(ic=[], sure=[], kayip=0, genis=0)
    if kip == "rgbd":
        k0 = kareler[0]
        g = (k0["z"] > 0.1) & (k0["z"] < 5)
        Xn = cv2.undistortPoints(k0["kp"][g].reshape(-1, 1, 2), K, None).reshape(-1, 2)  # K^-1 u
        harita_X = np.c_[Xn, np.ones(len(Xn))] * k0["z"][g][:, None]
        harita_des = k0["des"][g]
        T[0] = np.eye(4)
        bas = 1
        ana = [0]
    else:
        k0 = kareler[0]
        for j in range(5, 60):                           # başlangıç: yeterli paralaks
            m = bf.match(k0["des"], kareler[j]["des"])
            i1 = np.array([x.queryIdx for x in m])
            i2 = np.array([x.trainIdx for x in m])
            u1, u2 = k0["kp"][i1], kareler[j]["kp"][i2]
            if np.median(np.linalg.norm(u1 - u2, axis=1)) < 20:
                continue
            E, mk = cv2.findEssentialMat(u1, u2, K, cv2.RANSAC, 0.999, 1.0)
            _, R, t, mk = cv2.recoverPose(E, u1, u2, K, mask=mk)
            mk = mk.ravel() > 0
            T1, T2 = np.eye(4), poz(R, t.ravel())
            X, iyi = ucgenle(T1, T2, u1[mk], u2[mk])
            if iyi.sum() >= 100:
                break
        print(f"  tek kamera başlangıcı: kare 0 ve kare {j}; medyan kayma "
              f"{np.median(np.linalg.norm(u1 - u2, axis=1)):.1f} px; E iç değer {mk.sum()}, üçgenlenen {iyi.sum()}")
        harita_X = X[iyi]
        harita_des = kareler[j]["des"][i2[mk][iyi]]
        T[0], T[j] = T1, T2
        # aradaki kareler PnP ile
        for i in range(1, j):
            hi, kj, _ = yonlendirilmis_arama(T[i - 1], harita_X, harita_des, kareler[i], 80)
            Ti, ic = pnp(T[i - 1], harita_X[hi], kareler[i]["kp"][kj].astype(float))
            T[i] = Ti if Ti is not None else T[i - 1]
        bas = j + 1
        ana = [0, j]
    gorulen = np.zeros(len(harita_X))
    bulunan = np.zeros(len(harita_X))
    dogum = np.full(len(harita_X), len(ana))
    ref_ic = None
    son_ana = ana[-1]
    for i in range(bas, N_KARE):
        t0 = time.perf_counter()
        V = T[i - 1] @ np.linalg.inv(T[i - 2]) if i >= 2 and T[i - 2] is not None else np.eye(4)
        T_tah = V @ T[i - 1]                              # sabit hız modeli
        hi, kj, gor = yonlendirilmis_arama(T_tah, harita_X, harita_des, kareler[i], 15)
        if len(hi) < 50:                                  # az eşleşme: pencereyi büyüt
            hi, kj, gor = yonlendirilmis_arama(T_tah, harita_X, harita_des, kareler[i], 60)
            ist["genis"] += 1
        Ti, ic = pnp(T_tah, harita_X[hi], kareler[i]["kp"][kj].astype(float))
        if Ti is None:
            ist["kayip"] += 1
            T[i] = T_tah
            ist["ic"].append(0)
            continue
        T[i] = Ti
        gorulen[gor] += 1
        bulunan[hi[ic]] += 1
        harita_des[hi[ic]] = kareler[i]["des"][kj[ic]]    # tanımlayıcıyı son gözlemle güncelle
        n_ic = len(ic)
        ist["ic"].append(n_ic)
        if ref_ic is None:
            ref_ic = n_ic
        # ana kare kararı: referansın %90'ından az nokta ya da 20 kare geçti
        if n_ic < 0.9 * ref_ic or i - son_ana >= 20:
            kullanilan = np.zeros(len(kareler[i]["kp"]), bool)
            kullanilan[kj[ic]] = True
            if kip == "rgbd":
                k = kareler[i]
                g = (~kullanilan) & (k["z"] > 0.1) & (k["z"] < 5)
                Xn = cv2.undistortPoints(k["kp"][g].reshape(-1, 1, 2), K, None).reshape(-1, 2)
                Xc = np.c_[Xn, np.ones(len(Xn))] * k["z"][g][:, None]
                Twc = np.linalg.inv(Ti)
                yeni_X = Xc @ Twc[:3, :3].T + Twc[:3, 3]
                yeni_des = k["des"][g]
            else:
                ka = kareler[son_ana]
                m = bf.match(ka["des"], kareler[i]["des"][~kullanilan])
                bos = np.where(~kullanilan)[0]
                i1 = np.array([x.queryIdx for x in m if x.distance < 50], int)
                i2 = bos[np.array([x.trainIdx for x in m if x.distance < 50], int)]
                X, iyi = ucgenle(T[son_ana], Ti, ka["kp"][i1], kareler[i]["kp"][i2])
                yeni_X, yeni_des = X[iyi], kareler[i]["des"][i2[iyi]]
            # yeni noktaları ekle; yakın zamanda doğmuş ve az bulunan noktaları sil
            sil = (dogum <= len(ana) - 2) & (gorulen > 0) & (bulunan / np.maximum(gorulen, 1) < 0.25)
            harita_X = np.r_[harita_X[~sil], yeni_X]
            harita_des = np.r_[harita_des[~sil], yeni_des]
            gorulen = np.r_[gorulen[~sil], np.zeros(len(yeni_X))]
            bulunan = np.r_[bulunan[~sil], np.zeros(len(yeni_X))]
            dogum = np.r_[dogum[~sil], np.full(len(yeni_X), len(ana) + 1)]
            ana.append(i)
            son_ana = i
            ref_ic = None
        ist["sure"].append((time.perf_counter() - t0) * 1000)
    ist["harita"] = len(harita_X)
    return np.array(T), ana, ist


sonuc_vo = {}
for kip in ("mono", "rgbd"):
    t0 = time.perf_counter()
    T_cw, ana, ist = odometri(kip)
    T_wc = np.array([np.linalg.inv(x) for x in T_cw])
    sonuc_vo[kip] = (T_wc, ana)
    print(f"  {kip}: ana kare {len(ana)}, harita noktası {ist['harita']}, kayıp kare {ist['kayip']}, "
          f"geniş arama {ist['genis']}, medyan PnP iç değer {np.median(ist['ic']):.0f}, "
          f"izleme medyan {np.median(ist['sure']):.1f} ms/kare, toplam {time.perf_counter() - t0:.1f} s")
    with open(CIKTI / f"0024_vo_{kip}.txt", "w", encoding="utf-8") as f:   # TUM biçimi: t tx ty tz qx qy qz qw
        for ts, Tw in zip(t_rgb, T_wc):
            q = Rotation.from_matrix(Tw[:3, :3]).as_quat()
            f.write(f"{ts:.6f} " + " ".join(f"{v:.6f}" for v in (*Tw[:3, 3], *q)) + "\n")

# ================================================================ 7. değerlendirme
baslik("7. Değerlendirme: ATE ve RPE")


def degerlendir(ad, t_est, T_est, olcek, yaz=True):
    """t_est: zaman damgaları, T_est: (n, 4, 4) kameradan dünyaya. Yer gerçeğiyle zaman eşlemesi yapılır."""
    j = eslestir(t_est, t_gt)
    g = j >= 0
    Tq = np.array([poz(Rotation.from_quat(x[3:7]).as_matrix(), x[:3]) for x in gt_deg[j[g]]])
    Tp = T_est[g]
    h, s, R, t, art = ate(Tp[:, :3, 3], Tq[:, :3, 3], olcek)
    # RPE: tahmini hizalama ölçeğiyle ölçekle (dönme ve öteleme göreli olduğu için R, t gerekmez)
    adim_1s = max(1, int(round(1.0 / np.median(np.diff(t_est[g])))))
    r1 = rpe(Tq, Tp, 1, s)
    rs = rpe(Tq, Tp, adim_1s, s)
    if yaz:
        print(f"{ad:22s}: n = {g.sum():3d}, hizalama {'Sim(3)' if olcek else 'SE(3)'}, s = {s:.4f}, "
              f"ATE RMSE = {h * 100:.2f} cm (medyan {np.median(art) * 100:.2f}, en çok {art.max() * 100:.2f}); "
              f"RPE(1 kare) = {r1[0] * 100:.2f} cm / {r1[1]:.3f} derece; "
              f"RPE({adim_1s} kare = 1 s) = {rs[0] * 100:.2f} cm / {rs[1]:.3f} derece")
    return h, s, art, Tq, Tp


T_mono, ana_mono = sonuc_vo["mono"]
T_rgbd, ana_rgbd = sonuc_vo["rgbd"]
h_m, s_m, art_m, Tq_m, Tp_m = degerlendir("tek kamera", t_rgb, T_mono, True)
degerlendir("tek kamera (SE(3), yanlış)", t_rgb, T_mono, False)
h_r, s_r, art_r, Tq_r, Tp_r = degerlendir("RGB-D", t_rgb, T_rgbd, False)
s_r7 = degerlendir("RGB-D (Sim(3))", t_rgb, T_rgbd, True)[1]
degerlendir("tek kamera, ana kareler", t_rgb[ana_mono], T_mono[ana_mono], True)
print(f"RGB-D ölçek hatası |1 - s| = {abs(1 - s_r7):.4f}; tek kamerada s, VO birimini metreye çevirir (1 birim = {s_m * 100:.2f} cm)")
# dosyadan okuyarak aynı ölçüm (ORB-SLAM3 çıktısı da bu biçimde)


def oku_tum(yol):
    t_, d_ = oku_liste(yol)
    d_ = np.array(d_, float)
    return t_, np.array([poz(Rotation.from_quat(x[3:7]).as_matrix(), x[:3]) for x in d_])


t_dosya, T_dosya = oku_tum(CIKTI / "0024_vo_rgbd.txt")
h_dosya = degerlendir("RGB-D (dosyadan)", t_dosya, T_dosya, False, yaz=False)[0]
print(f"dosyadan okunan RGB-D yörüngesi ATE = {h_dosya * 100:.2f} cm (bellekteki ile fark {abs(h_dosya - h_r) * 100:.4f} cm)")

# pencere ölçeği: 40 karelik pencerelerde ayrı Sim(3)
print("40 karelik pencerelerde Sim(3) ölçeği (ölçek kayması):")
pencere = []
for b in range(0, N_KARE - 40 + 1, 20):
    sm = umeyama(Tp_m[b:b + 40, :3, 3], Tq_m[b:b + 40, :3, 3])[0]
    sr = umeyama(Tp_r[b:b + 40, :3, 3], Tq_r[b:b + 40, :3, 3])[0]
    pencere.append((b, sm, sr))
pencere = np.array(pencere)
print("  başlangıç kare :", " ".join(f"{int(b):6d}" for b in pencere[:, 0]))
print("  tek kamera s   :", " ".join(f"{v:6.3f}" for v in pencere[:, 1]))
print("  RGB-D s        :", " ".join(f"{v:6.3f}" for v in pencere[:, 2]))
print(f"  tek kamera s oranı en büyük/en küçük = {pencere[:, 1].max() / pencere[:, 1].min():.3f}; "
      f"RGB-D = {pencere[:, 2].max() / pencere[:, 2].min():.3f}")

# ================================================================ 8. yer tanıma
baslik("8. Kelime torbası ile yer tanıma")
rng = np.random.default_rng(0)
tum_des = np.concatenate([k["des"][rng.choice(len(k["des"]), 200, replace=False)] for k in kareler[::2]])
K_SOZ = 256


def k_cogunluk(D, k, yineleme, rng):
    """İkili k-ortanca (k-majority): atama Hamming ile, merkez bit çoğunluğu ile."""
    bit = np.unpackbits(D, axis=1)
    merkez = bit[rng.choice(len(bit), k, replace=False)]
    for _ in range(yineleme):
        etiket = hamming_matris(D, np.packbits(merkez, axis=1)).argmin(1)
        for w in range(k):
            uye = bit[etiket == w]
            if len(uye):
                merkez[w] = (uye.mean(0) > 0.5).astype(np.uint8)
    return np.packbits(merkez, axis=1)


t0 = time.perf_counter()
sozluk = k_cogunluk(tum_des, K_SOZ, 8, rng)
print(f"sözlük: {len(tum_des)} tanımlayıcı, {K_SOZ} kelime, {time.perf_counter() - t0:.1f} s")
sayim = np.zeros((N_KARE, K_SOZ))
for i, k in enumerate(kareler):
    w = hamming_matris(k["des"], sozluk).argmin(1)
    sayim[i] = np.bincount(w, minlength=K_SOZ)
n_w = (sayim > 0).sum(0)
idf = np.log(N_KARE / np.maximum(n_w, 1))
v = sayim / sayim.sum(1, keepdims=True) * idf          # tf-idf
v = v / np.abs(v).sum(1, keepdims=True)                # L1 normalleştirme
skor = 1 - 0.5 * np.abs(v[:, None, :] - v[None, :, :]).sum(2)
print(f"idf aralığı: {idf.min():.3f} - {idf.max():.3f}; hiç görülmeyen kelime {np.sum(n_w == 0)}")
konum = Tq_r[:, :3, 3]
uzak = np.linalg.norm(konum[:, None] - konum[None], axis=2)
bakis = np.array([[aci(Tq_r[a, :3, :3], Tq_r[b, :3, :3]) for b in range(N_KARE)] for a in range(N_KARE)])
dogru, toplam, uz_sec, uz_rast = 0, 0, [], []
for q in range(60, N_KARE):
    aday = np.arange(0, q - 30)                         # yakın zamanlı (kovizibl) kareler dışlanır
    b = aday[np.argmax(skor[q, aday])]
    toplam += 1
    dogru += (uzak[q, b] < 0.10) and (bakis[q, b] < 10)
    uz_sec.append(uzak[q, b])
    uz_rast.append(np.median(uzak[q, aday]))
print(f"sorgu kare 60-199, adaylar en az 30 kare eski: doğru yer (< 10 cm ve < 10 derece) {dogru}/{toplam}")
print(f"seçilen karenin medyan uzaklığı {np.median(uz_sec) * 100:.1f} cm; adayların medyan uzaklığı {np.median(uz_rast) * 100:.1f} cm")
print(f"skor: ardışık kareler medyan {np.median(np.diag(skor, 1)):.3f}; bütün çiftler medyan {np.median(skor):.3f}")

# ================================================================ 9. ORB-SLAM3 çıktısı
baslik("9. ORB-SLAM3 yörüngesi")
if len(sys.argv) > 1:
    t_o, T_o = oku_tum(sys.argv[1])
    kip = sys.argv[2] if len(sys.argv) > 2 else "mono"
    degerlendir(f"ORB-SLAM3 ({kip})", t_o, T_o, kip == "mono")
else:
    print("Dosya verilmedi. ORB-SLAM3 bu makinede çalıştırılmadı (Windows paketi yok).")
    print("Linux'ta üretilen CameraTrajectory.txt / KeyFrameTrajectory.txt ile: "
          "python 0024_slam_degerlendirme.py KeyFrameTrajectory.txt mono")

# ================================================================ şekiller
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
s_m_, R_m_, t_m_ = umeyama(Tp_m[:, :3, 3], Tq_m[:, :3, 3])[:3]
_, R_r_, t_r_ = umeyama(Tp_r[:, :3, 3], Tq_r[:, :3, 3], olcek=False)[:3]
hm = s_m_ * Tp_m[:, :3, 3] @ R_m_.T + t_m_
hr = Tp_r[:, :3, 3] @ R_r_.T + t_r_
g = Tq_m[:, :3, 3]
ax[0].plot(g[:, 0], g[:, 1], "k-", lw=2, label="yer gerçeği")
ax[0].plot(hr[:, 0], hr[:, 1], "-", color="tab:blue", label=f"RGB-D VO, SE(3) (ATE {h_r * 100:.1f} cm)")
ax[0].plot(hm[:, 0], hm[:, 1], "-", color="tab:orange", label=f"tek kamera VO, Sim(3) (ATE {h_m * 100:.1f} cm)")
ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("y (m)"); ax[0].axis("equal"); ax[0].legend(fontsize=8)
ax[0].set_title("TUM fr1_xyz, ilk 200 kare (kuşbakışı)")
ax[1].plot(t_rgb - t_rgb[0], art_r * 100, color="tab:blue", label="RGB-D")
ax[1].plot(t_rgb - t_rgb[0], art_m * 100, color="tab:orange", label="tek kamera")
ax[1].set_xlabel("zaman (s)"); ax[1].set_ylabel("hizalama sonrası konum hatası (cm)")
ax[1].legend(); ax[1].set_title("Kare başına mutlak hata")
fig.tight_layout(); fig.savefig(CIKTI / "0024_yorunge.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
ax[0].plot(pencere[:, 0], pencere[:, 1] / pencere[0, 1], "o-", color="tab:orange", label="tek kamera (ilk pencereye göre)")
ax[0].plot(pencere[:, 0], pencere[:, 2], "s-", color="tab:blue", label="RGB-D")
ax[0].axhline(1, color="gray", lw=0.8); ax[0].set_xlabel("pencere başlangıç karesi")
ax[0].set_ylabel("pencere Sim(3) ölçeği"); ax[0].legend(fontsize=8); ax[0].set_title("Ölçek kayması (TUM)")
ax[1].loglog(kt[:, 0], kt[:, 1], "o-", label="ATE SE(3)")
ax[1].loglog(kt[:, 0], kt[:, 2], "s-", label="RPE (1 adım)")
ax[1].set_xticks(kt[:, 0], [str(int(v)) for v in kt[:, 0]]); ax[1].minorticks_off()
ax[1].set_xlabel("yörünge uzunluğu (adım)"); ax[1].set_ylabel("m"); ax[1].legend()
ax[1].set_title(f"Sentetik kayma: ATE eğimi {egim:.2f}")
Pg_, Po_, Pse_, Psi_ = dongu
ax[2].plot(Pg_[:, 0], Pg_[:, 1], "k-", lw=2, label="gerçek")
ax[2].plot(Po_[:, 0], Po_[:, 1], "--", color="gray", label="ölü hesap")
ax[2].plot(Pse_[:, 0], Pse_[:, 1], "-", color="tab:red", label="SE(3) grafı")
ax[2].plot(Psi_[:, 0], Psi_[:, 1], "-", color="tab:green", label="Sim(3) grafı")
ax[2].axis("equal"); ax[2].legend(fontsize=8); ax[2].set_title("Döngü kapatma, ölçek kayması")
fig.tight_layout(); fig.savefig(CIKTI / "0024_kayma.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
im = ax[0].imshow(skor, cmap="viridis"); fig.colorbar(im, ax=ax[0], fraction=0.046)
ax[0].set_title("Kelime torbası skoru (L1)"); ax[0].set_xlabel("kare"); ax[0].set_ylabel("kare")
im = ax[1].imshow(uzak * 100, cmap="magma_r"); fig.colorbar(im, ax=ax[1], fraction=0.046)
ax[1].set_title("Yer gerçeği kamera uzaklığı (cm)"); ax[1].set_xlabel("kare")
fig.tight_layout(); fig.savefig(CIKTI / "0024_yer_tanima.png", dpi=110); plt.close(fig)
print("\nŞekiller: 0024_yorunge.png, 0024_kayma.png, 0024_yer_tanima.png")
```

**Çıktı** (son çalıştırma, birebir):

```

=== 1. Elle örnek ===
1a) Q = 2 Rz90 P + (1, 2, 3)
Q =
 [[ 1.  2.  3.]
 [ 1.  6.  3.]
 [-3.  2.  3.]
 [-3.  6.  3.]]
mu_p = [1. 1. 0.]  mu_q = [-1.  4.  3.]  sigma_p^2 = 2.0  sigma_q^2 = 8.0
Sigma =
 [[ 0. -2.  0.]
 [ 2.  0.  0.]
 [ 0.  0.  0.]]
tekil değerler d = [2. 2. 0.]  det(U) det(V) = 1.0
S = diag [1. 1. 1.]
R =
 [[ 0. -1.  0.]
 [ 1.  0.  0.]
 [ 0.  0.  1.]]
s = 2.000000   t = [1. 2. 3.]

1b) Kare: gerçek = tahmin, köşegen noktalar 1,1 ve 0,9 kat uzakta
Sigma =
 [[1.  0.1 0. ]
 [0.1 1.  0. ]
 [0.  0.  0. ]]
d = [1.1 0.9 0. ]  sigma_p^2 = 2.0  sigma_q^2 = 2.0200
s = 1.000000   R = I mi: True   t = [-0.  0.  0.]
nokta artıkları = [0.1414 0.1414 0.1414 0.1414]
ATE = 0.141421   formül sqrt(sigma_q^2 - tr(DS)^2/sigma_p^2) = 0.141421

1c) Doğru üzerinde yürüyüş: gerçek adımlar 1, 1, 1; tahmin adımları 1, 1,2, 1
RPE (adım 1) öteleme hataları = [0.  0.2 0. ]  RMSE = 0.1155
ATE SE(3) = 0.1000  artıklar = [0.1 0.1 0.1 0.1]
ATE Sim(3) = 0.0414  s = 0.92466  artıklar = [0.0205 0.0548 0.0548 0.0205]
Sigma'nın tekil değerleri: [1.35 0.   0.  ] -> rank 1; R doğru çevresinde belirsiz; det R = 1.0

=== 2. Umeyama doğrulaması ve karşılaştırma ===
gürültüsüz: |s - s_g| = 1.11e-16, dönme hatası = 1.27e-14 derece, |t - t_g| = 2.48e-16
eşikler 1e-9 (s, t), 1e-6 derece (R): True
gürültü sigma = 0.01: s = 0.69999, dönme hatası = 0.0293 derece, ATE = 0.01681 (beklenen yaklaşık sigma*sqrt(3*(n-7)/n) = 0.01670)
pycolmap.estimate_sim3d farkı (en büyük eleman) = 1.67e-16
cv2.estimateAffine3D(force_rotation=True) farkı = 3.33e-16
eşik 1e-9 altında: True
yansıma: det(U)det(V) = -1; naif R = U V^T için det = -1.000
S düzeltmeli R: det = +1.000, ATE = 1.2920  (dönmeyle aynayı açıklayamaz)
yön asimetrisi (gürültü 0,3): s(P->Q) = 0.7065, 1/s(Q->P) = 0.7298, çarpım = 0.9681

=== 3. Sentetik kayma: ATE ve RPE ===
öteleme gürültüsü 2 mm/adım, dönme gürültüsü 0,1 derece/adım; 20 tekrarın ortalaması
 uzunluk  ATE SE(3) m   RPE(1) m  RPE(1) derece
      50       0.0073     0.0035         0.1600
     100       0.0112     0.0035         0.1590
     200       0.0212     0.0035         0.1583
     400       0.0516     0.0035         0.1594
     800       0.1337     0.0035         0.1588
log ATE - log uzunluk eğimi = 1.06 (yalnız öteleme gürültüsünde 0,5; yön gürültüsü baskınsa 1,5'e yaklaşır)
yalnız ölçek kayması (log-ölçek std 0,01/adım, 400 adım): ATE SE(3) = 0.834 m, ATE Sim(3) = 0.259 m (s = 1.164); tek ölçek kaymayı silmez

=== 4. Sentetik döngü kapatma: SE(3) ve Sim(3) poz grafı ===
SE(3) poz grafı: 8 değerlendirme, 1.08 s
Sim(3) poz grafı: 10 değerlendirme, 1.50 s
ölü hesap    : doğrudan konum RMSE = 0.539 m, ATE Sim(3) = 0.237 m, son-ilk açıklık = 0.807 m
SE(3) grafı  : doğrudan konum RMSE = 0.630 m, ATE Sim(3) = 0.146 m, son-ilk açıklık = 0.098 m
Sim(3) grafı : doğrudan konum RMSE = 0.049 m, ATE Sim(3) = 0.010 m, son-ilk açıklık = 0.156 m
Sim(3) grafının düğüm ölçekleri: ilk 1.000, orta 1.259, son 1.597 (gerçek 1/lambda: 1.271, 1.606)

=== 5. TUM fr1_xyz: ilk 200 kare ===
kare: 200, süre 6.64 s, yer gerçeği eşleşen 200, derinlik eşleşen 200
en büyük zaman farkı: yer gerçeği 4.8 ms, derinlik 17.2 ms
yer gerçeği yol uzunluğu 2.180 m, toplam dönme 12.00 derece (ilk-son)

=== 6. Görsel odometri: ORB + esas matris + PnP ===
kare 0: varsayılan ORB(1000) dolu hücre 29/48; ızgaralı ORB dolu hücre 39/48
okuma + ORB + bozulma giderme: kare başına 25.8 ms; ortalama nokta 596; geçerli derinlikli oran 0.842
  tek kamera başlangıcı: kare 0 ve kare 6; medyan kayma 27.9 px; E iç değer 180, üçgenlenen 108
  mono: ana kare 44, harita noktası 393, kayıp kare 0, geniş arama 6, medyan PnP iç değer 112, izleme medyan 17.1 ms/kare, toplam 3.2 s
  rgbd: ana kare 73, harita noktası 2178, kayıp kare 0, geniş arama 0, medyan PnP iç değer 312, izleme medyan 56.1 ms/kare, toplam 11.2 s

=== 7. Değerlendirme: ATE ve RPE ===
tek kamera            : n = 200, hizalama Sim(3), s = 0.0846, ATE RMSE = 3.94 cm (medyan 1.71, en çok 18.06); RPE(1 kare) = 1.05 cm / 0.500 derece; RPE(31 kare = 1 s) = 5.02 cm / 1.957 derece
tek kamera (SE(3), yanlış): n = 200, hizalama SE(3), s = 1.0000, ATE RMSE = 173.32 cm (medyan 149.32, en çok 302.32); RPE(1 kare) = 16.95 cm / 0.500 derece; RPE(31 kare = 1 s) = 307.93 cm / 1.957 derece
RGB-D                 : n = 200, hizalama SE(3), s = 1.0000, ATE RMSE = 1.09 cm (medyan 0.89, en çok 2.61); RPE(1 kare) = 0.59 cm / 0.336 derece; RPE(31 kare = 1 s) = 1.73 cm / 0.887 derece
RGB-D (Sim(3))        : n = 200, hizalama Sim(3), s = 1.0090, ATE RMSE = 1.08 cm (medyan 0.86, en çok 2.62); RPE(1 kare) = 0.60 cm / 0.336 derece; RPE(31 kare = 1 s) = 1.74 cm / 0.887 derece
tek kamera, ana kareler: n =  44, hizalama Sim(3), s = 0.0871, ATE RMSE = 4.74 cm (medyan 2.56, en çok 15.47); RPE(1 kare) = 2.12 cm / 0.864 derece; RPE(10 kare = 1 s) = 6.01 cm / 1.850 derece
RGB-D ölçek hatası |1 - s| = 0.0090; tek kamerada s, VO birimini metreye çevirir (1 birim = 8.46 cm)
dosyadan okunan RGB-D yörüngesi ATE = 1.09 cm (bellekteki ile fark 0.0000 cm)
40 karelik pencerelerde Sim(3) ölçeği (ölçek kayması):
  başlangıç kare :      0     20     40     60     80    100    120    140    160
  tek kamera s   :  0.080  0.080  0.080  0.076  0.079  0.082  0.083  0.082  0.140
  RGB-D s        :  0.987  1.007  1.003  0.976  0.998  0.988  1.018  0.989  0.999
  tek kamera s oranı en büyük/en küçük = 1.851; RGB-D = 1.043

=== 8. Kelime torbası ile yer tanıma ===
sözlük: 20000 tanımlayıcı, 256 kelime, 1.4 s
idf aralığı: 0.000 - 1.366; hiç görülmeyen kelime 0
sorgu kare 60-199, adaylar en az 30 kare eski: doğru yer (< 10 cm ve < 10 derece) 101/140
seçilen karenin medyan uzaklığı 6.5 cm; adayların medyan uzaklığı 18.6 cm
skor: ardışık kareler medyan 0.697; bütün çiftler medyan 0.459

=== 9. ORB-SLAM3 yörüngesi ===
Dosya verilmedi. ORB-SLAM3 bu makinede çalıştırılmadı (Windows paketi yok).
Linux'ta üretilen CameraTrajectory.txt / KeyFrameTrajectory.txt ile: python 0024_slam_degerlendirme.py KeyFrameTrajectory.txt mono

Şekiller: 0024_yorunge.png, 0024_kayma.png, 0024_yer_tanima.png
```

**Çıktının okunması.**

- **1. bölüm:** elle örneğin bütün sayıları çıktıyla aynı: 1a'da Σ, *D* = (2, 2, 0), *R* = *R*₉₀, *s* = 2, *t* = (1, 2, 3); 1b'de ATE ve kapalı biçim 0,141421; 1c'de RPE 0,1155, ATE SE(3) 0,1, Sim(3) 0,0414 ve *s* = 0,92466.
- **2. bölüm:** gürültüsüz veride üç hata 10⁻¹³'ün altında; eşik denetimi True. 0,01 gürültüde ATE 0,01681, kuramsal *σ*√(3(*n* − 7)/*n*) = 0,01670 (7 serbestlik artığı azaltır). pycolmap ve OpenCV ile en büyük fark 3,3·10⁻¹⁶: üç uygulama aynı problemi çözer. Ayna veride naif *UV*ᵀ'nin determinantı −1; *S* ile +1, ama ATE 1,29'a çıkar: bir dönme aynayı açıklayamaz; yüksek ATE burada doğru cevaptır. Yön asimetrisi: `s_pq = 0,7065`, `1/s_qp = 0,7298`, çarpım 0,968 < 1.
- **3. bölüm:** RPE uzunluktan bağımsız (3,5 mm, 0,16°); ATE 50 adımda 0,73 cm'den 800 adımda 13,4 cm'ye. Eğim 1,06: Bölüm 3'ün iki modelinin arası. Yalnız ölçek kaymasında Sim(3) bile 0,259 m bırakır.
- **4. bölüm:** ölü hesabın uçları 0,807 m açık (gerçek açıklık 2·2 sin(*π*/80) = 0,157 m). SE(3) grafı uçları kapatır (0,098 m) ama doğrudan konum hatası 0,630 m kalır: yol büzük. Sim(3) grafı hatayı 0,049 m'ye indirir; kestirilen düğüm ölçekleri (1,259; 1,597) gerçek 1/*λ*'ya (1,271; 1,606) oturur.
- **5. bölüm:** 200 kare 6,64 s; bütün kareler yer gerçeği ve derinlikle eşleşir; yol 2,18 m.
- **6. bölüm:** ızgara 29 yerine 39 hücreyi doldurur. Tek kamera kare 0 ve 6 ile başlar (27,9 px medyan kayma). Hiç kare kaybolmaz. RGB-D haritası 2178 nokta, tek kamera 393: tek kamerada nokta yalnız iki ana kareden üçgenlenebilirse doğar. RGB-D izlemesi yavaştır, çünkü harita büyüktür ve Hamming matrisi harita × kare boyutundadır; ORB-SLAM yalnız yerel haritayı (ortak görünür ana karelerin noktaları) izdüşürerek bunu önler.
- **7. bölüm:** RGB-D VO: ATE 1,09 cm, RPE 0,59 cm/kare ve 1,73 cm/s. Tek kamera (Sim(3)): 3,94 cm; SE(3) ile 173 cm: birimsiz yörüngeyi metreyle karşılaştırmak anlamsızdır (Hata 1). Pencere ölçeği RGB-D'de 0,976-1,018; tek kamerada 0,076-0,140, oran 1,85: son 40 karede (kamera y yönünde gidiyor) tahmin adımları küçülür; Şekil 4'te hatanın 6. saniyeden sonra 18 cm'ye fırlaması budur. Yerel demet ayarı ve döngü kapatma olmadığından düzeltilmez.
- **8. bölüm:** 140 sorgunun 101'inde en benzer eski kare 10 cm ve 10°'den yakın. Seçilen karenin medyan uzaklığı 6,5 cm, adayların medyanı 18,6 cm: skor yeri ayırt eder. Ama %28 yanlış: bu yüzden ORB-SLAM3 her adayı geometriyle doğrular (Bölüm 10). Şekil 6'da skor matrisinin parlak bölgeleri yer gerçeği uzaklığının koyu (yakın) bölgeleriyle örtüşür.
- **9. bölüm:** ORB-SLAM3 dosyası verilmedi; bu makinede çalıştırılmadı.

![TUM fr1_xyz'de yer gerçeği, RGB-D ve tek kameralı VO yörüngeleri ve kare başına hata](gorsel/k4-sek-04.png)

*Şekil 4. Solda kuşbakışı yörüngeler: siyah yer gerçeği, mavi RGB-D VO (SE(3) hizalı), turuncu tek kameralı VO (Sim(3) hizalı). Kamera x yönünde gidip gelir, sonra y yönüne çıkar. Sağda hizalama sonrası kare başına konum hatası. Tek kamera son saniyede ölçek kaybeder; RGB-D 3 cm'nin altında kalır.*

![Ölçek kayması, sentetik kayma ve döngü kapatma](gorsel/k4-sek-05.png)

*Şekil 5. Solda 40 karelik pencerelerin Sim(3) ölçeği: RGB-D 1 çevresinde; tek kamera son pencerede 1,75 katına çıkar. Ortada sentetik kayma: ATE uzunlukla büyür, RPE sabit. Sağda sentetik döngü: ölü hesap (gri) içe kıvrılır; SE(3) grafı (kırmızı) uçları birleştirir ama daire büzük kalır; Sim(3) grafı (yeşil) gerçeğe oturur.*

![Kelime torbası skor matrisi ve yer gerçeği uzaklık matrisi](gorsel/k4-sek-06.png)

*Şekil 6. Solda 200 × 200 kelime torbası skoru (tf-idf, L1). Sağda yer gerçeği kamera merkezleri arası uzaklık. Kamera aynı yerlerden geçtikçe sağdaki açık renkli çapraz çizgiler oluşur; soldaki parlak bölgeler bunlarla örtüşür. Köşegen dışındaki bu bölgeler döngü adaylarıdır.*

#### ORB-SLAM3'ü Linux'ta çalıştırma (bu makinede çalıştırılmadı)

**Bu makinede çalıştırılmadı.** ORB-SLAM3'ün Windows için derlenmiş paketi yoktur. Aşağıdaki komutlar Ubuntu içindir ve ORB-SLAM3 deposunun (`UZ-SLAMLab/ORB_SLAM3`) yapısına göre yazılmıştır; dosya adlarını kendi kopyanda denetle. WSL2 içinde de denenebilir; görselleştirme için ekran gerekir.

```
# 1. Bağımlılıklar (Ubuntu)
sudo apt update
sudo apt install -y build-essential cmake git pkg-config \
     libeigen3-dev libopencv-dev libglew-dev libgl1-mesa-dev \
     libboost-serialization-dev libssl-dev python3-dev

# 2. Pangolin (görselleştirme)
git clone https://github.com/stevenlovegrove/Pangolin.git
cd Pangolin && cmake -B build && cmake --build build -j4 && sudo cmake --install build && cd ..

# 3. ORB-SLAM3 (DBoW2 ve g2o depo içinde; build.sh sözlüğü de açar: Vocabulary/ORBvoc.txt)
git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git
cd ORB_SLAM3 && chmod +x build.sh && ./build.sh

# 4. TUM fr1_xyz verisi
mkdir -p ~/veri && cd ~/veri
wget https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz
tar xzf rgbd_dataset_freiburg1_xyz.tgz
cd ~/ORB_SLAM3

# 5a. Tek kamera: KeyFrameTrajectory.txt yazar (yalnız ana kareler)
./Examples/Monocular/mono_tum Vocabulary/ORBvoc.txt Examples/Monocular/TUM1.yaml \
    ~/veri/rgbd_dataset_freiburg1_xyz

# 5b. RGB-D: CameraTrajectory.txt (her kare) ve KeyFrameTrajectory.txt yazar
#     ilişkilendirme dosyası yoksa TUM'un associate.py betiğiyle üret:
#     python associate.py rgb.txt depth.txt > fr1_xyz.txt
./Examples/RGB-D/rgbd_tum Vocabulary/ORBvoc.txt Examples/RGB-D/TUM1.yaml \
    ~/veri/rgbd_dataset_freiburg1_xyz Examples/RGB-D/associations/fr1_xyz.txt

# 5c. EuRoC (ör. MH01, tek kamera + IMU)
./Examples/Monocular-Inertial/mono_inertial_euroc Vocabulary/ORBvoc.txt \
    Examples/Monocular-Inertial/EuRoC.yaml ~/veri/EuRoC/MH01 \
    Examples/Monocular-Inertial/EuRoC_TimeStamps/MH01.txt dataset-MH01_monoi

# 6. Değerlendirme: bu dersin betiği (TUM biçimi: zaman tx ty tz qx qy qz qw)
python 0024_slam_degerlendirme.py KeyFrameTrajectory.txt mono
python 0024_slam_degerlendirme.py CameraTrajectory.txt rgbd
```

Notlar. (1) `TUM1.yaml`, fr1 dizilerinin kamera dosyasıdır; içindeki `f_x, f_y, c_x, c_y` ve bozulma katsayıları Bölüm 1'deki değerlerle aynı olmalıdır; ORB ayarları (nokta sayısı, ölçek çarpanı 1,2, 8 düzey, FAST eşikleri) da buradadır. (2) Tek kamera başlatması rastgele örneklemeye ve iş parçacığı zamanlamasına bağlıdır: her çalıştırma biraz farklı sonuç verir; en az 5 çalıştırmanın medyanını yaz (ORBS3 §VII-A: 10 çalıştırmanın medyanı). (3) Tek kamerada ana kare dosyası Sim(3) ile hizalanır; |1 − *s*| anlamsızdır (ölçek keyfi). RGB-D'de SE(3) hizalama ve ölçek hatası |1 − *s*| anlamlıdır. (4) EuRoC çıktısında dosya adı son argümandan türetilir; zaman damgası nanosaniyedir: değerlendirmeden önce saniyeye çevir.

### Sık yapılan hatalar

**Hata 1: Tek kamerayı SE(3) ile, metrik algılayıcıyı Sim(3) ile hizalamak.** Belirti: tek kamera ATE'si metrelerce (kod 7. bölüm: 173 cm); ya da RGB-D/stereo sonucu olduğundan iyi görünür. Neden: tek kameranın birimi keyfidir; SE(3) ölçeği düzeltemez. Metrik algılayıcıda Sim(3) gerçek ölçek hatasını gizler (elle örnek 1c: 0,1 → 0,0414). Düzeltme: tek kamera Sim(3); stereo, RGB-D ve IMU'lu modlar SE(3); ayrıca |1 − *s*|'yi raporla (ORBS3 §VII).

**Hata 2: T\_cw ile T\_wc'yi karıştırmak.** Belirti: hizalanmış yörünge yer gerçeğine hiç benzemez; dönme olunca konum ters yöne gider. Neden: OpenCV `solvePnP` dünyadan kameraya `T_cw` verir; TUM ve ORB-SLAM3 dosyaları kameradan dünyaya `T_wc` yazar. Kamera merkezi `t_cw` değil, `−R_cw^T t_cw`'dir. Düzeltme: dosyaya yazmadan önce `np.linalg.inv(T_cw)`; değerlendirmede yalnız `T_wc` kullan.

**Hata 3: Kuaterniyon sırası.** Belirti: dönme hatası rastgele büyük (onlarca derece) ama konum ATE'si makul. Neden: TUM `qx qy qz qw` yazar; SciPy `Rotation.from_quat` varsayılanı da (*x*, *y*, *z*, *w*)'dir; Eigen ve bazı kütüphaneler *w*'yi başa koyar. Düzeltme: sırayı belgeden oku; bir satırı elle çevirip *R*ᵀ*R* = *I* ve bilinen bir pozla denetle.

**Hata 4: Zaman eşlemesiz ya da indisle eşleme.** Belirti: ATE beklenenden büyük; yörünge şekli doğru ama "gecikmeli". Neden: kare *i* ile yer gerçeği satırı *i* aynı an değildir (TUM yer gerçeği 100 Hz, kamera 30 Hz). Düzeltme: en yakın zaman eşlemesi ve eşik (20 ms); eşleşen sayıyı yazdır (kod 5. bölüm: 200/200, en büyük fark 4,8 ms).

**Hata 5: Ana kare ile bütün kareyi karşılaştırmak.** Belirti: iki yöntemin ATE'si farklı sayıda karede hesaplanmış; tablo yanıltıcı. Neden: ORB-SLAM3 tek kamera örneği yalnız `KeyFrameTrajectory.txt` yazar; senin VO'n her kareyi yazar. Kodda aynı yörüngede 200 kare 3,94 cm, 44 ana kare 4,74 cm. Düzeltme: aynı kare kümesinde karşılaştır ya da *n*'yi tabloya yaz.

**Hata 6: Umeyama'da yansıma düzeltmesini unutmak.** Belirti: hizalanmış yörünge aynalanmış; det *R* = −1. Neden: *R* = *UV*ᵀ yalnız dikgendir (Bölüm 12). Düzeltme: *S* = diag(1, 1, det *U* det *V*) ve *R* = *USV*ᵀ; *s*'de de iz(*DS*) kullan (iz *D* değil).

**Hata 7: Tek bir çalıştırmayı sonuç sanmak.** Belirti: aynı komut iki kez farklı ATE verir; biri iyi diye o yazılır. Neden: ORB-SLAM3 çok iş parçacıklıdır; ana kare kararları zamanlamaya bağlıdır; tek kamera başlatması rastgeledir. Düzeltme: en az 5 (makalede 10) çalıştırma; medyan ve en kötü değer; başarısız (izleme kaybı) çalıştırma sayısı.

**Hata 8: Ölçek kaymasını tek ölçekle düzeltilmiş sanmak.** Belirti: Sim(3) ATE'si iyi, ama yörüngenin bir bölümü sistematik olarak kısa. Neden: tek küresel *s* ortalama ölçeği bulur; kaymayı değil (kod 3. bölüm: 0,259 m kalır; 7. bölüm: pencere ölçek oranı 1,85). Düzeltme: pencere ölçeğini ya da RPE'yi de raporla; ölçeği düzeltmek için Sim(3) döngü kapatma, stereo, derinlik ya da IMU gerekir.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Umeyama'da Σ'nın tekil değerleri (3; 2; 0,5), det *U* det *V* = −1, *σ*ₚ² = 2. En iyi ölçek *s* kaçtır?

a) 2,75

b) 2,25

c) 4,5

d) 1,5

**Soru 2.** Bir VO'nun yörüngesinin tam ortasında tek bir 20 cm'lik sıçrama var; başka hata yok. 100 kare. Hangisi doğrudur?

a) RPE(1) yaklaşık 20 cm, ATE yaklaşık 0

b) İkisi de yaklaşık 20 cm

c) RPE(1) yaklaşık 2 cm, ATE yaklaşık 10 cm

d) RPE(1) yaklaşık 10 cm, ATE yaklaşık 2 cm

**Soru 3.** Tek kameralı SLAM'de döngü kapatma neden SE(3) yerine Sim(3) ile yapılır?

a) Tek kamerada harita yalnız benzerliğe kadar bellidir; döngünün iki ucundaki yerel ölçekler farklıdır ve bu oran ancak Sim(3) ile düzeltilir

b) Sim(3), SE(3)'ten daha hızlı hesaplanır

c) Döngüde yalnız ölçek hatası olur; dönme ve öteleme hatası olmaz

d) DBoW2 kelime torbası yalnız Sim(3) ile çalışır

**Soru 4.** Tek kamera + IMU ile bir araç düz yolda sabit 50 km/sa hızla gidiyor. Ölçek ne olur?

a) IMU ivmeölçeri hızı doğrudan ölçtüğü için ölçek hemen bulunur

b) Yerçekimi ivmesi bilindiği için ölçek her zaman gözlenir

c) Ölçek bulunur ama yaw açısı bulunmaz

d) Ölçek gözlenemez; ivmeli hareket (hızlanma, fren, dönüş) gerekir

**Soru 5.** ORB-SLAM3 yerel demet ayarında, pencerede olmayan ama yerel noktaları gören ana kareleri neden sabit pozla optimizasyona katar?

a) Hesabı hızlandırmak için; doğruluğa etkisi yoktur

b) Pencere dışı gözlemleri kullanmak ve ayar serbestliğini sabitlemek için; sabit kare olmasa pencere bütünüyle kayabilir

c) Döngü kapatmayı tetiklemek için

d) IMU sapmalarını kestirmek için

### Kendin yap

1. **Umeyama'yı elle çöz.** *p* = (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1); *q* = 3*p* + (0, 0, 1). (a) `μ_p, μ_q, σ_p^2, Σ`'yı bul. (b) *R*, *s*, *t*'yi bul. (c) Kodla doğrula.

**Cevap:**

(a) *μ*ₚ = (0,25; 0,25; 0,25), `μ_q = 3μ_p + (0, 0, 1) = (0,75; 0,75; 1,75)`. *q̃* = 3*p̃*. *σ*ₚ² = (1/4) Σ ‖*p̃*ᵢ‖²: ‖*p̃*₁‖² = 3·0,0625 = 0,1875; öteki üçü 0,5625 + 2·0,0625 = 0,6875. Toplam 0,1875 + 3·0,6875 = 2,25; *σ*ₚ² = 0,5625. Σ = (3/4) Σ *p̃p̃*ᵀ = 3*C*, *C*: *p̃*'nin kovaryansı; köşegen 0,1875, köşegen dışı −0,0625. (b) Σ simetrik pozitif yarı tanımlı (3*C*): SVD'de *U* = *V*, det *U* det *V* = 1, *R* = *I*. iz(*D*) = iz(Σ) = 3·3·0,1875 = 1,6875; *s* = 1,6875/0,5625 = 3. `t = μ_q − 3μ_p = (0, 0, 1)`. (c):

```
p = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
s, R, t, a = umeyama(p, 3 * p + [0, 0, 1])
print(a["sp2"], a["Sigma"], s, R, t)    # 0.5625, ..., 3.0, I, [0 0 1]
```

1. **Tek sıçramanın ATE ve RPE'si.** 1B yörünge, *n* kare, gerçek konumlar herhangi. Tahmin, *m*. kareden sonra (kesir *f* = (*n* − *m*)/*n*) *δ* kadar kaymış, başka hata yok. (a) SE(3) (burada yalnız öteleme) hizalamasıyla ATE'yi *δ* ve *f* cinsinden türet. (b) RPE(1)'i yaz. (c) *n* = 100, *δ* = 0,2, *f* = 0,5 ve *f* = 0,1 için hesapla ve kodla doğrula.

**Cevap:**

(a) Hata dizisi *h*ᵢ = *δ*[*i* > *m*]. Yalnız öteleme hizalaması ortalamayı çıkarır: *h̄* = *δf*. Artık: sıçramadan önce −*δf* (*n*(1 − *f*) kare), sonra *δ*(1 − *f*) (*nf* kare). ATE² = (1 − *f*)*δ*²*f*² + *fδ*²(1 − *f*)² = *δ*²*f*(1 − *f*)(*f* + 1 − *f*) = *δ*²*f*(1 − *f*). ATE = *δ*√(*f*(1 − *f*)); en büyük değer *f* = 0,5'te *δ*/2. (b) *n* − 1 göreli adımdan yalnız biri *δ*: RPE = *δ*/√(*n* − 1). (c) *f* = 0,5: ATE = 0,1, RPE = 0,2/√(99) = 0,0201. *f* = 0,1: ATE = 0,2√(0,09) = 0,06, RPE aynı. RPE sıçramanın yerine bağlı değil; ATE bağlı. (Doğru üzerinde rank Σ = 1; konum artığı yine aynıdır, elle örnek 1c.)

```
for f in (0.5, 0.1):
    n, d = 100, 0.2
    xq = np.arange(n, dtype=float); xp = xq + d * (np.arange(n) >= n - int(f * n))
    Pl, Ql = np.c_[xp, 0 * xp, 0 * xp], np.c_[xq, 0 * xq, 0 * xq]
    Tq = np.array([poz(np.eye(3), q) for q in Ql]); Tp = np.array([poz(np.eye(3), p) for p in Pl])
    print(f, ate(Pl, Ql, olcek=False)[0], rpe(Tq, Tp, 1)[0])   # 0.1/0.0201 ve 0.06/0.0201
```

1. **IMU ile ölçek.** Eşit aralıklı üç ana kare, Δ*t* = 0,5 s. Gerçek hareket x yönünde sabit ivme *a* = 0,4 m/s², ilk hız 0. Tek kamera konumları *p̄* = *p*/*s*, *s* = 2. Yerçekimi ve sapmalar giderilmiş; IMU sağ tarafı *b* = *a*Δ*t*² verir. (a) *p̄*₀, *p̄*₁, *p̄*₂ ve ikinci farkı yaz. (b) *s*'yi bul. (c) *p̄*'lere *σ* = 1 mm gürültü eklenirse *s*'nin göreli hatası yaklaşık kaçtır? *a* = 0,04 m/s² olsaydı?

**Cevap:**

(a) *p* = (1/2)*at*²: 0; 0,05; 0,2 m. *p̄* = 0; 0,025; 0,1. İkinci fark 0,1 − 0,05 + 0 = 0,05. (b) *b* = 0,4·0,25 = 0,1; *s* = 0,1/0,05 = 2 (Bölüm 14, adım 3-4). (c) İkinci farkın gürültüsü *σ*√(1 + 4 + 1) = √6 *σ* = 2,45 mm. Göreli hata ≈ 2,45/50 = %4,9. *a* = 0,04'te ikinci fark 5 mm; göreli hata ≈ %49. İvme küçüldükçe ölçek gözlenemez hâle gelir; ORB-SLAM3'ün yavaş harekette başlatmanın yakınsamayabileceğini söylemesi bundandır (ORBS3 §V-B, ölçek iyileştirme). Gerçek sistemde birçok ana kare ve kovaryans ağırlığı bu hatayı küçültür.

```
rng = np.random.default_rng(1)
for a_ in (0.4, 0.04):
    pb = 0.5 * a_ * np.array([0, 0.25, 1.0]) / 2              # p / s, s = 2
    e = rng.normal(0, 0.001, (20000, 3))
    s_k = a_ * 0.25 / ((pb[2] + e[:, 2]) - 2 * (pb[1] + e[:, 1]) + (pb[0] + e[:, 0]))
    print(a_, np.median(s_k), np.std(s_k[np.abs(s_k) < 10]) / 2)
```

Bu makinede çalıştırınca *a* = 0,4 için medyan 1,9993, göreli std 0,0495 (%4,95): doğrusal yaklaşımla aynı. *a* = 0,04 için medyan 1,950, göreli std 0,80 (|*s*| < 10 sınırıyla): payda sıfıra yaklaşabildiği için dağılım ağır kuyrukludur ve doğrusal yaklaşım (%49) bile iyimser kalır. Tek ölçüm güvenilmez.

**Medium yazısı fikri.** Başlık: "Tek gözle yürümek: görsel SLAM'de ölçek nasıl kaybolur, nasıl geri gelir?" Üç şekil: (1) Şekil 1'deki ORB-SLAM3 iş parçacıkları ve "neden dört iş parçacığı" sorusu; (2) Şekil 5'teki SE(3) ve Sim(3) döngü kapatma karşılaştırması ve tek kameranın benzerlik değişmezliği teoremi; (3) Şekil 4'teki RGB-D ve tek kamera yörüngeleri, ATE ve RPE'nin ne ölçtüğü, Umeyama'nın dört satırlık NumPy kodu.

## Konu 5: Proje: 200 karelik videoda COLMAP ve ORB-SLAM3

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0016).** İki kalibre görüntüden esas matris *E* ile göreli poz kestirilir. Öteleme vektörü *t*'nin hangi bilgisi kaybolur? Kamera neredeyse yalnız dönerse ne olur?

**Soru 2 (Ders 0022).** Tek kamerayla yapılan demet ayarında kaç ayar serbestliği (gauge freedom) vardır? Neden?

**Soru 3 (Ders 0024).** ORB-SLAM3'te izleme (tracking) iş parçacığı bir kareyi nasıl konumlar? İzleme kaybolunca ne yapar?

### Neden gerekli

Modül 5'in parçaları ayrı ayrı çalışır: optik akış (Ders 0021), demet ayarı (Ders 0022), SfM ve COLMAP (Ders 0023), görsel SLAM ve ORB-SLAM3 (Ders 0024). Gerçek bir projede şu sorular sorulur:

- **Veri.** Videonun hangi karesi kullanılmalı? Bulanık kare SfM'i yavaşlatır ve SLAM'in izlemesini koparır.
- **Doğruluk.** İki yöntemin yörüngesi farklı ölçekte ve farklı koordinat çerçevesindedir. Karşılaştırmadan önce hizalanmalıdır. Hizalamanın kendisi hatayı gizleyebilir.
- **Süre.** COLMAP çevrim dışıdır (offline) ve dakikalar sürer. SLAM çevrim içidir (online): kare başına 33 ms bütçesi vardır (30 FPS).
- **Başarısızlık.** "Çalışmadı" yetmez. Hangi karede, hangi nedenle? Hızlı dönme mi, bulanıklık mı, kötü ilk değer mi?

Bu derste bütün hattı kurup ölçüyoruz. **Bu makinede kamera yok.** Kendi video çekimin yerine TUM RGB-D veri kümesinin `freiburg1_xyz` sırası kullanılır: 798 kare, 640×480, yaklaşık 30 Hz, 26,6 s; elde tutulan bir Kinect bir masanın üstünde x, y, z eksenleri boyunca gidip gelir. Bu sıranın hareket yakalama sisteminden gelen yer gerçeği (ground truth) yörüngesi vardır. Böylece müfredattaki iki adım tek veride birleşir: önce COLMAP'i başvuru alırız (kendi videonda yer gerçeği olmaz); sonra aynı ölçümü yer gerçeğiyle tekrarlarız.

**ORB-SLAM3 bu makinede çalıştırılmadı.** Windows için derlenmiş paket yok. Adımlar Linux komutlarıyla yazıldı ve "bu makinede çalıştırılmadı" diye işaretlendi (Bölüm 6). Karşılaştırmada ORB-SLAM3'ün yerine OpenCV ile yazılmış bir görsel odometri (visual odometry, VO) çalışır: ORB öznitelikleri, esas matrisle başlatma, PnP ile izleme. Kod ORB-SLAM3'ün çıktı dosyasını bulursa onu da aynı ölçümle değerlendirir; dosya yoksa ORB-SLAM3 sütunu boş kalır.

**Kapsam notu.** Müfredatın iki maddesi bu makinede tam yapılmadı. Kaynak notu (`kaynaklar/modul-5.md`) iki yerine geçişe de izin verir.

- **ORB-SLAM3'ü aynı video ve kalibrasyonla tek kamera modunda çalıştırmak.** Yalnız Linux adımları yazıldı (Bölüm 6). ORB-SLAM3 için ATE, RPE ve kare başına ms ölçülmedi; tablolardaki ORB-SLAM3 sütunu boştur. Yerine ORB + esas matris + PnP görsel odometri aynı ölçümle çalıştı.
- **Kalibre kamerayla 200 karelik video çekmek.** Kamera yok; TUM fr1\_xyz kullanıldı. Çekim kuralları yalnız formülle verildi (Bölüm 1). Video okuma önce 30 karelik MJPG ile denendi (kod 3. bölüm); `--video` yolu sonra 798 TUM karesinden yazılan bir MJPG dosyasıyla çalıştırıldı (Kod bölümü). Gerçek bir kamera videosuyla denenmedi.

### Sezgi

Videoyu bir film şeridi gibi düşün. Ardışık iki kare neredeyse aynıdır; birini atmak bilgi kaybettirmez. Bu yüzden 798 kareyi 200 parçaya böleriz ve her parçadan bir temsilci seçeriz. Temsilci en keskin karedir: el titrediği anda çekilen kare bulanıktır, onun eşleşmesi zayıftır.

Sonra iki yol vardır. COLMAP bütün kareleri birlikte görür. Her kareyi yakın komşularıyla eşler, bir harita kurar ve en sonunda her şeyi demet ayarıyla iyileştirir. Yavaştır ama doğrudur. SLAM (ya da onun basit akrabası görsel odometri) kareleri sırayla, bir kez görür. Her kare gelir gelmez konumlanmalıdır. Hızlıdır ama hata birikir.

Şekil 1 projenin hattını ve ölçülen üç çıktıyı gösterir.

![Projenin hattı: video, kare seçimi, bozulma giderme, COLMAP ve ORB-SLAM3 dalları, hizalama ve üç ölçülen çıktı](gorsel/k5-sek-01.png)

*Şekil 1. Projenin hattı. Üst sıra iki yöntemin ortak girdisini hazırlar: aynı 197 kare, aynı kalibrasyon. COLMAP ve VO bozulması giderilmiş kareyi alır. ORB-SLAM3 aynı 197 karenin bozulmalı özgününü ve aynı katsayıları (yaml) alır; bozulmayı kendisi giderir (Bölüm 1 adım 3). Sol dal COLMAP'tir, sağ dal ORB-SLAM3 ya da onun yerine çalışan görsel odometridir. İki yörünge Sim(3) ile başvuruya (önce COLMAP, sonra yer gerçeği) hizalanır. Yeşil kutular raporlanan üç çıktıdır. Çıktı 3'ün yeniden projeksiyon hatası hizalamaya gerek duymaz; iki yöntemin kendi iç hesabıdır.*

İkinci sezgi hizalamayla ilgilidir. Tek kamera ölçeği bilmez. COLMAP'in yörüngesi metre cinsinden değildir; birimi keyfidir. Bu derste bir COLMAP birimi 4,55 cm çıktı. Görsel odometrinin birimi ise ilk iki karenin taban çizgisidir. İki yörüngeyi karşılaştırmak için birini döndürür, kaydırır ve ölçekleriz: 7 serbestlik. Sonra iki tür hata ölçeriz. ATE bütün yörüngenin şeklini yargılar. RPE kısa aralıklardaki kaymayı (drift) yargılar. Şekil 2 farkı gösterir.

![ATE ve RPE: hizalanmış iki yörünge, mutlak artıklar ve göreli hareket farkı](gorsel/k5-sek-02.png)

*Şekil 2. Solda ATE: tahmin edilen yörünge (turuncu) başvuruya (mavi) bir kez hizalanır; her karede konum farkı *e*ᵢ ölçülür ve karelerinin ortalamasının karekökü alınır. Sağda RPE: *i* ile *i* + *h* arasındaki göreli hareket iki yörüngede ayrı ayrı hesaplanır ve farkı alınır. RPE yörüngenin neresinde olursa olsun aynı yerel hatayı aynı sayar; ATE ise erken bir sapmayı bütün yörünge boyunca taşır.*

Üçüncü sezgi eşleme maliyetiyle ilgilidir. 197 karenin her çiftini eşlemek 19 306 çift eder. Videoda kare *i* ile kare *i* + 150 zaten ortak bir şey görmez (bu sırada çoğu zaman görür; ama genel videoda görmez). Ardışık eşleme yalnız yakın komşuları eşler. Şekil 3 çift matrisinde ardışık eşlemenin şeridini gösterir.

![Çift matrisi: kapsamlı eşleme üst üçgenin tamamı, ardışık eşleme köşegene yakın şerit](gorsel/k5-sek-03.png)

*Şekil 3. Çift matrisinin üst üçgeni. Solda kapsamlı (exhaustive) eşleme bütün çiftleri dener. Sağda ardışık (sequential) eşleme yalnız köşegene yakın, genişliği *o* olan şeridi dener. Son *o* satırda şerit daralır; formüldeki −*o*(*o* + 1)/2 terimi bu daralmadan gelir (Bölüm 4).*

### Matematik: adım adım

**Gösterim.** *K*: iç parametre matrisi; `f_x, f_y`: odak uzaklığı (piksel); `c_x, c_y`: ana nokta. *k*₁, *k*₂, *k*₃: ışınsal, *p*₁, *p*₂: teğetsel bozulma katsayıları. *I*(*x*, *y*): gri görüntü, *W*×*H* piksel. Δ*I*: Laplace çıktısı; Δ yalnız Laplace işleci için kullanılır. *Î*(*u*, *v*): ayrık Fourier dönüşümü. *N*: seçilen kare sayısı; *o*: ardışık eşlemede komşu sayısı (overlap). Poz: `R_cw, t_cw` dünyadan kameraya; kamera merkezi `C = −R_cw^T t_cw`; kameradan dünyaya dönme `R_wc = R_cw^T`. Hizalama: başvuru noktaları *q*ᵢ, tahmin noktaları *p*ᵢ, *i* = 1, …, *n*; *q*ᵢ ≈ *sRp*ᵢ + **t**. `μ_p, μ_q`: ortalamalar; *p*′ᵢ = *p*ᵢ − *μ*ₚ, `q′_i = q_i − μ_q`. *σ*ₚ² = (1/*n*) Σᵢ ‖*p*′ᵢ‖², `σ_q^2 = (1/n) Σ_i‖q′_i‖^2`. Σ = (1/*n*) Σᵢ *q*′ᵢ*p*ᵢ′ᵀ (3×3). *h*: RPE'de ortak dizideki indis aralığı. *γ*: bulanık kare eşiği (Bölüm 3). *d*₀, …, *d*₄: bozulma katsayıları; *d*₁, *d*₂, *d*₃ Bölüm 7'de tekil değerlerdir (bağlam ayırır). *ν*: disparite (Bölüm 10). Metinde ondalık ayırıcı virgüldür; kod çıktısında noktadır.

#### 1. Kalibre kamerayla çekim ve bozulma giderme

Kamera kalibre edilir (Ders 0013) ve kalibrasyondan sonra değiştirilmez: otomatik odak ve yakınlaştırma kapalı, çözünürlük sabit. TUM fr1 RGB kamerasının kalibrasyonu veri kümesinin sayfasındadır (file\_formats sayfası, "Intrinsic Camera Calibration" tablosu; 2026-12-01'de denetlendi):

![Formül: K = \begin{pmatrix} 517{,}3 & 0 & 318{,}6\\ 0 & 516{,}5 & 255{,}3\\ 0 & 0 & 1 \end{pmatrix},\qquad (d_0, \dots, d_4) = (0{,}2624;\ -0{,}9531;\ -0{,}0054;\ 0{,}0026;\ 1{,}1633).](gorsel/k5-form-01.png)

*d*₀, …, *d*₄ OpenCV sırasıdır: *k*₁, *k*₂, *p*₁, *p*₂, *k*₃. Bozulma modeli Ders 0002'deki Brown-Conrady modelidir. Normalleştirilmiş noktada *r*² = *x*² + *y*²:

![Formül: x_d = x\,(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + 2p_1 xy + p_2(r^2 + 2x^2), \quad y_d = y\,(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + p_1(r^2 + 2y^2) + 2p_2 xy.](gorsel/k5-form-02.png)

![Türetme kartı: 1. Kalibre kamerayla çekim ve bozulma giderme](gorsel/k5-tur-01.png)

*Türetme kartı: Kalibre kamerayla çekim ve bozulma giderme (adımlar numaralı).*

**Hareket bulanıklığı ve "yavaş hareket" kuralı.** Pozlama süresi *T*ₑ boyunca kamera *ω* açısal hızla dönsün. Optik eksene yakın bir nokta görüntüde *x* − *c*ₓ = *f* tan *α* sütunundadır (Ders 0001). Türev: `dx/dα = f sec² α ≈ f`. Pozlama boyunca açı *ωT*ₑ değişir. Bulanıklık izi

![Formül: b \approx f\,\omega\,T_e \quad \text{(piksel)}.](gorsel/k5-form-03.png)

Örnek: bu sırada izleme kaybı olan karelerde açısal hız medyanı 19,2°/s = 0,335 rad/s (kod 8. bölüm). *T*ₑ = 20 ms varsayımıyla *b* ≈ 517,3·0,335·0,02 = 3,47 piksel. Bütün karelerin medyanı 12,2°/s için *b* ≈ 2,20 piksel. (TUM pozlama süresini vermez; 20 ms bir varsayımdır.) Öznitelik dedektörünün ölçeği birkaç piksel olduğundan iz 2 pikseli geçince eşleşme düşer. Kural: dönmeyi yavaşlat, ışığı artır (kısa *T*ₑ), dokulu sahne seç. Dokusuz sahnede (beyaz duvar) hiçbir yöntem öznitelik bulamaz.

**Örtüşme kuralı.** Yatay görüş açısı 2 arctan(320/517,3) = 63,5°'tir. Seçilen iki kare arası yaklaşık 0,133 s'dir (4 ham kare). 19,2°/s'de bu aralıkta kamera 2,6° döner: görüş alanının %4'ü. Örtüşme yeterlidir; sorun örtüşme değil bulanıklıktır. Kendi çekiminde 200 kare için hedef: ardışık seçilen kareler arasında görüş alanının %10'undan az dönme ve 1-2 pikselden kısa bulanıklık izi.

#### 2. Bulanıklık ölçütü: Laplace varyansı

Keskinlik ölçütü *s*(*I*) = Var(Δ*I*)'dır. Δ 4-komşu ayrık Laplace işlecidir (Ders 0006):

![Formül: \Delta I(x, y) = I(x{+}1, y) + I(x{-}1, y) + I(x, y{+}1) + I(x, y{-}1) - 4I(x, y).](gorsel/k5-form-04.png)

Bu, `cv2.Laplacian(gri, cv2.CV_64F, ksize=1)` çekirdeğidir. Önerme: görüntü Gauss ile bulanıklaştıkça *s* tekdüze azalır. Varsayım: kenarlar periyodik (sarmalı) kabul edilir; böylece ayrık Fourier dönüşümü tam çalışır. OpenCV yansımalı kenar kullanır; fark yalnız kenar piksellerindedir.

![Türetme kartı: 2. Bulanıklık ölçütü: Laplace varyansı](gorsel/k5-tur-02.png)

*Türetme kartı: Bulanıklık ölçütü: Laplace varyansı (adımlar numaralı).*

Kod 2. bölümde *σ* = 0; 0,5; 1; 1,5; 2; 3 için *s* = 450,6; 248,7; 73,4; 27,1; 11,4; 2,9: tekdüze azalır. **Sınır.** Önerme aynı sahne için geçerlidir. Farklı sahneler farklı |*Î*|² taşır: dokulu kitaplık, düz bir kâğıttan keskinken bile yüksek puan alır. Bu yüzden eşik mutlak değil yereldir (Bölüm 3). İkinci sınır: ispat yalnız Gauss bulanıklığı içindir. Hareket bulanıklığı, uzunluğu *b* piksel olan bir kutu çekirdeğidir (Bölüm 1); yanıtı `|H_b (u)| = |sin(πbu)/(b sin πu)|`'dur. `|H_b| ≤ 1` olduğu için 4. adımdaki gibi *s* keskin kareninkini aşamaz. Ama `|H_b (u)|` sabit *u*'da *b* ile tekdüze azalmaz; iz uzadıkça *s*'nin düşmesi garanti değildir.

#### 3. Kare seçimi ve bulanık kare eleme

![Türetme kartı: 3. Kare seçimi ve bulanık kare eleme](gorsel/k5-tur-03.png)

*Türetme kartı: Kare seçimi ve bulanık kare eleme (adımlar numaralı).*

#### 4. COLMAP: ardışık eşleme ve çift sayısı

COLMAP'in yazışma araması (correspondence search) üç adımdır: öznitelik çıkarma, eşleme, geometrik doğrulama (COLMAP §2.1). Ardışık eşlemede görüntüler ad sırasıyla dizilir; her görüntü sonraki *o* görüntüyle eşlenir.

![Türetme kartı: 4. COLMAP: ardışık eşleme ve çift sayısı](gorsel/k5-tur-04.png)

*Türetme kartı: COLMAP: ardışık eşleme ve çift sayısı (adımlar numaralı).*

**Komut satırı karşılıkları.** Bu makinede COLMAP ikilisi yok; aynı aşamalar pycolmap ile çalıştı:

```
colmap feature_extractor --database_path db.db --image_path kareler \
    --ImageReader.camera_model PINHOLE --ImageReader.single_camera 1 \
    --ImageReader.camera_params "517.3,516.5,318.6,255.3"
colmap sequential_matcher --database_path db.db --SequentialMatching.overlap 10 \
    --SequentialMatching.quadratic_overlap 0
colmap mapper --database_path db.db --image_path kareler --output_path sparse \
    --Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_extra_params 0
```

#### 5. Artımlı yeniden yapılandırma; kaydedilen kare oranı ve yeniden projeksiyon hatası

Mapper'ın adımları Ders 0023'tedir: ilk çiftin seçimi ve başlatma, PnP ile görüntü kaydı (registration), üçgenleme, demet ayarı (COLMAP §2.2). Burada yalnız ölçümü tanımlıyoruz.

![Türetme kartı: 5. Artımlı yeniden yapılandırma; kaydedilen kare oranı ve yeniden projeksiyon hatası](gorsel/k5-tur-05.png)

*Türetme kartı: Artımlı yeniden yapılandırma; kaydedilen kare oranı ve yeniden projeksiyon hatası (adımlar numaralı).*

#### 6. ORB-SLAM3'ü tek kamera modunda çalıştırma ve yerine geçen görsel odometri

**ORB-SLAM3 adımları (Linux; bu makinede çalıştırılmadı).** Paket adları Ubuntu içindir; Pangolin ve OpenCV sürümleri için deponun README'sine uy.

```
# 1) bağımlılıklar ve derleme (bu makinede çalıştırılmadı)
sudo apt install build-essential cmake git libeigen3-dev libopencv-dev libglew-dev libboost-all-dev libssl-dev
git clone https://github.com/stevenlovegrove/Pangolin.git
cd Pangolin && mkdir build && cd build && cmake .. && make -j8 && sudo make install && cd ../..
git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git
cd ORB_SLAM3 && chmod +x build.sh && ./build.sh      # Vocabulary/ORBvoc.txt de açılır

# 2) aynı 197 kare: kodun yazdığı rgb.txt ile ayrı bir sıra klasörü
mkdir -p ~/tum0025
ln -s ~/veri/rgbd_dataset_freiburg1_xyz/rgb ~/tum0025/rgb
cp asama-4/.denetim/0025_ara/orbslam3/rgb.txt ~/tum0025/rgb.txt

# 3) tek kamera (monocular), TUM fr1 kalibrasyonu (TUM1.yaml) ile
./Examples/Monocular/mono_tum Vocabulary/ORBvoc.txt Examples/Monocular/TUM1.yaml ~/tum0025

# 4) çıktı: KeyFrameTrajectory.txt (TUM biçimi: t tx ty tz qx qy qz qw)
cp KeyFrameTrajectory.txt asama-4/.denetim/0025_ara/orbslam3/
# sonra bu dersin betiğini yeniden çalıştır: ORB-SLAM3 satırları tabloya eklenir
```

- **Aynı kalibrasyon.** `TUM1.yaml` TUM fr1 kalibrasyonunu taşır. Kendi kameran için dosyayı kopyala ve yalnız `Camera1.fx` ... `Camera1.k3`, genişlik, yükseklik ve `Camera.fps` satırlarını değiştir. Bu derste ORB-SLAM3'e bozulmalı özgün kareler verilir; bozulmayı kendisi giderir.
- **Kare başına ms.** `mono_tum` her karenin izleme süresini bir diziye yazar ve sonunda medyanını ve ortalamasını basar (`Examples/Monocular/mono_tum.cc`; burada doğrulanmadı). ORBS3 Tablo VI, EuRoC V202'de tek kamera izleme ve haritalama sürelerini ms cinsinden verir.
- **Yalnız anahtar kareler.** `KeyFrameTrajectory.txt` yalnız anahtar karelerin pozunu taşır. Kaydedilen kare oranı için her karenin pozu gerekir: `SaveTrajectoryTUM` çağrısı eklenir. Tek kamerada bu çağrının desteklenip desteklenmediğini kaynakta denetle.
- **Tekrar.** ORB-SLAM3 çok iş parçacıklıdır; iki çalıştırma aynı sonucu vermez. ORBS3 Şekil 4 her sırayı on kez çalıştırır. En az 5 çalıştırma yap, medyan ATE'yi ve başarısız çalıştırma sayısını yaz.

**Yerine geçen görsel odometri (bu makinede çalıştı).** Kodun `gorsel_odometri()` fonksiyonu. ORB-SLAM3'ün izleme iş parçacığının sadeleştirilmiş hâlidir; yerel demet ayarı, döngü kapatma ve yeniden konumlanma veritabanı yoktur.

![Türetme kartı: 6. ORB-SLAM3'ü tek kamera modunda çalıştırma ve yerine geçen görsel odometri](gorsel/k5-tur-06.png)

*Türetme kartı: ORB-SLAM3'ü tek kamera modunda çalıştırma ve yerine geçen görsel odometri (adımlar numaralı).*

#### 7. Sim(3) hizalama: Umeyama'nın kapalı çözümü

Problem: *n* eş nokta çifti (*p*ᵢ, *q*ᵢ) verilsin. *s* > 0, *R* ∈ *SO*(3), **t** ∈ ℝ³ için

![Formül: e^2(s, R, \mathbf{t}) = \frac1n\sum_{i=1}^n \lVert q_i - (sRp_i + \mathbf{t})\rVert^2](gorsel/k5-form-05.png)

en küçüklensin. Varsayımlar: noktalar aynı doğru üzerinde değil (rank Σ ≥ 2); *σ*ₚ² > 0. Çözüm Umeyama'nın (1991) yöntemidir; makale kaynak listesinde yok, formül burada tam türetilir. ORB-SLAM3 harita birleştirmede aynı problemi Horn'un kapalı çözümüyle çözer (ORBS3 §VI, kaynak [77]).

![Türetme kartı: 7. Sim(3) hizalama: Umeyama'nın kapalı çözümü](gorsel/k5-tur-07.png)

*Türetme kartı: Sim(3) hizalama: Umeyama'nın kapalı çözümü (adımlar numaralı).*

Kod 6. bölümde 50 noktalık sentetik bir kümede (gerçek *s* = 2,5, gürültü 0,01) Umeyama *s* = 2,498394 verdi; `pycolmap.estimate_sim3d` aynı değeri verdi; *R* ve **t** farkı 6,66·10⁻¹⁶ (eşik 10⁻⁶).

#### 8. ATE RMSE ve RPE

ORBS3 §VII doğruluğu RMS ATE ile ölçer ve saf tek kamerada tahmini yer gerçeğine Sim(3) ile hizalar; diğer algılayıcı düzenlerinde SE(3) kullanır. Ölçek hatası |1 − *s*|'dir. Tanımlar TUM RGB-D ölçütünden gelir (ORBS3 kaynakçası [81]).

![Türetme kartı: 8. ATE RMSE ve RPE](gorsel/k5-tur-08.png)

*Türetme kartı: ATE RMSE ve RPE (adımlar numaralı).*

#### 9. Toplam süre ve aşama süreleri

![Türetme kartı: 9. Toplam süre ve aşama süreleri](gorsel/k5-tur-09.png)

*Türetme kartı: Toplam süre ve aşama süreleri (adımlar numaralı).*

#### 10. Başarısızlık çözümlemesi: izleme kaybı ve kötü ilk değer

**Kötü ilk değer.** Başlatma iki görüntüden yapılır. Derinlik belirsizliği taban çizgisiyle ters orantılıdır. Stereo derinlik hatasıyla aynı türetme (Ders 0018): *ν* = *fb*/*Z*, |*δZ*|/*Z* ≈ *δν*/*ν* = *Z* *δν*/(*fb*).

![Türetme kartı: 10. Başarısızlık çözümlemesi: izleme kaybı ve kötü ilk değer](gorsel/k5-tur-10.png)

*Türetme kartı: Başarısızlık çözümlemesi: izleme kaybı ve kötü ilk değer (adımlar numaralı).*

Kod 8. bölüm bunu ölçer. Yer gerçeğinden ilk çeyrekte en yavaş ardışık ham kare çifti bulunur: 126 ve 127, taban çizgisi 0,67 mm (ham karelerde medyan 10,67 mm). Başlatmanın bütün süzgeçleri kapatılır (0 px, 0°). Sonuç: öteleme yönü hatası 103,9°; yani yön rastgele. Aynı dizide varsayılan süzgeç (20 px, 1°) başlatmayı 4. kareye erteledi: taban çizgisi 135,1 mm, yön hatası 9,35°.

**Beklenmeyen sonuç.** Kötü başlatılan koşunun ATE'si (4,18 cm) varsayılan süzgeçli koşudan (8,66 cm) küçük çıktı. Neden: iz tabanlı odometri ilk haritayı birkaç kare içinde yeni üçgenlemelerle değiştirir; Sim(3) hizalaması da ilk ölçeği siler. İki koşunun ana kesimi farklı karelerden oluşur (154 ve 148 kare). Ders: ATE tek başına başlatmanın kalitesini göstermez. İlk çiftin göreli pozunu ayrıca yer gerçeğiyle ölç (yön hatası, dönme hatası).

**İzleme kaybı.** Varsayılan koşuda 12 kare kayboldu: 74-80 ve 102-106. Kod bu karelerde üç ölçüye bakar (k−1'den k'ye):

- Açısal hız medyanı: kayıp karelerde 19,2°/s, bütün karelerde 12,2°/s. Öteleme hızı tersine düşük: 0,233 m/s ve 0,316 m/s. Kayıp dönmeden gelir.
- Keskinlik medyanı: kayıp karelerde 223,1, bütün seçimde 333,9. Hızlı dönme bulanıklık üretir (Bölüm 1).
- Yerel harita eşleşmesi medyanı: kayıp karelerde 76, izlenen karelerde 883. PnP'nin iç nokta eşiği 30'dur; eşleşmelerin çoğu aykırıdır.

Kamera aynı bölgeye döndüğünde yerel harita yeniden eşleşir ve izleme kendiliğinden döner. Örtme deneyleri bunu ve sınırını gösterir. 90-124 arası 35 kare griye boyandı (lens kapağı). Gri karede nokta olmadığı için sayaç yeni harita başlatmadı; 125. karede izleme döndü; ana kesim 155 kare. 90-99 arası 10 kare boyandığında izleme 100-107'de döndü. Ama örtme yerel haritayı zayıflatmıştı: 108-118 art arda 11 kare kayboldu, sayaç 10'u aştı ve 118. karede yeni harita başladı. Ana kesim 91 kareye düştü. Örtmesiz koşuda 108-118 sorunsuz izlenmişti.

**Sınırdaki durum.** Kod aynı örtme deneyini her piksele ±1 gri düzeyi gürültü ekleyerek beş kez tekrarlar. Sonuç her seferinde değişti: yeniden başlatma 5 koşunun 4'ünde oldu; ana kesim 75 ile 170 kare arasında, kayıp kare 27 ile 42 arasında çıktı. Gözle görülmeyen bir fark haritanın bölünüp bölünmediğini belirledi. Başarısızlık çözümlemesinde tek koşuya güvenme; birkaç koşunun dağılımını raporla. Yeniden başlatma politikası haritayı bölebilir; ORB-SLAM3 Atlas ile eski haritayı saklar ve sonra birleştirir (ORBS3 §VI).

#### 11. Yer gerçeği olan TUM sırasında aynı ölçümün tekrarı

![Türetme kartı: 11. Yer gerçeği olan TUM sırasında aynı ölçümün tekrarı](gorsel/k5-tur-11.png)

*Türetme kartı: Yer gerçeği olan TUM sırasında aynı ölçümün tekrarı (adımlar numaralı).*

#### 12. Sonuçların README'ye ve Medium yazısına aktarılması

Ölçüm koşulu yazılmayan sayı başkası için anlamsızdır. README sırası:

1. **Veri.** Video kaynağı, çözünürlük, kare hızı, süre; seçim kuralı (pencere sayısı, *γ*); kalan kare sayısı.
2. **Kalibrasyon.** *K*, bozulma katsayıları, nereden geldiği; iki yönteme nasıl verildiği.
3. **Çıktı 1.** ATE RMSE (birimiyle), yol uzunluğuna oranı, RPE (*h* değeriyle), hizalama türü (Sim(3)), başvuru (COLMAP ya da yer gerçeği).
4. **Çıktı 2.** Aşama tablosu; işlemci, iş parçacığı sayısı, sürümler; tekrar sayısı; makinenin yükü.
5. **Çıktı 3.** Kaydedilen kare oranı; ortalama yeniden projeksiyon hatası ve tanımı (Bölüm 5).
6. **Başarısızlık.** Kayıp karelerin aralığı, nedeni (hız, keskinlik, eşleşme sayısı); başlatma çifti ve taban çizgisi.
7. **Sınırlar.** Ne çalıştırılmadı (burada ORB-SLAM3), hangi varsayım kullanıldı.

Kod iki tabloyu Markdown olarak `cikti/0025_olcum_tablosu.md` dosyasına yazar. Medium yazısı README'nin hikâyeleştirilmiş hâlidir: bir soru, bir şekil, bir sayı (Kendin yap).

### Elle örnek

Her ara sonucu yaz. Kodun 1. bölümü aynı sayıları basar.

#### Adım 1: şerit görüntüde Laplace varyansı ve bulanıklık

4×4 görüntü; her satır [0, 0, 4, 4] (dikey şeritler). Kenarlar sarmalı. *y* yönünde değer değişmez; Laplace yalnız *x* terimini taşır: Δ*I*(*x*) = *I*(*x* − 1) + *I*(*x* + 1) − 2*I*(*x*).

1. *x* = 0: *I*(3) + *I*(1) − 2*I*(0) = 4 + 0 − 0 = 4. *x* = 1: 0 + 4 − 0 = 4. *x* = 2: 0 + 4 − 8 = −4. *x* = 3: 4 + 0 − 8 = −4. Satır: [4, 4, −4, −4].
2. Ortalama 0; varyans (16 + 16 + 16 + 16)/4 = 16. Kod: `varyans 16.0`.
3. Bulanıklaştır: [1, 2, 1]/4 ile yatay. *B*(0) = (*I*(3) + 2*I*(0) + *I*(1))/4 = (4 + 0 + 0)/4 = 1; *B*(1) = (0 + 0 + 4)/4 = 1; *B*(2) = (0 + 8 + 4)/4 = 3; *B*(3) = (4 + 8 + 0)/4 = 3. Satır [1, 1, 3, 3].
4. Δ*B*: *x* = 0: 3 + 1 − 2 = 2; *x* = 1: 1 + 3 − 2 = 2; *x* = 2: 1 + 3 − 6 = −2; *x* = 3: 3 + 1 − 6 = −2. Varyans 4. Oran 4/16 = 0,25.
5. Fourier ile: şerit yalnız *u* = 1/4 frekansını (ve DC'yi) taşır. [1, 2, 1]/4'ün yanıtı (1 + cos 2*πu*)/2 = (1 + 0)/2 = 1/2; karesi 1/4. Bölüm 2'nin formülü oranı tam verir. Kod: `oran 0.2500; |H_G(1/4)|^2 = 0.2500`.

#### Adım 2: pencere seçimi

1. Pencere keskinlikleri [120, 95, 140, 60]. En büyüğü 140; indis 2.
2. Yerel medyan 300 olsun. Eşik *γm* = 0,5·300 = 150. 140 < 150: pencere elenir. Kod: `-> ele`.

#### Adım 3: çift sayısı

1. *N* = 200, *o* = 10: *oN* − *o*(*o* + 1)/2 = 2000 − 55 = 1945. Kapsamlı 200·199/2 = 19 900. Kod: `ardışık 1945`.
2. Projede *N* = 197: 1970 − 55 = 1915. Kod 4. bölüm veritabanından `1915` okur.

#### Adım 4: üç noktada Umeyama

*p*₁ = (0, 0, 0), *p*₂ = (2, 0, 0), *p*₃ = (0, 2, 0). Gerçek dönüşüm: *s* = 2, *R* = *z* ekseni çevresinde 90° ((*x*, *y*, *z*) ↦ (−*y*, *x*, *z*)), **t** = (1, 1, 0).

1. *q*ᵢ = 2*Rp*ᵢ + **t**: *q*₁ = (1, 1, 0); *Rp*₂ = (0, 2, 0), *q*₂ = (0, 4, 0) + (1, 1, 0) = (1, 5, 0); *Rp*₃ = (−2, 0, 0), *q*₃ = (−4, 0, 0) + (1, 1, 0) = (−3, 1, 0).
2. Ortalamalar: *μ*ₚ = (2/3, 2/3, 0), `μ_q = ((1 + 1 − 3)/3, (1 + 5 + 1)/3, 0) = (−1/3, 7/3, 0)`.
3. Merkezlenmiş: *p*′₁ = (−2/3, −2/3), *p*′₂ = (4/3, −2/3), *p*′₃ = (−2/3, 4/3) (*z* = 0). *σ*ₚ² = (1/3)(8/9 + 20/9 + 20/9) = 16/9 = 1,7778.
4. *q*′ = 2*Rp*′ olduğu için Σ = (1/3) Σ 2*Rp*′*p*′ᵀ = 2*RC*ₚ, *C*ₚ = (1/3) Σ *p*′*p*′ᵀ. `p'_1 p'_1ᵀ = (1/9)·[[4, 4], [4, 4]]`, `p'_2 p'_2ᵀ = (1/9)·[[16, −8], [−8, 4]]`, `p'_3 p'_3ᵀ = (1/9)·[[4, −8], [−8, 16]]`. Toplam `(1/9)·[[24, −12], [−12, 24]]`; bölü 3: `C_p = (1/9)·[[8, −4], [−4, 8]]`.
5. *RC*ₚ: *R*'nin 2×2 bloğu `[[0, −1], [1, 0]]`. `R C_p = (1/9)·[[4, −8], [8, −4]]`. `Σ = (1/9)·[[8, −16], [16, −8]] = [[0,8889; −1,7778], [1,7778; −0,8889]]`; üçüncü satır ve sütun sıfır. Kod aynı matrisi basar.
6. SVD: *C*ₚ'nin özdeğerleri 12/9 = 4/3 (özvektör (1, −1)/√2) ve 4/9 (özvektör (1, 1)/√2). `C_p = V_c ΛV_c^T` ise `Σ = (RV_c)(2Λ)V_c^T`: `U = RV_c`, *D* = diag(8/3, 8/9, 0), `V = V_c`. Kod: `tekil değerler [2.6667 0.8889 0.]`. Noktalar düzlemsel: *d*₃ = 0.
7. *S*: üçüncü sütunları **e**₃ seç. `det U det V = det R (det V_c)^2 = 1`; *S* = *I*. `R* = UV^T = RV_c V_c^T = R`. Doğru.
8. *s*\* = tr(*D*)/*σ*ₚ² = (8/3 + 8/9)/(16/9) = (32/9)/(16/9) = 2. `t* = μ_q − 2Rμ_p = (−1/3, 7/3) − 2(−2/3, 2/3) = (1, 1)`. Kod: `s = 2.0000`, `t = [1. 1. 0.]`.
9. Kalan hata: `σ_q^2 = s^2 σ_p^2 = 4·16/9 = 64/9`; *e*ₘᵢₙ² = 64/9 − (32/9)²/(16/9) = 64/9 − 64/9 = 0. Gürültüsüz veride ATE sıfırdır.

#### Adım 5: ATE ve ortalama

1. Hizalama sonrası dört artık: 0,03; 0,04; 0,05; 0 m. Kareler: 0,0009; 0,0016; 0,0025; 0. Toplam 0,0050; ortalama 0,00125; karekök 0,0354 m.
2. Düz ortalama 0,03 m. RMSE büyük artığı daha çok tartar. Kod: `RMSE 0.0354, ortalama 0.0300`.

#### Adım 6: başlatmada paralaks

1. *b* = 0,01 m: *ν* = *fb*/*Z* = 517,3·0,01 = 5,17 px; göreli hata 1/*ν* = 0,1933; açı 2 arctan(0,005) = 0,573°.
2. *b* = 0,1 m: *ν* = 51,73 px; 1/*ν* = 0,0193; açı 5,725°. Kod iki satırı da basar.

### Kod: kare seçimi, COLMAP, görsel odometri, hizalama ve ölçüm

Dosya: `asama-4/kod/0025_colmap_vo_projesi.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0025_colmap_vo_projesi.py`. Süre yaklaşık 5 dakika; çoğu COLMAP'in eşleme ve mapper aşamasıdır. Tohum sabit (`cv2.setRNGSeed(0)`, `pycolmap.set_random_seed(0)`, `default_rng(0)`); görsel odometrinin üç tekrarı aynı pozları verdi. COLMAP çok iş parçacıklı çalışır; yedi çalıştırmada 3B nokta sayısı yaklaşık 28 980-29 040 arasında, yer gerçeğine ATE 0,0067-0,0069 m arasında kaldı. Aşağıdaki çıktı bu aralıktaki bir çalıştırmadır; önceki sürümdeki COLMAP sayıları biraz farklıydı. Ortam: Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1, OpenCV contrib 5.1.0, pycolmap 4.2.1, Windows 11, AMD Ryzen 7 9700X (8 çekirdek, 16 mantıksal), yalnız CPU. Ölçüm sırasında makinede başka işler çalışıyordu; süreler bu yükü yansıtır. Girdi: `asama-4/veri/tum/rgbd_dataset_freiburg1_xyz/`; yoksa kod indirme adresini yazar. Ara dosyalar `asama-4/.denetim/0025_ara/` altındadır. Kendi videon için: `python 0025_colmap_vo_projesi.py --video yol.mp4`. Bu makinede kamera yok; kamera videosuyla çalıştırılmadı. Yol, 798 TUM karesi bir MJPG dosyasına (30 FPS) yazılarak denendi:

```
python -c "import cv2; from pathlib import Path; V = Path('asama-4/veri/tum/rgbd_dataset_freiburg1_xyz'); L = [s.split()[1] for s in open(V / 'rgb.txt') if not s.startswith('#')]; vw = cv2.VideoWriter('asama-4/.denetim/0025_ara/tum_fr1_xyz.avi', cv2.VideoWriter_fourcc(*'MJPG'), 30, (640, 480)); [vw.write(cv2.imread(str(V / f))) for f in L]; vw.release()"
python asama-4/kod/0025_colmap_vo_projesi.py --video asama-4/.denetim/0025_ara/tum_fr1_xyz.avi
```

```
798 kare okundu, 197 kare yazıldı: C:\iyex\githup\ml-yol-haritasi\asama-4\.denetim\0025_ara\video_kareleri
```

Videodaki 798 karenin hepsi okundu; seçim 197 kare bıraktı. MJPG sıkıştırması keskinliği değiştirdiği için seçilen kareler PNG'den seçilenlerle aynı olmak zorunda değildir.

**Tek dosyada üç betik.** Müfredat "kare çıkarma ve seçme betiği", "hizalama ve hata betiği" ve "süre tablosu" ister. Üçü aynı dosyadadır: `--video` bayrağı kare çıkarma ve seçmeyi tek başına çalıştırır; `umeyama`, `ate_rmse`, `rpe`, `tum_yorunge_oku` ve `iliskilendir` herhangi iki TUM biçimli yörüngeyi karşılaştırır; 7. bölüm süre tablosunu yazar.

**Yardımcı fonksiyonlar.**

- `laplace_varyansi(gri)`: `cv2.Laplacian(..., ksize=1)` çıktısının varyansı (Bölüm 2). `laplace_periyodik(a)`: aynı çekirdek, `np.roll` ile sarmalı kenar; Parseval denetimi için.
- `tum_listesi()`, `video_kareleri(yol)`: TUM `rgb.txt` ya da video dosyasından (zaman, kare).
- `pencere_sec(s)`: 200 pencere, pencerenin en keskini, ±5 pencerelik yerel medyan, *γ* = 0,5 eşiği (Bölüm 3). Sabit adım için her pencerenin ilk karesini de döndürür.
- `ardisik_cift_sayisi(n, o)`: Σᵢ min(*o*, *n* − 1 − *i*) (Bölüm 4).
- `umeyama(P, Q)`: Bölüm 7'nin adımları satır satır: ortalama, *σ*ₚ², Σ, SVD, *S*, *R*, *s*, **t**. `ate_rmse(P, Q)`: hizala, artıklar, RMSE. `rpe(...)`: Bölüm 8'in tanımı; `R_wc` ve merkezler alır; *h* ortak dizideki indis farkıdır.
- `tum_yorunge_oku(yol)`: TUM biçimini (zaman, `R_wc`, *C*) okur; ORB-SLAM3'ün `KeyFrameTrajectory.txt` dosyası da bu biçimdedir. `iliskilendir(t, t_ref)`: en yakın zaman, 20 ms sınırı.
- `eslestir`: ORB tanımlayıcıları için Hamming kaba kuvvet, *k* = 2 ve oran testi 0,8. `ucgenle`: `triangulatePoints` ve dört süzgeç (pozitif derinlik iki kamerada, iki yeniden projeksiyon < 2 px, açı). `gorsel_odometri`: Bölüm 6'nın beş adımı; süreleri dört aşamaya ayırır; olayları (başlatma, kayıp, yeniden başlatma, ilk çiftin pozu, PnP iç nokta artıkları) döndürür.

**Bölümler.**

1. Elle örneğin bütün sayıları.
2. İlk karede Parseval denetimi; altı *σ* değerinde Laplace varyansı.
3. Video yazma-okuma denemesi; 798 karede keskinlik; 200 pencere ve eleme; bozulma giderme ve kareleri yazma; ORB-SLAM3 için `rgb.txt`.
4. pycolmap ile üç aşama ve süreleri; veritabanından nokta ve çift sayısı; kaydedilen kare oranı; iki tanımla yeniden projeksiyon hatası; pozların çıkarılması (*C* = −*R*ᵀ*t*).
5. Görsel odometri: ısınma, üç tekrar, kare başına medyan süre.
6. Umeyama'nın pycolmap ile karşılaştırılması ve yansıma denetimi; yer gerçeği ilişkilendirmesi; dört (ORB-SLAM3 çıktısı varsa altı) karşılaştırma. Dördüncüsü COLMAP'i VO'nun 185 karesinde ölçer; her satır en büyük artığı ve karesini de basar.
7. Süre ve hata tabloları; `cikti/0025_olcum_tablosu.md`.
8. Başarısızlık deneyleri: kötü ilk değer (ve aynı dizide varsayılan süzgeç), iki örtme, ±1 gri düzeyi gürültüyle beş tekrar, sabit adım; kayıp karelerin çözümlemesi.
9. Dört şekil.

```
"""Ders 0025 — Proje: 200 karelik videoda COLMAP ve ORB-SLAM3.

Bölümler:
  1. Elle örnek: şerit görüntüde Laplace varyansı, pencere seçimi, çift sayısı, Umeyama, paralaks.
  2. Laplace varyansının Fourier (Parseval) karşılığı ve bulanıklıkla tekdüze düşüşü.
  3. Kare çıkarma ve seçme: video denemesi, 798 karede keskinlik, 200 pencere, bulanık eleme,
     bozulma giderme, ORB-SLAM3 girdisi (rgb.txt).
  4. COLMAP (pycolmap): öznitelik, ardışık eşleme, artımlı mapper; aşama süreleri;
     kaydedilen kare oranı; ortalama yeniden projeksiyon hatasının elle hesabı.
  5. Görsel odometri (ORB + esas matris + PnP): ORB-SLAM3'ün yerine, kare başına ms.
  6. Hizalama ve hata: Umeyama Sim(3) (pycolmap ile karşılaştırma), ATE RMSE ve RPE;
     başvuru COLMAP; yer gerçeği (TUM groundtruth) ile tekrar; ORB-SLAM3 çıktısı varsa o da.
  7. Süre tablosu (Markdown).
  8. Başarısızlık çözümlemesi: kötü ilk değer, izleme kaybı (örtme), sabit adım ile seçim.
  9. Şekiller.

Çalıştırma: asama-4\\.venv\\Scripts\\python.exe asama-4\\kod\\0025_colmap_vo_projesi.py
Kendi videon için: ... 0025_colmap_vo_projesi.py --video yol.mp4 (bu makinede kamera yok; çalıştırılmadı).
"""
import platform
import shutil
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pycolmap
import scipy
from scipy.spatial.transform import Rotation

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOK = Path(__file__).resolve().parents[1]               # asama-4
VERI = KOK / "veri" / "tum" / "rgbd_dataset_freiburg1_xyz"
CIKTI = KOK / "kod" / "cikti"
ARA = KOK / ".denetim" / "0025_ara"                      # yalnız bu dersin ara dosyaları
TUM_ADRES = "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz"

# TUM fr1 RGB kamerası (cvg.cit.tum.de, file_formats sayfası): fx fy cx cy, d0..d4 = k1 k2 p1 p2 k3
K = np.array([[517.3, 0.0, 318.6], [0.0, 516.5, 255.3], [0.0, 0.0, 1.0]])
DIST = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])
N_PENCERE = 200          # hedef kare sayısı = pencere sayısı
GAMMA_BULANIK = 0.5      # pencerenin en iyisi yerel medyanın %50'sinin altındaysa ele
YEREL_YARICAP = 5        # yerel medyan: ±5 pencere
YEREL_KARE = 5           # görsel odometride yerel harita: son 5 iyi kare
OVERLAP = 10             # ardışık eşlemede komşu sayısı
np.set_printoptions(precision=4, suppress=True)


# ---------------------------------------------------------------- yardımcılar
def laplace_varyansi(gri):
    """4-komşu Laplace (ksize=1: [0 1 0; 1 -4 1; 0 1 0]) çıktısının varyansı."""
    return float(cv2.Laplacian(gri, cv2.CV_64F, ksize=1).var())


def laplace_periyodik(a):
    """Aynı çekirdek, kenarda sarmalı (periyodik) sınırla; Fourier denetimi için."""
    return (np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1) - 4 * a)


def tum_listesi(kok=VERI):
    """rgb.txt: (zaman damgası, göreli yol) listesi."""
    if not (kok / "rgb.txt").exists():
        sys.exit(f"Veri yok: {kok}\nİndir ve aç: {TUM_ADRES}")
    return [(float(t), f) for t, f in
            (s.split() for s in open(kok / "rgb.txt") if not s.startswith("#"))]


def video_kareleri(yol):
    """Videodan kare çıkarma: (zaman_s, BGR kare). Kendi videon için kullanılır."""
    cap = cv2.VideoCapture(str(yol))
    if not cap.isOpened():
        raise IOError(f"açılamadı: {yol}")
    while True:
        ok, kare = cap.read()
        if not ok:
            break
        yield cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, kare
    cap.release()


def pencere_sec(s, n_pencere=N_PENCERE, gamma=GAMMA_BULANIK, r=YEREL_YARICAP):
    """Her pencerenin en keskin karesi; yerel medyanın gamma katından düşükse elenir."""
    pencereler = np.array_split(np.arange(len(s)), n_pencere)
    en_iyi = np.array([p[np.argmax(s[p])] for p in pencereler])
    ilk = np.array([p[0] for p in pencereler])
    b = s[en_iyi]
    yerel = np.array([np.median(b[max(0, k - r):k + r + 1]) for k in range(len(b))])
    tut = b >= gamma * yerel
    return en_iyi, ilk, yerel, tut


def ardisik_cift_sayisi(n, o):
    """Her i için i+1..i+o (dizinin içinde kalanlar): sum_i min(o, n-1-i)."""
    return int(sum(min(o, n - 1 - i) for i in range(n)))


def umeyama(P, Q):
    """Q ≈ s R P + t için kapalı çözüm (Bölüm 6). P, Q: (n, 3)."""
    n = len(P)
    mp, mq = P.mean(0), Q.mean(0)
    Pc, Qc = P - mp, Q - mq
    sp2 = (Pc ** 2).sum() / n                      # sigma_p^2
    S = Qc.T @ Pc / n                              # Sigma = (1/n) sum q' p'^T
    U, D, Vt = np.linalg.svd(S)
    W = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:   # yansımayı engelle
        W[2, 2] = -1.0
    R = U @ W @ Vt
    s = float((D * np.diag(W)).sum() / sp2)
    t = mq - s * R @ mp
    return s, R, t


def ate_rmse(P, Q):
    """Sim(3) hizalı mutlak yörünge hatası: sqrt(mean ||q - (sRp+t)||^2)."""
    s, R, t = umeyama(P, Q)
    e = np.linalg.norm(Q - (s * (R @ P.T).T + t), axis=1)
    return float(np.sqrt((e ** 2).mean())), e, (s, R, t)


def rpe(Rq, Cq, Rp, Cp, s, h):
    """Göreli poz hatası. R*: dünyadan-kameraya değil, kameradan-dünyaya dönme (R_wc); C*: merkez.
    Tahminin ötelemesi s ile ölçeklenir. h: ortak dizide indis farkı (kayıp karelerin iki yanı
    ardışık sayılır). Dönüş: öteleme RMSE, ortalama açı (derece)."""
    et, ea = [], []
    for i in range(len(Cq) - h):
        j = i + h
        dRq, dtq = Rq[i].T @ Rq[j], Rq[i].T @ (Cq[j] - Cq[i])
        dRp, dtp = Rp[i].T @ Rp[j], Rp[i].T @ (Cp[j] - Cp[i]) * s
        RE = dRq.T @ dRp
        et.append(np.linalg.norm(dRq.T @ (dtp - dtq)))
        ea.append(np.degrees(np.arccos(np.clip((np.trace(RE) - 1) / 2, -1, 1))))
    et = np.array(et)
    return float(np.sqrt((et ** 2).mean())), float(np.mean(ea))


def tum_yorunge_oku(yol):
    """TUM biçimi: t tx ty tz qx qy qz qw -> zaman, R_wc, C."""
    a = np.loadtxt(yol, comments="#")
    return a[:, 0], Rotation.from_quat(a[:, 4:8]).as_matrix(), a[:, 1:4]


def iliskilendir(t_ara, t_ref, en_cok=0.02):
    """Her t_ara için en yakın t_ref; fark en_cok saniyeden küçükse (TUM associate kuralı)."""
    j = np.clip(np.searchsorted(t_ref, t_ara), 1, len(t_ref) - 1)
    j = np.where(np.abs(t_ref[j - 1] - t_ara) < np.abs(t_ref[j] - t_ara), j - 1, j)
    return j, np.abs(t_ref[j] - t_ara) < en_cok


def ozet(ms):
    ms = np.asarray(ms)
    return float(np.median(ms)), float(np.percentile(ms, 95))


# ---------------------------------------------------------------- görsel odometri
ORB = cv2.ORB_create(nfeatures=2000, scaleFactor=1.2, nlevels=8, fastThreshold=20)
BF = cv2.BFMatcher(cv2.NORM_HAMMING)


def eslestir(d_sorgu, d_hedef, oran=0.8):
    """knn (k=2) + oran testi; (sorgu_idx, hedef_idx) dizisi."""
    if d_sorgu is None or d_hedef is None or len(d_sorgu) < 2 or len(d_hedef) < 2:
        return np.empty((0, 2), int)
    m = [(a.queryIdx, a.trainIdx) for x in BF.knnMatch(d_sorgu, d_hedef, k=2)
         if len(x) == 2 for a, b in [x] if a.distance < oran * b.distance]
    return np.array(m, int).reshape(-1, 2)


def izdusum(R, t, X):
    x = (K @ (R @ X.T + t.reshape(3, 1))).T
    return x[:, :2] / x[:, 2:3]


def ucgenle(R1, t1, R2, t2, x1, x2, min_aci):
    """İki pozdan DLT üçgenleme (Ders 0017) + süzgeç: iki kamerada pozitif derinlik,
    yeniden projeksiyon < 2 px, üçgenleme açısı > min_aci derece."""
    P1 = K @ np.hstack([R1, t1.reshape(3, 1)])
    P2 = K @ np.hstack([R2, t2.reshape(3, 1)])
    Xh = cv2.triangulatePoints(P1, P2, x1.T.astype(np.float64), x2.T.astype(np.float64))
    X = (Xh[:3] / Xh[3]).T
    z1 = (R1 @ X.T + t1.reshape(3, 1))[2]
    z2 = (R2 @ X.T + t2.reshape(3, 1))[2]
    e1 = np.linalg.norm(izdusum(R1, t1, X) - x1, axis=1)
    e2 = np.linalg.norm(izdusum(R2, t2, X) - x2, axis=1)
    C1, C2 = -R1.T @ t1, -R2.T @ t2
    a, b = X - C1, X - C2
    cosa = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    aci = np.degrees(np.arccos(np.clip(cosa, -1, 1)))
    iyi = (z1 > 0) & (z2 > 0) & (e1 < 2) & (e2 < 2) & (aci > min_aci) & np.isfinite(X).all(1)
    return X, iyi, aci


def gorsel_odometri(kareler, ilk_paralaks=20.0, ilk_min_aci=1.0, min_aci=1.0, min_ic=30,
                    kayip_sinir=10, tohum=0):
    """İz (track) tabanlı monoküler görsel odometri. kareler: gri görüntü listesi.
    Her ORB noktası bir ize bağlanır. İz ilk görüldüğü karenin pozunu ve pikselini saklar.
    Açı yeterince büyüyünce iz, ilk gözlem ile şimdiki kare arasında üçgenlenir (3B nokta).
    Poz: bir önceki iyi karenin 3B'li izleriyle PnP. Dönüş: (R_cw, t_cw) ya da None,
    kesim (segment) no, aşama süreleri, kare başına toplam ms, olaylar."""
    cv2.setRNGSeed(tohum)                        # OpenCV RNG tohumu: koşu tekrarlanabilir olsun
    n = len(kareler)
    poz, kesim = [None] * n, np.full(n, -1)
    sure = {k: np.zeros(n) for k in ("öznitelik", "eşleme", "poz", "üçgenleme")}
    olay = dict(ilk=[], kayip=[], yeniden_baslat=[], ilk_aci=[], ilk_nokta=[], ilk_poz=[],
                yeniden_proj=[], iz=[])
    durum, ref, onceki, seg, ardisik_kayip = "bos", None, None, -1, 0
    son_kareler = []
    iz_kare, iz_px, iz_X = [], [], []           # her iz: ilk kare, ilk piksel, 3B (ya da nan)

    def yeni_iz(kare_no, p):
        bas = len(iz_kare)
        iz_kare.extend([kare_no] * len(p))
        iz_px.extend(list(p))
        iz_X.extend([np.full(3, np.nan)] * len(p))
        return np.arange(bas, bas + len(p))

    for i, g in enumerate(kareler):
        t0 = time.perf_counter()
        kp, des = ORB.detectAndCompute(g, None)
        pts = np.float32([k.pt for k in kp]).reshape(-1, 2)
        t1 = time.perf_counter()
        sure["öznitelik"][i] = (t1 - t0) * 1e3
        if durum == "bos":                       # başlatmanın referans karesi
            if len(kp) >= 200:
                ref = dict(i=i, pts=pts, des=des)
                durum = "ilk"
            continue
        if durum == "ilk":                       # iki görüntüden başlatma (Ders 0016-0017)
            m = eslestir(des, ref["des"])
            t2 = time.perf_counter()
            sure["eşleme"][i] = (t2 - t1) * 1e3
            if len(m) < 100:
                if len(kp) >= 200 and len(m) < 30:      # referans işe yaramıyor: yenile
                    ref = dict(i=i, pts=pts, des=des)
                continue
            x1, x2 = ref["pts"][m[:, 1]], pts[m[:, 0]]
            if np.median(np.linalg.norm(x2 - x1, axis=1)) < ilk_paralaks:
                continue                         # paralaks yetersiz: bekle
            E, mk = cv2.findEssentialMat(x1, x2, K, cv2.RANSAC, 0.999, 1.0)
            if E is None or E.shape != (3, 3):
                continue
            _, R, t, mk = cv2.recoverPose(E, x1, x2, K, mask=mk)
            ic = mk.ravel() > 0
            X, iyi, aci = ucgenle(np.eye(3), np.zeros(3), R, t.ravel(), x1[ic], x2[ic], ilk_min_aci)
            if iyi.sum() < 50:
                continue
            seg += 1
            iz_kare.clear(); iz_px.clear(); iz_X.clear()
            poz[ref["i"]], kesim[ref["i"]] = (np.eye(3), np.zeros(3)), seg
            poz[i], kesim[i] = (R, t.ravel()), seg
            izler = yeni_iz(i, pts)
            for q, Xq in zip(m[ic][iyi, 0], X[iyi]):
                iz_X[izler[q]] = Xq
            olay["ilk"].append((ref["i"], i))
            olay["ilk_aci"].append(float(np.median(aci[iyi])))
            olay["ilk_nokta"].append(int(iyi.sum()))
            olay["ilk_poz"].append((R, t.ravel()))
            onceki = dict(i=i, pts=pts, des=des, iz=izler,
                          uc3=np.array([np.isfinite(iz_X[k][0]) for k in izler], bool))
            son_kareler = [onceki]
            durum = "izle"
            sure["poz"][i] = (time.perf_counter() - t2) * 1e3
            continue
        # ---- izleme: yerel harita (son YEREL_KARE iyi karenin 3B'li izleri) ile PnP (Ders 0023)
        yerel = {}
        for fr in son_kareler:                   # eskiden yeniye: aynı izde en yeni tanımlayıcı kalır
            yerel.update(zip(fr["iz"][fr["uc3"]].tolist(), fr["des"][fr["uc3"]]))
        y_iz = np.array(list(yerel.keys()), int)
        y_des = np.array(list(yerel.values()), np.uint8).reshape(-1, 32)
        m3 = eslestir(des, y_des)
        m = eslestir(des, onceki["des"])         # 3B'siz izlerin devamı için önceki kare
        t2 = time.perf_counter()
        sure["eşleme"][i] = (t2 - t1) * 1e3
        basarili, n_ic = False, 0
        if len(m3) >= min_ic:
            obj = np.array([iz_X[k] for k in y_iz[m3[:, 1]]])
            img = pts[m3[:, 0]].astype(np.float64)
            ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, K, None, iterationsCount=100,
                                                 reprojectionError=2.0, confidence=0.999,
                                                 flags=cv2.SOLVEPNP_EPNP)
            n_ic = 0 if inl is None else len(inl)
            if ok and n_ic >= min_ic:
                inl = inl.ravel()
                rv, tv = cv2.solvePnPRefineLM(obj[inl], img[inl], K, None, rv, tv)
                R, t = cv2.Rodrigues(rv)[0], tv.ravel()
                e = np.linalg.norm(izdusum(R, t, obj[inl]) - img[inl], axis=1)
                olay["yeniden_proj"].append(e)
                poz[i], kesim[i] = (R, t), seg
                basarili = True
        olay["iz"].append((i, len(m3), n_ic))
        t3 = time.perf_counter()
        sure["poz"][i] = (t3 - t2) * 1e3
        if not basarili:
            olay["kayip"].append(i)
            ardisik_kayip += 1
            if ardisik_kayip > kayip_sinir and len(kp) >= 200:   # uzun kayıp: yeni harita
                olay["yeniden_baslat"].append(i)
                ref = dict(i=i, pts=pts, des=des)
                durum, ardisik_kayip = "ilk", 0
            continue
        ardisik_kayip = 0
        # ---- iz devamı: PnP iç noktaları 3B izini; önceki kareyle 3B'siz eşleşmeler izini sürdürür
        izler = yeni_iz(i, pts)
        tid = onceki["iz"][m[:, 1]] if len(m) else np.zeros(0, int)
        uc = np.array([not np.isfinite(iz_X[k][0]) for k in tid], bool)
        izler[m[uc, 0]] = tid[uc]
        izler[m3[inl, 0]] = y_iz[m3[inl, 1]]
        aday = m[uc, 0]
        aday = aday[izler[aday] == tid[uc]]      # 3B izine geçen nokta aday olmaz
        # ---- üçgenleme: 3B'siz izler, ilk gözlem karesine göre gruplanır
        ilk_k = np.array([iz_kare[izler[q]] for q in aday], int)
        for f in np.unique(ilk_k):
            if poz[f] is None or f == i:
                continue
            qq = aday[ilk_k == f]
            x1 = np.array([iz_px[izler[q]] for q in qq], np.float64)
            X, iyi, _ = ucgenle(poz[f][0], poz[f][1], R, t, x1, pts[qq].astype(np.float64), min_aci)
            for q, Xq in zip(qq[iyi], X[iyi]):
                iz_X[izler[q]] = Xq
        sure["üçgenleme"][i] = (time.perf_counter() - t3) * 1e3
        onceki = dict(i=i, pts=pts, des=des, iz=izler,
                      uc3=np.array([np.isfinite(iz_X[k][0]) for k in izler], bool))
        son_kareler = (son_kareler + [onceki])[-YEREL_KARE:]
    toplam = sum(sure.values())
    return poz, kesim, sure, toplam, olay


def merkez_ve_donme(poz_listesi):
    """(R_cw, t_cw) -> (R_wc, C = -R_cw^T t_cw)."""
    return (np.array([R.T for R, t in poz_listesi]),
            np.array([-R.T @ t for R, t in poz_listesi]))


# ---------------------------------------------------------------- ana akış
def main():
    t_bas = time.perf_counter()
    ARA.mkdir(parents=True, exist_ok=True)
    CIKTI.mkdir(parents=True, exist_ok=True)
    cv2.setRNGSeed(0)
    pycolmap.set_random_seed(0)
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
          f"OpenCV {cv2.__version__}, pycolmap {pycolmap.__version__}, "
          f"OpenCV iş parçacığı {cv2.getNumThreads()}")

    # ============================================================ 1. Elle örnek
    print("\n== 1. Elle örnek ==")
    serit = np.tile(np.array([0, 0, 4, 4], float), (4, 1))
    lap = laplace_periyodik(serit)
    bul = (np.roll(serit, 1, 1) + 2 * serit + np.roll(serit, -1, 1)) / 4
    lapb = laplace_periyodik(bul)
    print(f"şerit satırı {serit[0]} -> Laplace {lap[0]}, varyans {lap.var():.1f}")
    print(f"[1 2 1]/4 bulanık {bul[0]} -> Laplace {lapb[0]}, varyans {lapb.var():.1f}, "
          f"oran {lapb.var() / lap.var():.4f}; |H_G(1/4)|^2 = {((1 + np.cos(np.pi / 2)) / 2) ** 2:.4f}")
    pen = np.array([120.0, 95.0, 140.0, 60.0])
    print(f"pencere {pen}: seçilen indis {int(np.argmax(pen))}, değer {pen.max():.0f}; "
          f"yerel medyan 300 ise eşik {GAMMA_BULANIK * 300:.0f} -> "
          f"{'tut' if pen.max() >= GAMMA_BULANIK * 300 else 'ele'}")
    print(f"çift sayısı N=200, o=10: ardışık {ardisik_cift_sayisi(200, 10)} "
          f"(formül 10N-55 = {10 * 200 - 55}); kapsamlı {200 * 199 // 2}")
    p = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], float)
    Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
    q = (2 * (Rz @ p.T)).T + np.array([1, 1, 0])
    s_, R_, t_ = umeyama(p, q)
    Pc = p - p.mean(0)
    print(f"Umeyama: q = {q.tolist()}; mu_p {p.mean(0)}, mu_q {q.mean(0)}; "
          f"sigma_p^2 = {(Pc ** 2).sum() / 3:.4f}")
    Sig = (q - q.mean(0)).T @ Pc / 3
    print(f"Sigma =\n{Sig}\ntekil değerler {np.linalg.svd(Sig)[1]}")
    print(f"s = {s_:.4f}, R =\n{R_}\nt = {t_}")
    e = np.array([0.03, 0.04, 0.05, 0.0])
    print(f"ATE örnek: artıklar {e} -> RMSE {np.sqrt((e ** 2).mean()):.4f}, ortalama {e.mean():.4f}")
    for b in (0.01, 0.1):
        nu = K[0, 0] * b / 1.0
        print(f"paralaks: f=517.3, Z=1 m, b={b} m -> disparite nu = {nu:.2f} px; 1 px hata -> "
              f"göreli derinlik hatası {1 / nu:.4f}; açı {np.degrees(2 * np.arctan(b / 2)):.3f} derece")

    # ============================================================ 2. Laplace varyansı ve Fourier
    print("\n== 2. Laplace varyansı: Parseval denetimi ve bulanıklık ==")
    liste = tum_listesi()
    g0 = cv2.imread(str(VERI / liste[0][1]), cv2.IMREAD_GRAYSCALE).astype(np.float64)
    L = laplace_periyodik(g0)
    H, W = g0.shape
    u = np.fft.fftfreq(W)[None, :]
    v = np.fft.fftfreq(H)[:, None]
    HL = 2 * np.cos(2 * np.pi * u) + 2 * np.cos(2 * np.pi * v) - 4
    F = np.fft.fft2(g0)
    var_fourier = (np.abs(HL * F) ** 2).sum() / (H * W) ** 2
    print(f"ilk kare: periyodik Laplace varyansı {L.var():.4f}; Fourier toplamı {var_fourier:.4f}; "
          f"göreli fark {abs(L.var() - var_fourier) / L.var():.2e} (eşik 1e-9)")
    print(f"ilk kare: cv2.Laplacian (yansımalı kenar) varyansı {laplace_varyansi(g0.astype(np.uint8)):.4f}")
    onceki = np.inf
    tekduze = True
    for sg in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        b = g0 if sg == 0 else cv2.GaussianBlur(g0, (0, 0), sg)
        vv = laplace_varyansi(b)
        tekduze &= vv < onceki
        onceki = vv
        print(f"  Gauss sigma = {sg:.1f}: Laplace varyansı {vv:9.3f}")
    print(f"sigma arttıkça tekdüze azalıyor mu: {tekduze}")

    # ============================================================ 3. Kare çıkarma ve seçme
    print("\n== 3. Kare çıkarma ve seçme ==")
    deneme = ARA / "0025_deneme.avi"
    vw = cv2.VideoWriter(str(deneme), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
    for _, f in liste[:30]:
        vw.write(cv2.imread(str(VERI / f)))
    vw.release()
    vk = list(video_kareleri(deneme))
    print(f"video denemesi: 30 kare yazıldı, {len(vk)} kare okundu; son zaman {vk[-1][0]:.4f} s; "
          f"ilk kare keskinliği PNG {laplace_varyansi(cv2.cvtColor(cv2.imread(str(VERI / liste[0][1])), cv2.COLOR_BGR2GRAY)):.1f}, "
          f"MJPG {laplace_varyansi(cv2.cvtColor(vk[0][1], cv2.COLOR_BGR2GRAY)):.1f}")
    zaman = np.array([t for t, _ in liste])
    t_k0 = time.perf_counter()
    s = np.array([laplace_varyansi(cv2.imread(str(VERI / f), cv2.IMREAD_GRAYSCALE)) for _, f in liste])
    t_k1 = time.perf_counter()
    print(f"{len(liste)} kare, süre {zaman[-1] - zaman[0]:.2f} s, ortalama hız "
          f"{(len(liste) - 1) / (zaman[-1] - zaman[0]):.2f} Hz; keskinlik süresi {(t_k1 - t_k0):.2f} s "
          f"({(t_k1 - t_k0) / len(liste) * 1e3:.2f} ms/kare)")
    print(f"keskinlik yüzdelikleri (0, 5, 50, 95, 100): {np.percentile(s, [0, 5, 50, 95, 100]).round(1)}")
    en_iyi, ilk, yerel, tut = pencere_sec(s)
    secim = en_iyi[tut]
    print(f"{N_PENCERE} pencere (uzunluk {min(len(p) for p in np.array_split(np.arange(len(s)), N_PENCERE))}-"
          f"{max(len(p) for p in np.array_split(np.arange(len(s)), N_PENCERE))}); elenen pencere {int((~tut).sum())}: "
          f"{np.where(~tut)[0].tolist()}; seçilen kare {len(secim)}")
    print(f"seçilen karelerin keskinlik medyanı {np.median(s[secim]):.1f}; her pencerenin ilk karesi "
          f"(sabit adım) medyanı {np.median(s[ilk]):.1f}; sabit adımda eşik altı {int((s[ilk] < GAMMA_BULANIK * yerel).sum())}")
    kdir = ARA / "kareler"
    if kdir.exists():
        shutil.rmtree(kdir)
    kdir.mkdir(parents=True)
    adlar, gri_kareler, ts = [], [], []
    for j, k in enumerate(secim):
        bgr = cv2.undistort(cv2.imread(str(VERI / liste[k][1])), K, DIST)   # yeni K = K
        ad = f"{j:03d}_{liste[k][0]:.6f}.png"
        cv2.imwrite(str(kdir / ad), bgr)
        adlar.append(ad)
        gri_kareler.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        ts.append(liste[k][0])
    ts = np.array(ts)
    xy = np.array([[0, 0], [639, 0], [0, 479], [639, 479]], np.float64).reshape(-1, 1, 2)
    duz = cv2.undistortPoints(xy, K, DIST, P=K).reshape(-1, 2)
    print(f"bozulma giderme: köşe pikselleri {xy.reshape(-1, 2).tolist()} -> {duz.round(2).tolist()}")
    odir = ARA / "orbslam3"
    odir.mkdir(exist_ok=True)
    with open(odir / "rgb.txt", "w") as fh:
        fh.write("# 0025: seçilen kareler (bozulmalı özgün PNG; TUM1.yaml ile)\n# timestamp filename\n")
        for k in secim:
            fh.write(f"{liste[k][0]:.6f} {liste[k][1]}\n")
    print(f"ORB-SLAM3 girdisi yazıldı: {odir / 'rgb.txt'} ({len(secim)} satır)")

    # ============================================================ 4. COLMAP
    print("\n== 4. COLMAP (pycolmap) ==")
    cdir = ARA / "colmap"
    if cdir.exists():
        shutil.rmtree(cdir)
    (cdir / "sparse").mkdir(parents=True)
    db = cdir / "database.db"
    oku = pycolmap.ImageReaderOptions()
    oku.camera_model = "PINHOLE"
    oku.camera_params = f"{K[0, 0]},{K[1, 1]},{K[0, 2]},{K[1, 2]}"
    cik = pycolmap.FeatureExtractionOptions()
    cik.num_threads = -1
    tc0 = time.perf_counter()
    pycolmap.extract_features(db, kdir, image_names=adlar, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=oku, extraction_options=cik, device=pycolmap.Device.cpu)
    tc1 = time.perf_counter()
    eo = pycolmap.SequentialPairingOptions()
    eo.overlap = OVERLAP
    eo.quadratic_overlap = False
    eo.loop_detection = False
    pycolmap.match_sequential(db, pairing_options=eo, device=pycolmap.Device.cpu)
    tc2 = time.perf_counter()
    mo = pycolmap.IncrementalPipelineOptions()
    mo.ba_refine_focal_length = False
    mo.ba_refine_principal_point = False
    mo.ba_refine_extra_params = False
    mo.mapper.abs_pose_refine_focal_length = False
    mo.mapper.abs_pose_refine_extra_params = False
    mo.random_seed = 0
    modeller = pycolmap.incremental_mapping(db, kdir, cdir / "sparse", options=mo)
    tc3 = time.perf_counter()
    vt = pycolmap.Database.open(db)
    n_kp = [vt.num_keypoints_for_image(im.image_id) for im in vt.read_all_images()]
    n_cift, n_dog = vt.num_matched_image_pairs(), vt.num_verified_image_pairs()
    vt.close()
    colmap_sure = {"öznitelik": tc1 - tc0, "eşleme": tc2 - tc1, "mapper": tc3 - tc2}
    print(f"öznitelik: {len(n_kp)} görüntü, nokta medyanı {int(np.median(n_kp))}, süre {tc1 - tc0:.2f} s")
    print(f"eşleme: eşlenen çift {n_cift} (formül {ardisik_cift_sayisi(len(adlar), OVERLAP)}), "
          f"geometrik doğrulanmış {n_dog}; süre {tc2 - tc1:.2f} s")
    print(f"mapper: {len(modeller)} model, boyutlar {[m.num_reg_images() for m in modeller.values()]}; "
          f"süre {tc3 - tc2:.2f} s")
    rec = max(modeller.values(), key=lambda m: m.num_reg_images())
    rec.update_point_3d_errors()
    n_reg = rec.num_reg_images()
    print(f"kaydedilen kare oranı: {n_reg}/{len(adlar)} = {n_reg / len(adlar):.4f}; 3B nokta "
          f"{rec.num_points3D()}, ortalama iz uzunluğu {rec.compute_mean_track_length():.2f}")
    hatalar, nokta_ort = [], []
    for pid, P3 in rec.points3D.items():
        ee = []
        for el in P3.track.elements:
            im = rec.images[el.image_id]
            pr = im.project_point(P3.xyz)
            ee.append(np.linalg.norm(pr - im.points2D[el.point2D_idx].xy))
        hatalar += ee
        nokta_ort.append(np.mean(ee))
    print(f"ortalama yeniden projeksiyon hatası: COLMAP {rec.compute_mean_reprojection_error():.4f} px; "
          f"elle nokta başına ortalamaların ortalaması {np.mean(nokta_ort):.4f}; gözlem başına "
          f"{np.mean(hatalar):.4f} (gözlem {len(hatalar)}); RMS {np.sqrt(np.mean(np.square(hatalar))):.4f}")
    c_ad, c_R, c_C = [], [], []
    for im in rec.images.values():
        if im.has_pose:
            T = im.cam_from_world()
            Rcw = T.rotation.matrix()
            c_ad.append(im.name)
            c_R.append(Rcw.T)
            c_C.append(-Rcw.T @ T.translation)
    sira = np.argsort(c_ad)
    c_ad = [c_ad[k] for k in sira]
    c_R, c_C = np.array(c_R)[sira], np.array(c_C)[sira]
    c_idx = np.array([adlar.index(a) for a in c_ad])
    print(f"kaydedilmeyen kareler (indis): {sorted(set(range(len(adlar))) - set(c_idx.tolist()))}")

    # ============================================================ 5. Görsel odometri
    print("\n== 5. Görsel odometri (ORB + E + PnP), ORB-SLAM3 yerine ==")
    for _ in range(3):                                         # ısınma
        ORB.detectAndCompute(gri_kareler[0], None)
    kosular = [gorsel_odometri(gri_kareler) for _ in range(3)]  # süre: 3 tekrarın kare başına medyanı
    poz, kesim, _, _, olay = kosular[0]
    sure = {k: np.median([kz[2][k] for kz in kosular], axis=0) for k in kosular[0][2]}
    toplam = np.median([kz[3] for kz in kosular], axis=0)
    maske = [np.array([p is not None for p in kz[0]]) for kz in kosular]
    fark = [np.abs(merkez_ve_donme([p for p in kz[0] if p is not None])[1]
                   - merkez_ve_donme([p for p in poz if p is not None])[1]).max()
            if (mk == maske[0]).all() else np.inf for kz, mk in zip(kosular, maske)]
    print(f"3 tekrar: kaydedilen kare {[int(mk.sum()) for mk in maske]}; ilk tekrara göre en büyük "
          f"merkez farkı {max(fark):.2e}")
    izli = np.array([p is not None for p in poz])
    print(f"başlatma çifti {olay['ilk']}, ilk üçgenleme açısı medyanı {olay['ilk_aci'][0]:.2f} derece, "
          f"nokta {olay['ilk_nokta'][0]}")
    print(f"kaydedilen (pozu olan) kare oranı {izli.sum()}/{len(poz)} = {izli.mean():.4f}; kayıp kare "
          f"{len(olay['kayip'])}; yeniden başlatma {len(olay['yeniden_baslat'])}; kesim {kesim.max() + 1}")
    rp = np.concatenate(olay["yeniden_proj"])
    print(f"ortalama yeniden projeksiyon hatası (PnP iç noktaları) {rp.mean():.4f} px, gözlem {len(rp)}")
    vo_ms = ozet(toplam[1:])
    for k, v in sure.items():
        a = v[1:]
        print(f"  {k:9s}: medyan {np.median(a):7.3f} ms, p95 {np.percentile(a, 95):7.3f} ms, "
              f"toplam {a.sum() / 1e3:6.3f} s")
    print(f"kare başına toplam: medyan {vo_ms[0]:.3f} ms, p95 {vo_ms[1]:.3f} ms; bütün dizi "
          f"{toplam.sum() / 1e3:.3f} s")

    # ============================================================ 6. Hizalama ve hata
    print("\n== 6. Hizalama ve hata ==")
    rng = np.random.default_rng(0)
    A = rng.normal(size=(50, 3))
    Rg = Rotation.from_rotvec([0.3, -0.5, 0.8]).as_matrix()
    B = 2.5 * (Rg @ A.T).T + np.array([1.0, -2.0, 0.5]) + rng.normal(scale=0.01, size=(50, 3))
    s1, R1, t1 = umeyama(A, B)
    sim = pycolmap.estimate_sim3d(A, B)
    print(f"sentetik: gerçek s = 2.5; Umeyama s = {s1:.6f}; pycolmap s = {sim.scale:.6f}; "
          f"|R farkı| = {np.abs(R1 - sim.rotation.matrix()).max():.2e}; "
          f"|t farkı| = {np.abs(t1 - sim.translation).max():.2e} (eşik 1e-6)")
    Ar = A.copy()
    Ar[:, 2] *= -1                                           # aynalı küme: det kontrolü gerekir
    sR = umeyama(Ar, B)[1]
    print(f"aynalı girdide det(R) = {np.linalg.det(sR):+.4f} (yansıma engellendi)")

    gt_t, gt_R, gt_C = tum_yorunge_oku(VERI / "groundtruth.txt")
    j, ok = iliskilendir(ts, gt_t)
    print(f"yer gerçeği eşleşmesi: {ok.sum()}/{len(ts)} kare, en büyük zaman farkı "
          f"{np.abs(gt_t[j] - ts)[ok].max() * 1e3:.2f} ms")
    v_idx = np.where(izli & (kesim == np.bincount(kesim[kesim >= 0]).argmax()))[0]
    v_R, v_C = merkez_ve_donme([poz[k] for k in v_idx])
    sonuc = {}

    def degerlendir(ad, idx_e, Re, Ce, idx_r, Rr, Cr):
        ortak = np.intersect1d(idx_e, idx_r)
        ie = np.searchsorted(idx_e, ortak)
        ir = np.searchsorted(idx_r, ortak)
        ate, e, (s, Ral, tal) = ate_rmse(Ce[ie], Cr[ir])
        r1 = rpe(Rr[ir], Cr[ir], Re[ie], Ce[ie], s, 1)
        r8 = rpe(Rr[ir], Cr[ir], Re[ie], Ce[ie], s, 8)
        yol = np.linalg.norm(np.diff(Cr[ir], axis=0), axis=1).sum()
        sonuc[ad] = dict(n=len(ortak), ate=ate, s=s, r1=r1, r8=r8, e=e, ortak=ortak,
                         hiz=(s * (Ral @ Ce[ie].T).T + tal), ref=Cr[ir], yol=yol)
        print(f"{ad:22s}: ortak {len(ortak):3d}; ATE RMSE {ate:.4f}; ölçek s {s:.4f}; "
              f"RPE(1) {r1[0]:.4f} / {r1[1]:.3f} der; RPE(8) {r8[0]:.4f} / {r8[1]:.3f} der; "
              f"başvuru yol uzunluğu {yol:.4f}; en büyük artık {e.max():.4f} (kare {ortak[np.argmax(e)]})")

    g_idx = np.where(ok)[0]
    g_R, g_C = gt_R[j[ok]], gt_C[j[ok]]
    print("(birimler: COLMAP başvuru iken COLMAP birimi; yer gerçeği başvuru iken metre)")
    degerlendir("VO -> COLMAP", v_idx, v_R, v_C, c_idx, c_R, c_C)
    degerlendir("COLMAP -> yer gerçeği", c_idx, c_R, c_C, g_idx, g_R, g_C)
    degerlendir("VO -> yer gerçeği", v_idx, v_R, v_C, g_idx, g_R, g_C)
    ck = np.isin(c_idx, v_idx)                               # iki yöntemin ortak kareleri
    degerlendir("COLMAP -> yer gerçeği, VO kareleri", c_idx[ck], c_R[ck], c_C[ck], g_idx, g_R, g_C)
    orb = odir / "KeyFrameTrajectory.txt"
    if orb.exists():
        o_t, o_R, o_C = tum_yorunge_oku(orb)
        jj, okk = iliskilendir(o_t, ts, 0.001)
        degerlendir("ORB-SLAM3 -> COLMAP", jj[okk], o_R[okk], o_C[okk], c_idx, c_R, c_C)
        degerlendir("ORB-SLAM3 -> yer gerçeği", jj[okk], o_R[okk], o_C[okk], g_idx, g_R, g_C)
    else:
        print(f"ORB-SLAM3 çıktısı yok ({orb.name}): ORB-SLAM3 sütunu boş kalır")
    yuzde = 100 * sonuc["COLMAP -> yer gerçeği"]["ate"] / sonuc["COLMAP -> yer gerçeği"]["yol"]
    print(f"COLMAP ATE / yol uzunluğu = %{yuzde:.3f}")

    # ============================================================ 7. Süre tablosu
    print("\n== 7. Süre tablosu ==")
    n = len(adlar)
    ct = sum(colmap_sure.values())
    satir = [
        "| Yöntem | Aşama | Toplam s | Kare başına ms |",
        "|---|---|---|---|",
        *[f"| COLMAP | {k} | {v:.2f} | {v / n * 1e3:.1f} |" for k, v in colmap_sure.items()],
        f"| COLMAP | toplam | {ct:.2f} | {ct / n * 1e3:.1f} |",
        *[f"| Görsel odometri | {k} | {v[1:].sum() / 1e3:.3f} | {np.median(v[1:]):.2f} (medyan) |"
          for k, v in sure.items()],
        f"| Görsel odometri | toplam | {toplam.sum() / 1e3:.3f} | {vo_ms[0]:.2f} (medyan), {vo_ms[1]:.2f} (p95) |",
        "| ORB-SLAM3 | izleme | — | — (bu makinede çalıştırılmadı) |",
    ]
    tablo2 = [
        "",
        "| Karşılaştırma | Ortak kare | ATE RMSE | RPE(1) öteleme | RPE(1) dönme der | RPE(8) öteleme | Kaydedilen oran |",
        "|---|---|---|---|---|---|---|",
    ]
    oran = {"VO": izli.mean(), "COLMAP": n_reg / n}
    for ad, r in sonuc.items():
        tablo2.append(f"| {ad} | {r['n']} | {r['ate']:.4f} | {r['r1'][0]:.4f} | {r['r1'][1]:.3f} | "
                      f"{r['r8'][0]:.4f} | {oran.get(ad.split(' ')[0], float('nan')):.3f} |")
    metin = "\n".join(satir + tablo2)
    (CIKTI / "0025_olcum_tablosu.md").write_text(metin + "\n", encoding="utf-8")
    print(metin)

    # ============================================================ 8. Başarısızlık çözümlemesi
    print("\n== 8. Başarısızlık çözümlemesi ==")

    def kosu(ad, kareler, zamanlar, **kw):
        """VO'yu çalıştır; ana kesimi yer gerçeğine Sim(3) ile hizala."""
        pz, ks, _, tp, ol = gorsel_odometri(kareler, **kw)
        iz = np.array([p is not None for p in pz])
        ana = np.bincount(ks[ks >= 0]).argmax() if (ks >= 0).any() else 0
        idx = np.where(iz & (ks == ana))[0]
        R_, C_ = merkez_ve_donme([pz[k] for k in idx])
        jg, okg = iliskilendir(np.asarray(zamanlar)[idx], gt_t)
        ate = ate_rmse(C_[okg], gt_C[jg[okg]])[0]
        a0, a1 = ol["ilk"][0]
        (ja, jb), _ = iliskilendir(np.asarray(zamanlar)[[a0, a1]], gt_t)
        Rr, tr = ol["ilk_poz"][0]
        yon_gt = gt_R[ja].T @ (gt_C[jb] - gt_C[ja])           # kamera 0 çerçevesinde C1
        yon_e = -Rr.T @ tr
        yon_hata = np.degrees(np.arccos(np.clip(yon_gt @ yon_e / np.linalg.norm(yon_gt) / np.linalg.norm(yon_e), -1, 1)))
        R_gt = gt_R[jb].T @ gt_R[ja]
        don_hata = np.degrees(Rotation.from_matrix(R_gt.T @ Rr).magnitude())
        print(f"{ad:30s}: başlatma {ol['ilk'][:3]}, ilk açı medyanı "
              f"{(ol['ilk_aci'][0] if ol['ilk_aci'] else float('nan')):.3f} der, ilk nokta "
              f"{(ol['ilk_nokta'][0] if ol['ilk_nokta'] else 0)}; kayıtlı {iz.mean():.3f}; kayıp "
              f"{len(ol['kayip'])}; yeniden başlatma {len(ol['yeniden_baslat'])}; ana kesim "
              f"{len(idx)} kare; ATE (m) {ate:.4f}")
        print(f"{'':30s}  ilk çift: yer gerçeği taban {np.linalg.norm(yon_gt) * 1000:.2f} mm; "
              f"öteleme yönü hatası {yon_hata:.2f} der; dönme hatası {don_hata:.3f} der")
        return dict(idx=idx, C=C_, ate=ate, kayip=ol["kayip"], olay=ol)

    b_iyi = kosu("varsayılan (20 px, 1 der)", gri_kareler, ts)
    # kötü ilk değer: kameranın en yavaş olduğu ardışık iki ham kareden başla (ilk çeyrek)
    gz, gok = iliskilendir(zaman, gt_t)
    taban = np.linalg.norm(np.diff(gt_C[gz], axis=0), axis=1)
    taban[~(gok[:-1] & gok[1:])] = np.inf
    k0 = int(np.argmin(taban[:len(zaman) // 4]))
    def ham_gri(k):
        return cv2.cvtColor(cv2.undistort(cv2.imread(str(VERI / liste[k][1])), K, DIST), cv2.COLOR_BGR2GRAY)
    sonra = np.where(secim > k0 + 1)[0]
    kotu_kare = [ham_gri(k0), ham_gri(k0 + 1)] + [gri_kareler[k] for k in sonra]
    kotu_zaman = np.concatenate([zaman[[k0, k0 + 1]], ts[sonra]])
    print(f"kötü ilk değer: ilk çift ham kare {k0} ve {k0 + 1} ({(zaman[k0 + 1] - zaman[k0]) * 1e3:.1f} ms); "
          f"yer gerçeğinde taban çizgisi {taban[k0] * 1000:.2f} mm (ham karelerde medyan "
          f"{np.median(taban[np.isfinite(taban)]) * 1000:.2f} mm); ardından {len(sonra)} seçilmiş kare")
    b_kotu = kosu("kötü ilk değer (0 px, 0 der)", kotu_kare, kotu_zaman, ilk_paralaks=0.0, ilk_min_aci=0.0)
    b_kotu2 = kosu("aynı dizi, varsayılan süzgeç", kotu_kare, kotu_zaman)
    ortu = [g if not (90 <= k < 100) else np.full_like(g, 128) for k, g in enumerate(gri_kareler)]
    b_ortu = kosu("örtme: kare 90-99 gri", ortu, ts)
    ortu2 = [g if not (90 <= k < 125) else np.full_like(g, 128) for k, g in enumerate(gri_kareler)]
    b_ortu2 = kosu("örtme: kare 90-124 gri", ortu2, ts)
    sinir = []                                               # sınırdaki durum: ±1 gri düzeyi gürültü
    for th in range(1, 6):
        gr = np.random.default_rng(th)
        oy = [np.clip(g.astype(np.int16) + gr.integers(-1, 2, g.shape), 0, 255).astype(np.uint8)
              for g in ortu]
        pz, ks, _, _, ol = gorsel_odometri(oy)
        sinir.append(len(ol["yeniden_baslat"]))
        print(f"örtme 90-99 + ±1 gürültü (tohum {th}): kayıp {len(ol['kayip'])}, yeniden başlatma "
              f"{ol['yeniden_baslat']}, ana kesim {int(np.bincount(ks[ks >= 0]).max())} kare")
    sabit = [cv2.cvtColor(cv2.undistort(cv2.imread(str(VERI / liste[k][1])), K, DIST),
                          cv2.COLOR_BGR2GRAY) for k in ilk[tut]]
    b_sabit = kosu("sabit adım (pencere ilk karesi)", sabit, zaman[ilk[tut]])
    print(f"sabit adım keskinlik medyanı {np.median(s[ilk[tut]]):.1f}, en keskin seçim {np.median(s[secim]):.1f}")
    # izleme kaybının nedeni: kayıp karelerde hareket hızı ve yerel harita eşleşmesi
    gj, _ = iliskilendir(ts, gt_t)
    dt = np.diff(ts)
    v_hiz = np.linalg.norm(np.diff(gt_C[gj], axis=0), axis=1) / dt
    w_hiz = np.array([np.degrees(Rotation.from_matrix(gt_R[gj[k]].T @ gt_R[gj[k + 1]]).magnitude())
                      for k in range(len(gj) - 1)]) / dt
    kay = np.array(b_iyi["kayip"])
    eslesme = {r[0]: r[1] for r in b_iyi["olay"]["iz"]}
    print(f"hız (k-1 -> k): bütün kareler medyan {np.median(v_hiz):.3f} m/s, {np.median(w_hiz):.1f} der/s; "
          f"kayıp karelerde medyan {np.median(v_hiz[kay - 1]):.3f} m/s, {np.median(w_hiz[kay - 1]):.1f} der/s")
    print(f"kayıp kareler {kay.tolist()}; yerel harita eşleşmesi medyanı: kayıp {np.median([eslesme[k] for k in kay]):.0f}, "
          f"izlenen {np.median([v for k, v in eslesme.items() if k not in set(kay.tolist())]):.0f}; "
          f"keskinlik medyanı: kayıp {np.median(s[secim[kay]]):.1f}, bütün seçim {np.median(s[secim]):.1f}")

    # ============================================================ 9. Şekiller
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[2.2, 1, 1]))
    ax[0].plot(np.arange(len(s)), s, color="0.7", lw=0.8, label="bütün kareler")
    ax[0].plot(en_iyi, GAMMA_BULANIK * yerel, "--", color="tab:red", lw=1, label=f"eşik {GAMMA_BULANIK} × yerel medyan")
    ax[0].plot(secim, s[secim], ".", color="tab:blue", ms=4, label=f"seçilen ({len(secim)})")
    ax[0].plot(en_iyi[~tut], s[en_iyi[~tut]], "x", color="tab:red", ms=8, label=f"elenen ({(~tut).sum()})")
    ax[0].set_xlabel("kare no (30 Hz)")
    ax[0].set_ylabel("Laplace varyansı")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Keskinlik ve pencere seçimi")
    kes = int(np.argmax(s))
    bulk = int(np.argmin(s))
    for a, k, ad in ((ax[1], kes, "en keskin"), (ax[2], bulk, "en bulanık")):
        im = cv2.imread(str(VERI / liste[k][1]))[150:330, 220:460, ::-1]
        a.imshow(im)
        a.set_title(f"{ad}: kare {k}, {s[k]:.0f}")
        a.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0025_keskinlik.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    rg = sonuc["COLMAP -> yer gerçeği"]
    rv = sonuc["VO -> yer gerçeği"]
    for a, (i0, i1, gor, ad) in zip(ax[:2], ((0, 1, "üstten", "x-y (m)"), (0, 2, "yandan", "x-z (m)"))):
        a.plot(rg["ref"][:, i0], rg["ref"][:, i1], "k-", lw=2, label="yer gerçeği")
        a.plot(rg["hiz"][:, i0], rg["hiz"][:, i1], "-", color="tab:blue", lw=1, label="COLMAP (Sim(3))")
        a.plot(rv["hiz"][:, i0], rv["hiz"][:, i1], "-", color="tab:orange", lw=1, label="VO (Sim(3))")
        a.set_title(f"Yörünge, {gor}: {ad}")
        a.axis("equal")
        a.legend(fontsize=8)
    ax[2].plot(rg["ortak"], rg["e"] * 100, color="tab:blue", label=f"COLMAP, ATE {rg['ate'] * 100:.2f} cm")
    ax[2].plot(rv["ortak"], rv["e"] * 100, color="tab:orange", label=f"VO, ATE {rv['ate'] * 100:.2f} cm")
    ax[2].set_xlabel("seçilen kare no")
    ax[2].set_ylabel("hizalama sonrası konum hatası (cm)")
    ax[2].legend(fontsize=8)
    ax[2].set_title("Kare başına hata")
    fig.tight_layout()
    fig.savefig(CIKTI / "0025_yorunge.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    ad_ = list(colmap_sure)
    ax[0].barh(ad_, [colmap_sure[k] for k in ad_], color="tab:blue")
    for k, v in enumerate(colmap_sure.values()):
        ax[0].text(v, k, f" {v:.1f} s", va="center")
    ax[0].set_xlabel("saniye")
    ax[0].set_title(f"COLMAP aşamaları ({n} kare, toplam {ct:.1f} s)")
    ax[0].set_xlim(0, max(colmap_sure.values()) * 1.25)
    alt = np.zeros(n - 1)
    for k, v in sure.items():
        ax[1].bar(np.arange(1, n), v[1:], bottom=alt, width=1.0, label=k)
        alt += v[1:]
    ax[1].axhline(1000 / 30, color="k", ls="--", lw=1, label="30 FPS bütçesi (33,3 ms)")
    ax[1].set_xlabel("seçilen kare no")
    ax[1].set_ylabel("ms")
    ax[1].set_title(f"Görsel odometri: kare başına ms (medyan {vo_ms[0]:.1f})")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0025_sureler.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    for b, ad, renk in ((b_iyi, "varsayılan", "tab:green"), (dict(b_kotu, idx=b_kotu["idx"] - 2 + sonra[0]), "kötü ilk değer", "tab:red"),
                        (b_ortu, "örtme 90-99", "tab:purple"), (b_ortu2, "örtme 90-124", "tab:brown")):
        ax[0].plot(b["idx"], np.full(len(b["idx"]), ad), "|", color=renk, ms=10)
    ax[0].axvspan(90, 99.5, color="0.85")
    ax[0].axvspan(99.5, 124.5, color="0.93")
    ax[0].set_xlabel("seçilen kare no")
    ax[0].set_title("Ana kesimde pozu olan kareler")
    ad2 = ["varsayılan", "kötü ilk\ndeğer", "örtme\n90-99", "örtme\n90-124", "sabit\nadım"]
    deg = [b_iyi["ate"], b_kotu["ate"], b_ortu["ate"], b_ortu2["ate"], b_sabit["ate"]]
    ax[1].bar(ad2, np.array(deg) * 100, color=["tab:green", "tab:red", "tab:purple", "tab:brown", "tab:gray"])
    for k, v in enumerate(deg):
        ax[1].text(k, v * 100, f"{v * 100:.2f}", ha="center", va="bottom")
    ax[1].set_ylabel("ATE RMSE (cm), yer gerçeğine göre")
    ax[1].set_title("Başarısızlık deneyleri")
    fig.tight_layout()
    fig.savefig(CIKTI / "0025_basarisizlik.png", dpi=110)
    plt.close(fig)
    print(f"\nşekiller: 0025_keskinlik.png, 0025_yorunge.png, 0025_sureler.png, 0025_basarisizlik.png")
    print(f"toplam çalışma süresi {time.perf_counter() - t_bas:.1f} s")


if __name__ == "__main__":
    if "--video" in sys.argv:          # kendi videon: kare çıkar, keskinlik ve seçim (çalıştırılmadı)
        yol = sys.argv[sys.argv.index("--video") + 1]
        t_s, kar = zip(*video_kareleri(yol))
        sk = np.array([laplace_varyansi(cv2.cvtColor(k, cv2.COLOR_BGR2GRAY)) for k in kar])
        eb, _, _, tt = pencere_sec(sk, min(N_PENCERE, len(sk)))
        hedef = ARA / "video_kareleri"
        hedef.mkdir(parents=True, exist_ok=True)
        for j, k in enumerate(eb[tt]):
            cv2.imwrite(str(hedef / f"{j:03d}_{t_s[k]:.6f}.png"), cv2.undistort(kar[k], K, DIST))
        print(f"{len(sk)} kare okundu, {int(tt.sum())} kare yazıldı: {hedef}")
    else:
        main()
```

**Çıktı** (bu makinede tek çalıştırma; süreler her çalıştırmada değişir; pycolmap'in günlük satırları standart hata akışına gider ve burada gösterilmez):

```
Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1, OpenCV 5.1.0, pycolmap 4.2.1, OpenCV iş parçacığı 16

== 1. Elle örnek ==
şerit satırı [0. 0. 4. 4.] -> Laplace [ 4.  4. -4. -4.], varyans 16.0
[1 2 1]/4 bulanık [1. 1. 3. 3.] -> Laplace [ 2.  2. -2. -2.], varyans 4.0, oran 0.2500; |H_G(1/4)|^2 = 0.2500
pencere [120.  95. 140.  60.]: seçilen indis 2, değer 140; yerel medyan 300 ise eşik 150 -> ele
çift sayısı N=200, o=10: ardışık 1945 (formül 10N-55 = 1945); kapsamlı 19900
Umeyama: q = [[1.0, 1.0, 0.0], [1.0, 5.0, 0.0], [-3.0, 1.0, 0.0]]; mu_p [0.6667 0.6667 0.    ], mu_q [-0.3333  2.3333  0.    ]; sigma_p^2 = 1.7778
Sigma =
[[ 0.8889 -1.7778  0.    ]
 [ 1.7778 -0.8889  0.    ]
 [ 0.      0.      0.    ]]
tekil değerler [2.6667 0.8889 0.    ]
s = 2.0000, R =
[[ 0. -1.  0.]
 [ 1.  0.  0.]
 [ 0.  0.  1.]]
t = [1. 1. 0.]
ATE örnek: artıklar [0.03 0.04 0.05 0.  ] -> RMSE 0.0354, ortalama 0.0300
paralaks: f=517.3, Z=1 m, b=0.01 m -> disparite nu = 5.17 px; 1 px hata -> göreli derinlik hatası 0.1933; açı 0.573 derece
paralaks: f=517.3, Z=1 m, b=0.1 m -> disparite nu = 51.73 px; 1 px hata -> göreli derinlik hatası 0.0193; açı 5.725 derece

== 2. Laplace varyansı: Parseval denetimi ve bulanıklık ==
ilk kare: periyodik Laplace varyansı 555.2005; Fourier toplamı 555.2005; göreli fark 0.00e+00 (eşik 1e-9)
ilk kare: cv2.Laplacian (yansımalı kenar) varyansı 450.6330
  Gauss sigma = 0.0: Laplace varyansı   450.633
  Gauss sigma = 0.5: Laplace varyansı   248.727
  Gauss sigma = 1.0: Laplace varyansı    73.357
  Gauss sigma = 1.5: Laplace varyansı    27.148
  Gauss sigma = 2.0: Laplace varyansı    11.389
  Gauss sigma = 3.0: Laplace varyansı     2.913
sigma arttıkça tekdüze azalıyor mu: True

== 3. Kare çıkarma ve seçme ==
video denemesi: 30 kare yazıldı, 30 kare okundu; son zaman 0.9667 s; ilk kare keskinliği PNG 450.7, MJPG 368.5
798 kare, süre 26.57 s, ortalama hız 29.99 Hz; keskinlik süresi 8.19 s (10.27 ms/kare)
keskinlik yüzdelikleri (0, 5, 50, 95, 100): [ 65.2 104.3 242.5 470.7 690.7]
200 pencere (uzunluk 3-4); elenen pencere 3: [53, 75, 158]; seçilen kare 197
seçilen karelerin keskinlik medyanı 333.9; her pencerenin ilk karesi (sabit adım) medyanı 234.2; sabit adımda eşik altı 24
bozulma giderme: köşe pikselleri [[0.0, 0.0], [639.0, 0.0], [0.0, 479.0], [639.0, 479.0]] -> [[15.76, 14.68], [620.33, 15.77], [10.72, 472.42], [625.31, 471.33]]
ORB-SLAM3 girdisi yazıldı: C:\iyex\githup\ml-yol-haritasi\asama-4\.denetim\0025_ara\orbslam3\rgb.txt (197 satır)

== 4. COLMAP (pycolmap) ==
öznitelik: 197 görüntü, nokta medyanı 2405, süre 8.58 s
eşleme: eşlenen çift 1915 (formül 1915), geometrik doğrulanmış 1915; süre 76.04 s
mapper: 1 model, boyutlar [197]; süre 102.86 s
kaydedilen kare oranı: 197/197 = 1.0000; 3B nokta 29034, ortalama iz uzunluğu 9.68
ortalama yeniden projeksiyon hatası: COLMAP 0.6915 px; elle nokta başına ortalamaların ortalaması 0.6915; gözlem başına 0.7238 (gözlem 280934); RMS 0.9640
kaydedilmeyen kareler (indis): []

== 5. Görsel odometri (ORB + E + PnP), ORB-SLAM3 yerine ==
3 tekrar: kaydedilen kare [185, 185, 185]; ilk tekrara göre en büyük merkez farkı 0.00e+00
başlatma çifti [(0, 1)], ilk üçgenleme açısı medyanı 1.20 derece, nokta 253
kaydedilen (pozu olan) kare oranı 185/197 = 0.9391; kayıp kare 12; yeniden başlatma 0; kesim 1
ortalama yeniden projeksiyon hatası (PnP iç noktaları) 1.0677 px, gözlem 88098
  öznitelik: medyan   8.788 ms, p95  10.235 ms, toplam  1.731 s
  eşleme   : medyan  11.770 ms, p95  17.005 ms, toplam  2.389 s
  poz      : medyan   6.473 ms, p95   8.483 ms, toplam  1.264 s
  üçgenleme: medyan   3.843 ms, p95   5.413 ms, toplam  0.720 s
kare başına toplam: medyan 31.889 ms, p95 39.379 ms; bütün dizi 6.225 s

== 6. Hizalama ve hata ==
sentetik: gerçek s = 2.5; Umeyama s = 2.498394; pycolmap s = 2.498394; |R farkı| = 6.66e-16; |t farkı| = 6.66e-16 (eşik 1e-6)
aynalı girdide det(R) = +1.0000 (yansıma engellendi)
yer gerçeği eşleşmesi: 197/197 kare, en büyük zaman farkı 7.56 ms
(birimler: COLMAP başvuru iken COLMAP birimi; yer gerçeği başvuru iken metre)
VO -> COLMAP          : ortak 185; ATE RMSE 1.2033; ölçek s 2.1986; RPE(1) 0.4077 / 0.622 der; RPE(8) 1.8875 / 3.168 der; başvuru yol uzunluğu 162.9118; en büyük artık 2.3744 (kare 8)
COLMAP -> yer gerçeği : ortak 197; ATE RMSE 0.0069; ölçek s 0.0455; RPE(1) 0.0061 / 0.351 der; RPE(8) 0.0127 / 0.683 der; başvuru yol uzunluğu 7.9546; en büyük artık 0.0234 (kare 108)
VO -> yer gerçeği     : ortak 185; ATE RMSE 0.0546; ölçek s 0.1000; RPE(1) 0.0195 / 0.713 der; RPE(8) 0.0850 / 3.077 der; başvuru yol uzunluğu 7.4041; en büyük artık 0.1051 (kare 8)
COLMAP -> yer gerçeği, VO kareleri: ortak 185; ATE RMSE 0.0066; ölçek s 0.0454; RPE(1) 0.0064 / 0.356 der; RPE(8) 0.0113 / 0.666 der; başvuru yol uzunluğu 7.4041; en büyük artık 0.0231 (kare 108)
ORB-SLAM3 çıktısı yok (KeyFrameTrajectory.txt): ORB-SLAM3 sütunu boş kalır
COLMAP ATE / yol uzunluğu = %0.086

== 7. Süre tablosu ==
| Yöntem | Aşama | Toplam s | Kare başına ms |
|---|---|---|---|
| COLMAP | öznitelik | 8.58 | 43.6 |
| COLMAP | eşleme | 76.04 | 386.0 |
| COLMAP | mapper | 102.86 | 522.1 |
| COLMAP | toplam | 187.49 | 951.7 |
| Görsel odometri | öznitelik | 1.731 | 8.79 (medyan) |
| Görsel odometri | eşleme | 2.389 | 11.77 (medyan) |
| Görsel odometri | poz | 1.264 | 6.47 (medyan) |
| Görsel odometri | üçgenleme | 0.720 | 3.84 (medyan) |
| Görsel odometri | toplam | 6.225 | 31.89 (medyan), 39.38 (p95) |
| ORB-SLAM3 | izleme | — | — (bu makinede çalıştırılmadı) |

| Karşılaştırma | Ortak kare | ATE RMSE | RPE(1) öteleme | RPE(1) dönme der | RPE(8) öteleme | Kaydedilen oran |
|---|---|---|---|---|---|---|
| VO -> COLMAP | 185 | 1.2033 | 0.4077 | 0.622 | 1.8875 | 0.939 |
| COLMAP -> yer gerçeği | 197 | 0.0069 | 0.0061 | 0.351 | 0.0127 | 1.000 |
| VO -> yer gerçeği | 185 | 0.0546 | 0.0195 | 0.713 | 0.0850 | 0.939 |
| COLMAP -> yer gerçeği, VO kareleri | 185 | 0.0066 | 0.0064 | 0.356 | 0.0113 | 1.000 |

== 8. Başarısızlık çözümlemesi ==
varsayılan (20 px, 1 der)     : başlatma [(0, 1)], ilk açı medyanı 1.198 der, ilk nokta 253; kayıtlı 0.939; kayıp 12; yeniden başlatma 0; ana kesim 185 kare; ATE (m) 0.0546
                                ilk çift: yer gerçeği taban 61.67 mm; öteleme yönü hatası 13.95 der; dönme hatası 0.524 der
kötü ilk değer: ilk çift ham kare 126 ve 127 (35.9 ms); yer gerçeğinde taban çizgisi 0.67 mm (ham karelerde medyan 10.67 mm); ardından 165 seçilmiş kare
kötü ilk değer (0 px, 0 der)  : başlatma [(0, 1)], ilk açı medyanı 1.295 der, ilk nokta 802; kayıtlı 0.922; kayıp 13; yeniden başlatma 0; ana kesim 154 kare; ATE (m) 0.0418
                                ilk çift: yer gerçeği taban 0.67 mm; öteleme yönü hatası 103.90 der; dönme hatası 1.363 der
aynı dizi, varsayılan süzgeç  : başlatma [(0, 4)], ilk açı medyanı 3.163 der, ilk nokta 356; kayıtlı 0.886; kayıp 16; yeniden başlatma 0; ana kesim 148 kare; ATE (m) 0.0866
                                ilk çift: yer gerçeği taban 135.11 mm; öteleme yönü hatası 9.35 der; dönme hatası 1.535 der
örtme: kare 90-99 gri         : başlatma [(0, 1), (118, 119)], ilk açı medyanı 1.198 der, ilk nokta 253; kayıtlı 0.863; kayıp 28; yeniden başlatma 1; ana kesim 91 kare; ATE (m) 0.0579
                                ilk çift: yer gerçeği taban 61.67 mm; öteleme yönü hatası 13.95 der; dönme hatası 0.524 der
örtme: kare 90-124 gri        : başlatma [(0, 1)], ilk açı medyanı 1.198 der, ilk nokta 253; kayıtlı 0.787; kayıp 42; yeniden başlatma 0; ana kesim 155 kare; ATE (m) 0.0641
                                ilk çift: yer gerçeği taban 61.67 mm; öteleme yönü hatası 13.95 der; dönme hatası 0.524 der
örtme 90-99 + ±1 gürültü (tohum 1): kayıp 42, yeniden başlatma [119], ana kesim 87 kare
örtme 90-99 + ±1 gürültü (tohum 2): kayıp 31, yeniden başlatma [120], ana kesim 90 kare
örtme 90-99 + ±1 gürültü (tohum 3): kayıp 27, yeniden başlatma [], ana kesim 170 kare
örtme 90-99 + ±1 gürültü (tohum 4): kayıp 35, yeniden başlatma [63], ana kesim 108 kare
örtme 90-99 + ±1 gürültü (tohum 5): kayıp 39, yeniden başlatma [64, 119], ana kesim 75 kare
sabit adım (pencere ilk karesi): başlatma [(0, 1)], ilk açı medyanı 2.091 der, ilk nokta 1160; kayıtlı 0.929; kayıp 14; yeniden başlatma 0; ana kesim 183 kare; ATE (m) 0.1373
                                ilk çift: yer gerçeği taban 50.86 mm; öteleme yönü hatası 32.28 der; dönme hatası 2.146 der
sabit adım keskinlik medyanı 235.3, en keskin seçim 333.9
hız (k-1 -> k): bütün kareler medyan 0.316 m/s, 12.2 der/s; kayıp karelerde medyan 0.233 m/s, 19.2 der/s
kayıp kareler [74, 75, 76, 77, 78, 79, 80, 102, 103, 104, 105, 106]; yerel harita eşleşmesi medyanı: kayıp 76, izlenen 883; keskinlik medyanı: kayıp 223.1, bütün seçim 333.9

şekiller: 0025_keskinlik.png, 0025_yorunge.png, 0025_sureler.png, 0025_basarisizlik.png
toplam çalışma süresi 302.3 s
```

#### Doğrulamalar

- **1. bölüm:** şerit varyansı 16 ve 4, oran 0,2500 = `|H_G (1/4)|^2`; çift sayısı 1945 = 10*N* − 55; Umeyama *s* = 2, *R* = 90° dönme, **t** = (1, 1, 0).
- **2. bölüm:** Parseval: periyodik Laplace varyansı ile Fourier toplamı arasında göreli fark 0 (eşik 10⁻⁹); altı *σ* değerinde tekdüze azalma: `True`.
- **3. bölüm:** video denemesinde 30 kare yazıldı, 30 kare okundu; 3 pencere elendi, 197 kare kaldı.
- **4. bölüm:** eşlenen çift 1915 = formül 1915; kaydedilen oran 197/197 = 1,0000; yeniden projeksiyon hatası elle 0,6915 = COLMAP 0,6915 (nokta başına tanım).
- **5. bölüm:** üç tekrarda kaydedilen kare 185, merkez farkı 0.
- **6. bölüm:** Umeyama ile pycolmap farkı 6,66·10⁻¹⁶ (eşik 10⁻⁶); aynalı girdide det *R* = +1; 197/197 kare yer gerçeğiyle 20 ms içinde eşleşti.

#### Proje raporu: üç ölçülen çıktı

![Tablo](gorsel/k5-tab-01.png)

**Okuma.** COLMAP 30 kat yavaştır ama 8 kat daha doğrudur. Doğruluk oranı iki yöntemin ortak 185 karesinde ölçüldü: 5,46 cm / 0,66 cm ≈ 8,3. COLMAP'in 197 karesinin hepsiyle oran 7,9'dur. Görsel odometri kare başına 32 ms ile 30 FPS bütçesinin (33,3 ms) altındadır. Seçilen kareler ise 7,5 Hz'te gelir (133 ms'de bir); bu akışta dört kattan fazla pay vardır. RPE(1) ile RPE(8) oranı kaymayı gösterir: COLMAP'te 2,1 kat, VO'da 4,4 kat. VO'nun hatası zamanla birikir; COLMAP'in küresel demet ayarı bunu dağıtır. İki yöntemin yeniden projeksiyon hatası doğrudan karşılaştırılamaz: COLMAP demet ayarından sonradır ve noktaları süzer; VO'nunki demet ayarsızdır ve yalnız PnP'nin iç noktalarındadır.

![798 karede Laplace varyansı, seçilen ve elenen kareler; en keskin ve en bulanık kare](gorsel/k5-sek-04.png)

*Şekil 4. Solda bütün karelerin keskinliği (gri), seçilen 197 kare (mavi), yerel eşik (kırmızı kesikli) ve elenen 3 pencere (çarpı). Keskinlik 65 ile 691 arasında sahneyle birlikte dalgalanır; yerel eşik bu yüzden gerekir. Sağda en keskin (kare 83, 691) ve en bulanık (kare 661, 65) karelerden kesitler. En bulanık kare hem hareket bulanıklığı taşır hem de düz bir kâğıda bakar: düşük puanın iki nedeni vardır.*

![Yer gerçeği, COLMAP ve görsel odometri yörüngeleri üstten ve yandan; kare başına hizalama sonrası hata](gorsel/k5-sek-05.png)

*Şekil 5. Solda ve ortada üç yörünge, Sim(3) ile yer gerçeğine hizalanmış hâlde, iki izdüşümde. Kamera x, y ve z eksenleri boyunca gidip gelir. COLMAP (mavi) yer gerçeğinin (siyah) üstündedir. Görsel odometri (turuncu) şekli izler ama uçlarda taşar ve kayar. Sağda kare başına konum hatası: COLMAP karelerin %87'sinde 1 cm'nin altındadır; en büyük hatası 2,34 cm'dir (kare 108). VO yaklaşık 1-10,5 cm arasında dalgalanır.*

![COLMAP aşama süreleri ve görsel odometrinin kare başına aşama süreleri](gorsel/k5-sek-06.png)

*Şekil 6. Solda COLMAP'in üç aşaması: mapper toplam sürenin %55'idir, eşleme %41'idir. Sağda görsel odometrinin kare başına süresi, dört aşama üst üste (üç tekrarın medyanı). Kesikli çizgi 30 FPS bütçesidir. Eşleme ve öznitelik çıkarma en büyük iki paydır.*

![Başarısızlık deneyleri: ana kesimde pozu olan kareler ve ATE çubukları](gorsel/k5-sek-07.png)

*Şekil 7. Solda her deneyde ana kesimde pozu olan kareler. Gri şeritler örtülen kareleri gösterir (koyu: 90-99, açık: 100-124). "örtme 90-99" koşusunda 108-118 kaybolur ve 118'de yeni bir harita başlar; ana kesim 107'de biter. Sağda yer gerçeğine göre ATE. En büyük fark seçimden gelir: sabit adım 13,73 cm, en keskin seçim 5,46 cm.*

#### README taslağı

Kodun yazdığı tablo README'ye bu iskeletle girer. Köşeli ayraçlı yerleri kendi videonla doldur.

```
## 200 karelik videoda COLMAP ve ORB-SLAM3 — ölçümler

**Veri.** [kamera], 640×480, [FPS], [süre] s, [M] kare. Seçim: 200 pencere, pencerenin en keskini
(Laplace varyansı), yerel medyanın %50'si altı elenir -> [N] kare.
**Kalibrasyon.** fx fy cx cy = [..]; k1 k2 p1 p2 k3 = [..]. COLMAP: bozulması giderilmiş kare,
PINHOLE, odak sabit. ORB-SLAM3: özgün kare + aynı katsayılar (yaml).
**Ölçüm.** [işlemci], [iş parçacığı], COLMAP/pycolmap [sürüm], ORB-SLAM3 [commit]; VO 3 tekrar, medyan.

| | COLMAP | ORB-SLAM3 |
|---|---|---|
| ATE RMSE (Sim(3), başvuru: [COLMAP / yer gerçeği]) | [..] | [..] |
| RPE h=1 / h=8 | [..] | [..] |
| Kaydedilen kare oranı | [..] | [..] |
| Ortalama yeniden projeksiyon hatası (tanım) | [..] | [..] |
| Toplam süre / kare başına ms | [..] | [..] |

Aşama süreleri: cikti/0025_olcum_tablosu.md
**Başarısızlık.** Kayıp kareler [..]: açısal hız [..] der/s, keskinlik [..]. Başlatma çifti [..].
**Sınırlar.** [çalıştırılmayanlar, varsayımlar]
```

### Sık yapılan hatalar

**Hata 1: Tek kamera yörüngesini SE(3) ile hizalamak.** Belirti: COLMAP'in ATE'si metrelerce çıkar; yörünge şekli doğru görünür. Neden: tek kamera ölçeği bilmez; SE(3) ölçeği 1 kabul eder. Bu derste COLMAP→yer gerçeği için *s* = 1 ile ATE 3,93 m, Sim(3) ile 0,0069 m (Alıştırma 2). Düzeltme: saf tek kamerada Sim(3) kullan (ORBS3 §VII); ölçek hatasını |1 − *s*| olarak ayrıca raporla, ama yalnız metrik bir başvuruya göre anlamlıdır.

**Hata 2: Yansımalı "dönme" kabul etmek.** Belirti: hizalanmış yörünge aynadaki görüntüsü gibi durur; düzlemsel ya da gürültülü veride ATE beklenenden büyük ya da tutarsızdır. Neden: *R* = *UV*ᵀ yazıp *S*'yi unutmak; det(*UV*ᵀ) = −1 olabilir. Düzeltme: *S* = diag(1, 1, det *U* det *V*), *R* = *USV*ᵀ (Bölüm 7); her zaman det *R* = +1'i denetle.

**Hata 3: Kamera merkezi yerine t'yi karşılaştırmak.** Belirti: ATE dönmeye göre büyür; COLMAP ile yer gerçeği arasında anlamsız fark çıkar. Neden: COLMAP `cam_from_world` döndürür; ötelemesi `t_cw`, kamera merkezi değildir. Merkez `C = −R_cw^T t_cw`'dir. TUM ve ORB-SLAM3 dosyaları ise doğrudan merkezi (kameradan dünyaya) yazar. Düzeltme: her yöntemin poz kuralını belgesinden oku; hepsini `(R_wc, C)`'ye çevir.

**Hata 4: Kalibrasyonu bilinen kamerada COLMAP'in odağı iyileştirmesine izin vermek.** Belirti: COLMAP ve SLAM aynı videoda farklı ölçek ve farklı biçimli yörünge verir. Neden: varsayılan `ba_refine_focal_length=True` ve `SIMPLE_RADIAL` modeli *f*'yi ve bozulmayı yeniden kestirir; iki yöntem artık aynı kalibrasyonla çalışmaz. Düzeltme: modeli ve parametreleri ver (`camera_model`, `camera_params`, tek kamera), demet ayarında iç parametreleri sabitle (Bölüm 5).

**Hata 5: Bulanık kareleri elemek yerine her n'inci kareyi almak.** Belirti: görsel odometri sık sık kaybolur; ATE büyür. Neden: sabit adım bulanık kareye denk gelebilir. Bu derste sabit adımla keskinlik medyanı 234 (en keskin seçimde 334), VO'nun ATE'si 13,73 cm (5,46 cm). Düzeltme: pencere başına en keskin kare; yerel eşikle eleme (Bölüm 3).

**Hata 6: Mutlak keskinlik eşiği kullanmak.** Belirti: düz yüzeye bakan keskin kareler elenir; dokulu sahnede bulanık kareler geçer. Neden: Laplace varyansı sahnenin frekans içeriğine bağlıdır (Bölüm 2, "Sınır"). Bu sırada değer 65 ile 691 arasında sahneyle değişir. Düzeltme: eşiği yerel medyana göre koy; sıkıştırılmış videoda eşiği kendi videonla ayarla (MJPG aynı karenin puanını 451'den 369'a indirdi).

**Hata 7: ATE'ye bakıp başlatmanın iyi olduğuna karar vermek.** Belirti: "kötü" başlatmanın ATE'si iyi çıkar; aynı sistem başka bir videoda dağılır. Neden: ATE, hizalamanın en iyi duruma getirdiği bir sayıdır; ilk haritanın hatası sonraki karelerde silinebilir ya da başka kesime düşebilir. Bu derste 0,67 mm tabanlı başlatmada öteleme yönü 103,9° yanlıştı, ATE yine de 4,18 cm çıktı (Bölüm 10). Düzeltme: başlatma çiftinin taban çizgisini, paralaksını ve (yer gerçeği varsa) yön hatasını ayrıca raporla; paralaks süzgecini kapatma.

**Hata 8: Farklı kare kümelerinde hesaplanan ATE'leri karşılaştırmak.** Belirti: kaydedilen kare oranı düşük olan yöntem daha doğru görünür. Neden: zor kareleri kaybeden yöntem ATE'yi yalnız kolay karelerde hesaplar. Düzeltme: ATE'nin yanına ortak kare sayısını ve kaydedilen kare oranını yaz; iki yöntemi ortak karelerde de karşılaştır. Kodun "ortak" sütunu her tahminin kendi başvurusuyla ortak karelerini sayar (COLMAP 197, VO 185); iki yöntemin kesişimi değildir. Bu yüzden kod COLMAP'i ayrıca VO'nun 185 karesinde ölçer ("COLMAP -> yer gerçeği, VO kareleri" satırı).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 300 kare ardışık eşlemeyle eşlenecek; `overlap = 20`, ikinci dereceden örtüşme kapalı. Kaç çift eşlenir?

a) 6000

b) 5790

c) 5980

d) 44 850

**Soru 2.** Umeyama hizalamasında Σ = *UDV*ᵀ, *D* = diag(5, 3, 1) ve det *U* det *V* = −1 çıktı. *σ*ₚ² = 2 ise en iyi ölçek nedir?

a) 4,5

b) 4

c) 3,5

d) Çözüm yok; yansıma çıkar

**Soru 3.** İki yöntemin yörüngesi aynı başvuruya hizalandı. A'nın ATE'si 2 cm, RPE(h=1) 1,5 cm; B'nin ATE'si 2 cm, RPE(h=1) 0,3 cm. En olası yorum hangisi?

a) A kısa aralıkta gürültülü ama kaymasız; B yerelde düzgün, hatası yavaş biriken kaymadan geliyor

b) İkisi eşdeğerdir; ATE aynı

c) B'nin ölçeği yanlış hizalanmış

d) A döngü kapatmıştır, B kapatmamıştır

**Soru 4.** COLMAP'te 2 nokta var. Nokta A 4 görüntüde görülür; artıkları 1, 1, 1, 1 px. Nokta B 2 görüntüde görülür; artıkları 3, 3 px. `compute_mean_reprojection_error()` ne döndürür?

a) 1,67 px

b) 1,91 px

c) 1,41 px

d) 2,00 px

**Soru 5.** Kamera 30°/s döner, *f* = 600 px, pozlama 10 ms. Bulanıklık izi yaklaşık kaç pikseldir ve ilk ne yapılmalıdır?

a) 0,5 px; bir şey yapma

b) 3,1 px; dönmeyi yavaşlat ya da pozlamayı kısalt

c) 18 px; yalnız öznitelik sayısını artır

d) 3,1 px; yalnız eşleşme oran testini gevşet

### Kendin yap

1. **Eşiği değiştir.** `GAMMA_BULANIK`'ı 0,6 ve 0,7 yap. Kaç pencere elenir? Kalan kare sayısı ve COLMAP'in kaydedilen kare oranı nasıl değişir? Eşik büyüdükçe ne riske girer?

**Cevap:**

Bu makinede (aynı yerel medyan kuralı, ±5 pencere): *γ* = 0,5: 3 pencere; *γ* = 0,6: 13 pencere; *γ* = 0,7: 29 pencere elenir. Kalan kare 197, 187, 171 olur. Elenen pencereler dizinin her yerine dağılır; bir yerde kümelenmez. VO'nun kayıp karelerine (pencere 76-82 ve 104-108) ±2 pencere yakın olanlar azdır: *γ* = 0,6'da 13'ten 3'ü, *γ* = 0,7'de 29'dan 6'sı. Rastgele dağılımda beklenen pay %10'dur. Eşik büyüdükçe ardışık iki seçilen kare arasındaki zaman boşluğu büyür; örtüşme azalır ve hızlı hareket anlarında ardışık eşleme komşu bulamayabilir. Yani bulanıklığı elemek kopukluğu artırır; *γ* bu ikisinin dengesidir. COLMAP'i yeniden çalıştırıp oranı ve ATE'yi kendin ölç (her çalıştırma yaklaşık 3 dakika).

```
for g in (0.5, 0.6, 0.7):
    _, _, _, tut = pencere_sec(s, gamma=g)
    print(g, int((~tut).sum()), int(tut.sum()))
```

1. **Hizalamanın türü ve kapsamı.** COLMAP→yer gerçeği için (a) ölçeği 1'e sabitleyerek (SE(3)) hizala; (b) Sim(3)'ü yalnız ilk 20 kareyle kestir, bütün yörüngeye uygula. ATE'ler ne olur?

**Cevap:**

Bu makinede: Sim(3), bütün kareler: 0,0069 m, *s* = 0,0455. (a) SE(3): 3,930 m. COLMAP'in birimi 4,55 cm olduğu için ölçek 22 kat yanlıştır; ATE anlamsızdır. (b) İlk 20 kareyle: *s* = 0,0456; o 20 karede ATE 0,0062 m, bütün yörüngede 0,0167 m. Hizalamayı az kareyle yapmak yörüngenin geri kalanındaki hatayı ortaya çıkarır; bu, kaymayı görmenin bir yoludur. Ama raporda hangi karelerle hizaladığını yaz.

```
mp, mq = C.mean(0), G.mean(0)
U, D, Vt = np.linalg.svd((G - mq).T @ (C - mp))
W = np.eye(3); W[2, 2] = np.sign(np.linalg.det(U @ Vt))
R1 = U @ W @ Vt                                    # s = 1
e1 = np.linalg.norm(G - ((R1 @ C.T).T + mq - R1 @ mp), axis=1)
print(np.sqrt((e1 ** 2).mean()))                   # 3.930
s2, R2, t2 = umeyama(C[:20], G[:20])
e2 = np.linalg.norm(G - (s2 * (R2 @ C.T).T + t2), axis=1)
print(np.sqrt((e2 ** 2).mean()))                   # 0.0167
```

1. **Umeyama'yı elle.** *p* = {(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)}, *q*ᵢ = 3*p*ᵢ + (2, 0, 0) (dönme yok). *μ*ₚ, `μ_q`, *σ*ₚ², Σ, *s* ve **t**'yi elle bul. Sonra *q*'nun *x* bileşenlerinin işaretini çevir (*q*ₓ → −*q*ₓ): Umeyama ne döndürür ve ATE neden sıfır olmaz? **Cevap:**  *μ*ₚ = (1/4, 1/4, 1/4), `μ_q = 3μ_p + (2, 0, 0) = (11/4, 3/4, 3/4)`. *σ*ₚ² = (1/4)(3/16 + 3·(9/16 + 1/16 + 1/16)) = 1/4·36/16 = 9/16. *q*′ = 3*p*′ olduğu için Σ = 3*C*ₚ, *C*ₚ = (1/4) Σ *p*′*p*′ᵀ = (1/16)(4*I* − **11**ᵀ); özdeğerleri 1/4, 1/4, 1/16; tr *C*ₚ = 9/16 = *σ*ₚ². *U* = *V* (simetrik), *S* = *I*, *R* = *I*. *s* = tr(*D*)/*σ*ₚ² = 3·(9/16)/(9/16) = 3. `t = μ_q − 3μ_p = (2, 0, 0)`. Doğru. İşaret çevrilince *q* bir yansımadır. Σ'nın birinci satırı işaret değiştirir; det *U* det *V* = −1 olur ve *S* = diag(1, 1, −1) devreye girer. Umeyama yine gerçek bir dönme döndürür; ama hiçbir dönme yansımayı üretemez. En küçük tekil değerin yönü ters çevrilemez, kalan hata `e_min^2 = σ_q^2 − tr(SD)^2/σ_p^2 > 0` olur. Kodda dene: `umeyama(p, q * [-1, 1, 1])` ve `np.linalg.det(R)`.

**Medium yazısı fikri.** Başlık: "Aynı videoda COLMAP ve SLAM: 30 kat hız, 8 kat doğruluk". Üç şekil: (1) Şekil 1'in hattı ve Şekil 4: 798 kareden 197'yi Laplace varyansıyla seçmek, sabit adıma göre ATE'yi 13,7'den 5,5 cm'ye indirdi; (2) Şekil 2 ve Şekil 5: Sim(3) hizalaması, ATE ile RPE'nin farkı ve "COLMAP başvuru olabilir mi?" sorusuna yer gerçeğiyle cevap (%0,086 ve %0,737); (3) Şekil 7: izleme kaybı hızlı dönmede (19 °/s), kötü başlatma ATE'de görünmüyor.

## Cevaplar

### Konu 1: Klasik optik akış: Lucas-Kanade ve Horn-Schunck

#### Önce hatırla

**Soru 1.** ∇*I*(*x*ᵢ) = *γ*ᵢ*n* ise *M* = (Σᵢ *wγ*ᵢ²) *nn*ᵀ olur. Rütbe 1'dir: *λ*₁ = Σᵢ *wγ*ᵢ², *λ*₂ = 0. Sıfır özdeğerin özvektörü *n*'ye diktir; bu, kenar boyunca kaydırmadır. Pencere kenar boyunca kayınca kare fark değişmez. Bu derste aynı matris Lucas-Kanade'nin normal denklemlerinde çıkar; *λ*₂ = 0 açıklık sorunudur (Bölüm 3 ve 5).

**Soru 2.** Örnekleme sıklığı yarıya iner; Nyquist sınırı da yarıya iner. Önce alçak geçiren süzgeç uygulanmazsa yüksek frekanslar örtüşür (aliasing) ve sahte desen oluşur. 3. seviyede (0'dan sayılır) ölçek 2³ = 8'dir: 1 piksel, tam çözünürlükte 8 pikseldir. Bu derste 16 piksellik hareket 3. seviyede 2 piksele iner; Taylor yaklaşımı orada yeniden geçerli olur (Bölüm 7).

**Soru 3.** Veri terimi Σₚ *C*(*p*, *D*ₚ) her pikselin eşleme maliyetidir. Düzgünlük terimi komşu disparitelerin farkını *P*₁, *P*₂ ile cezalandırır. Veri tek başına dokusuz bölgede ve tekrarlı desende belirsizdir; düzgünlük bilgiyi komşulardan taşır. Horn-Schunck aynı yapıyı optik akışa uygular: veri terimi parlaklık sabitliği, düzgünlük terimi akışın gradyanıdır (Bölüm 9).

#### Kendini sına

**Soru 1: b)** Doğru: kısıt ∇*I*·**u** = −*I*ₜ tek bir doğrudur; yalnız normal bileşen *u*ₙ = −*I*ₜ/|∇*I*| = 10/5 = 2 belirlenir (HS §4). (1,2; 1,6) bu doğrunun orijine en yakın noktasıdır, gerçek akış olmak zorunda değildir. Dik bileşen denklemde geçmez: açıklık sorunu.

**Soru 2: d)** Doğru: büyük ve çok küçük özdeğer kenardır (Ders 0006). Kovaryans *σ*ₙ²*M*⁻¹ küçük özdeğerin yönünde 1/0,2 = 5 kat büyür; standart sapma *σ*ₙ/√(0,2) ≈ 2,24 *σ*ₙ olur (SZ 8.44). `det M > 0` matematiksel olarak çözümü var eder ama gürültüye karşı güvence vermez; Shi-Tomasi bu yüzden *λ*ₘᵢₙ'e bakar.

**Soru 3: a)** Doğru: *u* = *ū* − 0·(…)/*α*² = *ū*. Payda `α² > 0` olduğu için tanımlıdır. Bilgi komşulardan gelir; dokusuz bölge sınırdan içeri dolar (HS §13). Yeni değer pikselin kendi eski değerine doğrudan bağlı değildir (HS §12).

**Soru 4: c)** Doğru: en kaba seviye 3'tür; ölçek 2³ = 8; 12/8 = 1,5 piksel (SZ 8.15; Bölüm 7). Tahmin her seviyede **g**⁽ˢ⁻¹⁾ = 2(**g**⁽ˢ⁾ + **d**⁽ˢ⁾) ile taşınır. Kod 3. bölüm: 12 piksellik kaymada tek seviye 12,37, 4 seviye 0,009 EPE.

**Soru 5: b)** Doğru: (*u*, *v*, 1) vektörü küçük akışta kısadır; aynı mutlak hata büyük açı yapar. Büyük akışta vektör uzundur, aynı hata küçük açı yapar. Kod 2. bölüm: EPE 0,0123'te AE 0,592° (0,5 piksel) ve 0,055° (8,6 piksel).

### Konu 2: Demet ayarı ve seyrek çözüm

#### Önce hatırla

**Soru 1.** (*J*ᵀ*J* + *λD*) Δ = −*J*ᵀ*r*, *D* = diag(*J*ᵀ*J*). *λ* → 0 Gauss-Newton adımıdır; *λ* → ∞ kısa, ölçekli bir gradyan inişi adımıdır. Kazanç oranı = gerçek azalma / modelin öngördüğü azalma. Oran pozitifse adım kabul edilir ve *λ* ← *λ*/10; değilse adım reddedilir ve *λ* ← 10*λ*. Demet ayarı aynı algoritmayı binlerce parametreyle çalıştırır. Bu derste yeni olan, *J*ᵀ*J*'nin yapısını kullanarak bu denklemi hızlı çözmektir.

**Soru 2.** *R* dokuz sayıdır. *R*ᵀ*R* = *I* altı bağımsız denklem verir (simetrik matrisin üst üçgeni). det *R* = +1 yalnız işaret seçer. Kalan serbestlik 9 − 6 = 3'tür. Eksen *k̂*, açı *θ* ise `R = I + sin θ[k̂]_(×) + (1 − cos θ)[k̂]_(×)^2` (SZ (2.34)). Bu derste "üç serbestliği üç sayıyla nasıl temsil edelim?" sorusu önemli olacak.

**Soru 3.** ∂*y*/∂*x* = (∂*f*/∂*g*)∂*g*/∂*x*: (*m*×*k*)(*k*×*n*) = *m*×*n*. İzdüşüm de bir zincirdir: dönme ve öteleme, perspektif bölme, iç parametre (SZ (6.44)-(6.47)). Jacobian'ı her halkanın küçük Jacobian'larının çarpımı olarak kuracağız (SZ (6.48)).

#### Kendini sına

**Soru 1: b)** Doğru: `exp([δω]_(×))RX ≈ RX + δω×RX = RX − (RX)×δω = RX − [RX]_(×) δω` (SZ (2.36)). İşaret çapraz çarpımın ters simetrisinden gelir.

**Soru 2: d)** Doğru: her gözlem tek bir noktaya ve tek bir kameraya bağlıdır. İki parametre ortak bir artıkta geçmiyorsa *H*'deki elemanları sıfırdır (TRIGGS §5). Bu, ok başı yapısının ve Schur elemesinin temelidir.

**Soru 3: a)** Doğru: *X*′ = *sQX* + *τ*, *R*′ = *RQ*ᵀ, *t*′ = *st* − *RQ*ᵀ*τ* altında `X^(c′) = sX^c` ve *π*(*sX*ᶜ) = *π*(*X*ᶜ). 15 boyutlu izdüşümsel belirsizlik yalnız kalibre edilmemiş durumdadır (TRIGGS §9.1). Kodda 7 sıfır özdeğer.

**Soru 4: c)** Doğru: *S* yalnız kamera parametrelerini içerir: 6·50 − 7 = 293. Noktaların 3·20 000 = 60 000 parametresi 3×3 bloklar hâlinde elenir. Tam *H* 60 293×60 293 olurdu; yoğun saklamak 29 GB ister.

**Soru 5: b)** Doğru: Huber'de her aykırı gözlem en çok *δ* kadar çeker ama hiç sıfıra inmez; 196 aykırı gözlem birlikte çözümü kaydırdı (iç değer RMS 3,02). Cauchy azalan etkilidir (iç değer RMS 0,885). Bedeli: Cauchy dışbükey değildir ve iyi ilk değer ister.

### Konu 3: Hareketten yapı ve COLMAP

#### Önce hatırla

**Soru 1.** `E = [t]_(×) R`'nin ayrıştırması dört (*R*, *t*) verir; kiralite denetimi noktaların iki kameranın önünde olduğu çözümü seçer. *t* yalnız yön olarak bilinir: ‖*t*‖ = 1 alınır. Ölçek bilinmez. Bu ders bu ölçeksiz iki görüntülü çözümle başlar; sonraki her kamera bu ölçeğe bağlanır.

**Soru 2.** `σ_z ∝ 1/sin(θ/2)`. Açı yarıya inerse derinlik hatası yaklaşık iki katına çıkar. 1°'de derinlik hatası yanal hatanın yüz katından büyüktür. Bu yüzden SfM hem başlangıç çiftinde hem her yeni noktada en küçük açı ister (COLMAP §4.3).

**Soru 3.** Yedi: üç dönme, üç öteleme, bir ölçek (SZ §7.4.3). İlk kamera ve bir öteleme bileşeni sabitlenir. Schur tümleyeni nokta bloklarını eler: *S* = *U* − *WV*⁻¹*W*ᵀ. Kalan sistem yalnız kameralardadır; nokta sayısı kamera sayısından çok büyük olduğu için çözüm ucuzlar. Bu derste aynı çözücü artımlı SfM'in içinde her yeni görüntüden sonra çalışır.

#### Kendini sına

**Soru 1: b)** Doğru: `N_H/N_E = 0,979 ≥ 0,8`. Saf dönmede *t* = 0, *E* = 0; düzlemde *E* tek değil. Kodda komşu karelerin hepsi bu durumdaydı (oran 0,90-0,94, açı 0,1-0,5°).

**Soru 2: d)** Doğru: *f*ᵢⱼ = *d*ᵢ² + *d*ⱼ² − 2*d*ᵢ*d*ⱼ*c*ᵢⱼ − *d*ᵢⱼ²; Grunert yerine koymasıyla *u*'da dördüncü derece (SZ (6.41)). Elle örnekte iki gerçek çözüm çıktı: *d*₁ = 2 ve *d*₁ = 6; (1, 1, 3) noktası doğrusunu seçti.

**Soru 3: a)** Doğru: *X*ᵢᶜ = Σⱼ *α*ᵢⱼ*c*ⱼᶜ, Σⱼ *α*ᵢⱼ = 1 olduğu için öteleme de korunur. Her nokta iki satır ekler: *M* 2*n*×12. Kodda 60 noktada *M* 120×12, en küçük tekil değer 0.

**Soru 4: c)** Doğru: geometrik dizi Σ *n*₀*r*ᵏ ≤ *Nr*/(*r* − 1). Her görüntüden sonra çalışsaydı *N*(*N* + 1)/2 olurdu. COLMAP buna amortize doğrusal süre der (§4.4). Kodda 50 karede 22 küresel BA çalıştı.

**Soru 5: b)** Doğru: satır dünya→kamera dönüşümüdür: *X*ᶜ = *RX* + *t*. Merkezde *X*ᶜ = 0: *C* = −*R*ᵀ*t*. pycolmap'te `projection_center()`.

### Konu 4: Görsel SLAM ve ORB-SLAM3

#### Önce hatırla

**Soru 1.** Bütün noktalar ve öteleme aynı *λ* > 0 ile çarpılırsa izdüşüm değişmez: *λX*/(*λZ*) = *X*/*Z*. Görüntü *λ*'yı taşımaz. Bu yüzden *t*'nin yalnız yönü bulunur; gelenek ‖*t*‖ = 1'dir. Bu derste aynı gerçeğin uzun bir videoda yavaş yavaş birikmesini göreceğiz: ölçek kayması. Ölçek her yeni üçgenlemede biraz değişir.

**Soru 2.** Görüntünün öznitelikleri haritadaki 3B noktalarla eşleştirilir. 2B-3B eşleşmelerden PnP + RANSAC ile poz bulunur. Sonra yeni noktalar üçgenlenir. Her yeni poz önceki pozlara dayanır; önceki hatalar yeni poza geçer. Bu birikime kayma (drift) denir. Demet ayarı kaymayı azaltır ama yalnız aynı noktaları gören görüntüler arasında. Döngü kapanmazsa uzak görüntüler arasındaki tutarsızlık kalır.

**Soru 3.** Yedi: 3 dönme, 3 öteleme, 1 ölçek. Bütün sahneye aynı benzerlik dönüşümü uygulanırsa yeniden projeksiyon hatası değişmez (TRIGGS §9). Pratikte ilk kameranın pozu sabitlenir ve ölçek için bir uzaklık sabitlenir (ör. ilk iki kamera arası 1). ORB-SLAM3 yerel demet ayarında pencere dışındaki ana kareleri sabit tutar (ORBS3 §V-C). Bu işin amacı harita birleştirmedeki kaynak demet ayarında açıkça yazılır: "to fix gauge freedom" (ORBS3 §VI-B, adım 3).

#### Kendini sına

**Soru 1: b)** Doğru: *S* = diag(1, 1, −1), iz(*DS*) = 3 + 2 − 0,5 = 4,5, *s* = 4,5/2 = 2,25 (Bölüm 12, Adım 4). 2,75, *S* unutulup iz *D* = 5,5 kullanılınca çıkar (Hata 6). 4,5, *σ*ₚ²'ye bölmeyi unutmaktır. 1,5 yalnız en büyük tekil değeri kullanır: 3/2.

**Soru 2: c)** Doğru: RPE'de 99 terimden yalnız biri 0,2: √(0,04/99) ≈ 0,02 m. ATE'de hizalama sıçramayı ikiye böler: yarı kareler −10, yarısı +10 cm; RMS 10 cm (Alıştırma 2: *δ*√(*f*(1 − *f*)), *f* = 0,5). Tek hata RPE'de seyrelir, ATE'de yola yayılır.

**Soru 3: a)** Doğru: tek kameralı gözlemler benzerlik dönüşümü altında değişmez (Bölüm 11 teoremi); her yerel pencere kendi ölçeğini taşır. Döngü kısıtı ölçek oranını gözlenir kılar; SE(3) grafında bu değişken yoktur. Kod 4. bölüm: SE(3) grafı 0,630 m, Sim(3) grafı 0,049 m. ORBS3 §VI-A adım 3: tek kamerada *T*ₐₘ ∈ Sim(3).

**Soru 4: d)** Doğru: Bölüm 14 teoremi: hız elenince *s* yalnız konumun ikinci farkıyla çarpılır; sabit hızda ikinci fark sıfırdır ve her *s* denklemi sağlar. İvmeölçer hızı değil özgül kuvveti ölçer. Yerçekimi büyüklüğü bilinir ama sabit hızda yalnız yön bilgisi verir. Yaw açısı ayrıca her durumda gözlenmez (ORBS3 (9)).

**Soru 5: b)** Doğru: sabit kareler noktaları daha önceki tutarlı haritaya bağlar ve 7 serbestlikli (tek kamera) belirsizliği giderir (Bölüm 9; ORBS3 §V-C; aynı fikir kaynak demet ayarında "to fix gauge freedom" diye yazılır, §VI-B adım 3; Ders 0022). Pozları değişken olsaydı pencere bütünüyle dönüp kayabilirdi ve yerel ayar haritanın geri kalanından kopardı.

### Konu 5: Proje: 200 karelik videoda COLMAP ve ORB-SLAM3

#### Önce hatırla

**Soru 1.** `E = [t]_(×) R` homojendir: *t* ancak bir ölçek çarpanıyla bulunur; `recoverPose` ‖*t*‖ = 1 döndürür. Kamera yalnız dönerse *t* ≈ 0 olur ve *E* ≈ 0 olur; *t*'nin yönü gürültüyle belirlenir. Bu derste bunu ölçüyoruz: 0,67 mm taban çizgisinde öteleme yönü hatası 103,9° çıktı (Bölüm 10).

**Soru 2.** Yedi: dönme 3, öteleme 3, ölçek 1. Bütün kameraları ve noktaları aynı benzerlik dönüşümüyle taşımak yeniden projeksiyon hatasını değiştirmez (TRIGGS §9). Bu yüzden iki tek kamera yörüngesi ancak 7 serbestlikli bir dönüşümle, yani Sim(3) ile karşılaştırılır (Bölüm 7).

**Soru 3.** Kareyi etkin haritaya göre konumlar: eşleşen harita noktalarının yeniden projeksiyon hatasını en küçükler. Kayıp olunca önce Atlas'taki bütün haritalarda yeniden konumlanmayı (relocalization) dener. Başaramazsa bir süre sonra etkin haritayı etkin olmayan olarak saklar ve sıfırdan yeni harita başlatır (ORBS3 §III). Bu derste aynı politikanın basit bir sürümünü yazıyoruz.

#### Kendini sına

**Soru 1: b)** Doğru: *oN* − *o*(*o* + 1)/2 = 20·300 − 210 = 5790 (Bölüm 4). 6000 son 20 satırın daralmasını unutur. 5980 *o*(*o* + 1)/2 yerine yalnız *o* çıkarır. 44 850 kapsamlı eşlemedir: 300·299/2.

**Soru 2: c)** Doğru: *S* = diag(1, 1, −1); *s* = tr(*SD*)/*σ*ₚ² = (5 + 3 − 1)/2 = 3,5 (Bölüm 7). 4,5 *S*'yi unutur: (5 + 3 + 1)/2. 4 yalnız *d*₁ + *d*₂'yi alır. Çözüm vardır: *R* = *USV*ᵀ gerçek bir dönmedir.

**Soru 3: a)** Doğru: RPE kısa aralıktaki hatayı, ATE bütün şekli ölçer (Bölüm 8, Şekil 2). B'nin ardışık hareketleri doğru ama küçük hatalar birikmiş; A ise her adımda titrer ama ortalamada doğru yerde kalır. ATE tek başına bu farkı göstermez. Döngü kapatma hakkında bu iki sayı tek başına bilgi vermez.

**Soru 4: d)** Doğru: COLMAP önce nokta başına ortalamayı alır (A: 1, B: 3), sonra noktaların ortalamasını: (1 + 3)/2 = 2 (Bölüm 5; kod 4. bölümde 0,6915 = 0,6915). 1,67 gözlem başına ortalamadır: 10/6. 1,91 gözlem başına RMS'dir: √(22/6). 1,41 hiçbir tanıma uymaz.

**Soru 5: b)** Doğru: *ω* = 30*π*/180 = 0,524 rad/s; *b* ≈ *fωT*ₑ = 600·0,524·0,01 = 3,14 px (Bölüm 1). Bu, dedektör ölçeğine yakındır; eşleşme düşer. Nedeni kaynakta gider: yavaş hareket, kısa pozlama, iyi ışık. Oran testini gevşetmek aykırı eşleşmeyi artırır.

## Ders özeti

- Optik akış, parlaklık sabitliğinden *I*x*u* + *I*y*v* + *I*t = 0 denklemiyle başlar; tek denklem iki bilinmeyen verir (açıklık sorunu). Lucas-Kanade pencerede en küçük kareler çözer; Horn-Schunck düzgünlük terimi ekler; büyük hareket için piramit gerekir.
- Demet ayarı bütün kameraları ve noktaları birlikte ayarlayıp yeniden izdüşüm hatasını en küçükler. Jacobian seyrektir; Schur tümleyeni noktaları eler. Ayar serbestliği 7'dir: ilk kamera ve bir ölçek bileşeni sabitlenir. İlk değer yerel minimumu belirler.
- SfM görüntüleri sırayla kaydeder: başlangıç çifti, PnP, üçgenleme, yerel ve küresel demet ayarı. COLMAP bu hattı veritabanı ve komutlarla çalıştırır. SLAM aynı işi çevrim içi yapar; tek kamerada ölçek kayması Sim(3) döngü kapatmayla düzelir.
- Poz hatası ölçeğe kadar hizalanarak ölçülür: Umeyama ile Sim(3), sonra ATE RMSE ve RPE. Tek hata RPE'de seyrelir, ATE'de yola yayılır. Proje ölçümü: poz hatası, aşama süreleri, kaydedilen kare oranı, ortalama yeniden projeksiyon hatası.
- Her ölçümü tek koşuya bağlama; sınırdaki durumda birkaç koşunun dağılımını raporla ve başarısızlığı yer gerçeğiyle çözümle.

## Gezinme

- Önceki ders: Derin Öğrenme 4.4 — İki görüntü geometrisi ve stereo (yakında)
- Sonraki ders: Derin Öğrenme 4.6 — Öğrenilmiş öznitelikler ve eşleme (yakında)
- Aşama dizini: [Derin Öğrenme 4 — Görüntü işleme ve geometrik görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-4/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Horn, Schunck — Determining Optical Flow](https://dspace.mit.edu/handle/1721.1/6337) — Konu 1: (MIT AI Memo 572, 1980; Artificial Intelligence 1981). §1 optik akışın tanımı; §2 nesne hareketiyle ilişki (dönen küre, hareketli ışık); §4 kısıt denklemi `E_x u + E_y v + E_t = 0`, normal bileşen, Şekil 1; §5 düzgünlük kısıtı ve Laplace; §7 küp türevleri, Şekil 2; §8 Laplace yaklaşığı *κ*(*ū* − *u*), ağırlıklar 1/6 ve 1/12, Şekil 3; §9 en küçükleme, `E² = α² E_c² + E_b²`, doğrusal sistem; §10 determinant ve yerel ortalamadan fark, *α*² seçimi, Şekil 4; §11 *α*² → 0; §12 yinelemeli çözüm; §13 düzgün bölgenin dolması; §14 yineleme sayısı; §15 kısıtın sıkılığı; Ek A Taylor türetmesi.

Kaynak 2: [Baker, Matthews — Lucas-Kanade 20 Years On: A Unifying Framework](https://www.ri.cmu.edu/publications/lucas-kanade-20-years-on-a-unifying-framework/) — Konu 1: (IJCV 2004). §2.1 amaç (1)-(5); §2.2 türetme: Taylor (6), bükme Jacobian'ı (7)-(8), türev (9), kapalı çözüm (10), Gauss-Newton Hessian'ı (11); Şekil 1 algoritma özeti.

Kaynak 3: [Szeliski — Computer Vision: Algorithms and Applications](https://szeliski.org/Book/) — Konu 1: (1. baskı taslağı, 3 Eylül 2010). §4.1.1 oto-korelasyon matrisi (4.5)-(4.8), Shi-Tomasi en küçük özdeğer, Harris (4.9); §4.1.4 öznitelik izleme, sürüklenme, KLT, Şekil 4.28; §8.1.1 hiyerarşik hareket kestirimi (8.15); §8.1.3 artımlı iyileştirme: LK Taylor açılımı (8.33)-(8.37), kısıt denklemi (8.38), normal denklemler (8.39)-(8.42), şablon gradyanı (8.43), durma ölçütü, açıklık sorunu ve koşullanma (Şekil 8.3-8.4), belirsizlik (8.44) (s. 392-397); §8.4 optik akış (8.69), Horn-Schunck (8.70), yerel-küresel birleşim (8.71), sağlam ve yöne bağlı düzgünlük (s. 409-413). Konu 2: (1. baskı taslağı, 3 Eylül 2010). §7.4 demet ayarı: izdüşüm zinciri ve Şekil 7.7, (7.49)-(7.55) (s. 363-364); §7.4.1 seyreklik, Şekil 7.9 iki parçalı graf, Jacobian ve Hessian, (7.56) Schur tümleyeni, dipnot 14 sıralama, yerel minimum (s. 364-367); §7.4.3 7 serbestlikli ayar belirsizliği ve *λ* diag(*A*) (s. 370-371); §2.1.4 eksen-açı ve kuaterniyon (2.29)-(2.42) (s. 41-44); §6.1.4 sağlam en küçük kareler ve IRLS (6.25)-(6.27) (s. 318); §6.2.2 yinelemeli poz ve zincir kuralı (6.42)-(6.48) (s. 324-326); Ek A.3 doğrusal olmayan en küçük kareler ve LM (A.45)-(A.50) (s. 746-747). Konu 3: (1. baskı taslağı, 3 Eylül 2010). §6.1.5 mutlak yönelim (6.32); §6.2 poz kestirimi: P3P/PnP, DLT (6.33)-(6.35), kosinüs yasası (6.36)-(6.41), yinelemeli iyileştirme (6.42)-(6.43) (s. 321-324); §7.4.3 belirsizlik, kabartma belirsizliği ve 7 serbestlikli ayar (s. 370); §7.4.4 İnternet fotoğraflarından yeniden yapılandırma: başlangıç çifti, artımlı BA ve dördüncü derece maliyet (s. 371-372). Konu 4: (1. baskı taslağı, 2010). §6.2 poz kestirimi (PnP); §7.4 demet ayarı. Konu 5: (1. baskı taslağı, 2010). §3.4 Fourier dönüşümü: Tablo 3.1 (kaydırma, evrişim, türev, Parseval), Tablo 3.2 (Gauss çifti); §2.1.4 dönmeler, Rodrigues formülü (2.34); §7.4 demet ayarı.

Kaynak 4: [OpenCV 4.x belgesi](https://docs.opencv.org/4.x/) — Konu 1: video modülü: `calcOpticalFlowPyrLK` (`winSize`, `maxLevel`, `criteria`, `status`, `err`, `minEigThreshold`, Bouguet'nin piramitli uygulamasına gönderme), `calcOpticalFlowFarneback` (`pyr_scale`, `levels`, `winsize`, `iterations`, `poly_n`, `poly_sigma`, Farnebäck 2003'e gönderme); imgproc: `goodFeaturesToTrack`. Bu derste kullanılan sürüm 5.1.0'dır; kullanılan adlar ve parametreler aynıdır. Konu 3: calib3d: `solvePnPRansac` (örnekleme çözücüsü notu), `solveP3P`, `solvePnP` (`SOLVEPNP_EPNP`, `SOLVEPNP_AP3P`), `solvePnPRefineLM`, `findEssentialMat`, `recoverPose`, `undistortPoints`, `undistort`. OpenCV 5.1.0 ile denendi. Konu 4: calib3d: `solvePnPRansac`, `solvePnPRefineLM`, `findEssentialMat`, `recoverPose`, `triangulatePoints`, `undistortPoints`, `estimateAffine3D` (`force_rotation` biçimi); features2d: `ORB_create`, `BFMatcher`. Bütün adlar OpenCV 5.1.0 ile denendi. pycolmap 4.2.1: `estimate_sim3d`. Konu 5: imgproc: `Laplacian`, `GaussianBlur`; calib3d: `undistort`, `undistortPoints`, `findEssentialMat`, `recoverPose`, `triangulatePoints`, `solvePnPRansac`, `solvePnPRefineLM`, `Rodrigues`; features2d: `ORB_create`, `BFMatcher`; videoio: `VideoCapture`, `VideoWriter`. Bütün adlar OpenCV 5.1.0 ile denendi.

Kaynak 5: [Teed, Deng — RAFT: Recurrent All-Pairs Field Transforms for Optical Flow](https://arxiv.org/abs/2003.12039) — Konu 1: (2020). Özet ve §4: sonuçların uç nokta hatası (EPE) ile verilmesi. Ayrıntı Ders 0029'da.

Kaynak 6: [Triggs, McLauchlan, Hartley, Fitzgibbon — Bundle Adjustment: A Modern Synthesis](https://lear.inrialpes.fr/pubs/2000/TMHF00/) — Konu 2: (1999). §2.2 parametreleştirme, dönmede yerel artım (s. 5-7); §3.3 radyal sağlam kayıp (3) (s. 12); §4.2-4.3 sönümlü Newton (7), Gauss-Newton (8)-(9), sağlamlaştırılmış GN (10)-(11) (s. 16-17); §5 ağ yapısı, Şekil 3 (s. 19-21); §6.1 Schur tümleyeni ve indirgenmiş sistem (16)-(19) (s. 21-22); §9 ayar serbestliği, §9.1 7 boyutlu benzerlik grubu (s. 36-37); §9.3 iç kısıtlar (s. 41). Konu 5: (1999). §9 ayar serbestliği: tek kamerada 7 serbestlik (benzerlik dönüşümü).

Kaynak 7:  — Konu 2: SciPy 1.18.1 `scipy.optimize.least_squares` belge metni (kurulu sürümün kaynağından okundu): `jac_sparsity` (yalnız sonlu farkta, `lsmr` çözücüsünü zorlar, `method="lm"` için belge "etkisiz" der, 1.18.1 kodu ise `ValueError` fırlatır), `loss` ve `f_scale` (*ρ*(*f*²/*C*²)*C*², bileşen başına), `nfev` tanımı; sağlam kayıp TRIGGS'e göre uygulanır.

Kaynak 8: [Schönberger, Frahm — Structure-from-Motion Revisited](https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html) — Konu 3: (CVPR 2016). §2 artımlı SfM: yazışma araması, başlangıç, kayıt (PnP), üçgenleme, demet ayarı, (1) amaç ve Şekil 2 hattı; §4.1 sahne grafı zenginleştirme (`N_H/N_F`, `N_E/N_F`, panoramik ve düzlem ayrımı); §4.2 sonraki en iyi görüntü (çok çözünürlüklü puan, Şekil 3-4); §4.3 sağlam üçgenleme, (2)-(5) açı, derinlik ve yeniden izdüşüm hatası; §4.4 yerel/küresel BA, Cauchy kaybı, süzgeç, yeniden üçgenleme; §5 deney eşikleri (*α* = 2°, *t* = 8 px) ve Tablo 1. Kod: [github.com/colmap/colmap](https://github.com/colmap/colmap) (makalede verilen adres); bu derste pycolmap 4.2.1 ile denendi. Konu 5: (CVPR 2016). §2.1 yazışma araması: öznitelik çıkarma, eşleme, geometrik doğrulama; §2.2 artımlı yeniden yapılandırma: başlatma ("kötü bir başlatmadan hiç kurtulamayabilir"), görüntü kaydı (PnP), üçgenleme, demet ayarı ve (1) yeniden projeksiyon hatası; §4 katkılar (sonraki en iyi görüntü, sağlam üçgenleme).

Kaynak 9: [TUM RGB-D veri kümesi — dosya biçimleri](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats) — Konu 3: : fr1 renk kamerası iç parametreleri ve bozulma katsayıları, `groundtruth.txt` biçimi (renk kamerasının optik merkezi, dünya çerçevesinde). Konu 5: : fr1 RGB iç parametreleri ve *d*₀, …, *d*₄; `groundtruth.txt` biçimi (optik merkezin konumu ve yönelimi, Unix zamanı). Veri: `rgbd_dataset_freiburg1_xyz`.

Kaynak 10:  — Konu 3: Adla anılan özgün çalışmalar (bu aşamanın kaynak listesinde yok; formülleri yukarıda baştan türetildi ya da işlevi anlatıldı): Moreno-Noguer, Lepetit, Fua (2007) EPnP (SZ §6.2'nin andığı); Pan, Baráth, Pollefeys, Schönberger (2024) GLOMAP.

Kaynak 11:  — Konu 4: Campos, Elvira, Gómez Rodríguez, Montiel, Tardós — [ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map SLAM](https://arxiv.org/abs/2007.11898) (2020; IEEE T-RO 2021). §I: kısa, orta ve uzun vadeli veri ilişkilendirme, katkılar (DBoW2 zaman tutarlılığı, Atlas); §II-A görsel SLAM (anahtar kare yöntemleri, ortak görünürlük grafı); §II-B: IMU ile tek kamerada ölçeğin gözlenebilmesi; §III ve Şekil 1: Atlas, izleme, yerel haritalama, döngü ve harita birleştirme, tam BA; §IV-A MLPnP ile yeniden konumlama; §IV-B düzeltilmemiş stereo; §V-A (1) durum, (2) ataletsel artıklar, (3) yeniden projeksiyon hatası, (4) görsel-ataletsel maliyet; §V-B (5)-(10) IMU başlatması (2 s, 4 Hz, %5 ve %1 ölçek hatası); §V-C izleme ve haritalama; §V-D izleme kaybı; §VI: yer tanıma (DBoW2 %50-80, denetimli %100 kesinlik %30-40 duyarlılık), §VI-A altı adım (Horn ile Sim(3)/SE(3)), §VI-B görsel harita birleştirme dört adım (ayar serbestliği), §VI-C görsel-ataletsel birleştirme, §VI-D döngü kapatma; §VII: ATE, Sim(3) / SE(3) hizalama, |1 − *s*|, 10 çalıştırmanın medyanı; §VII-C çok oturum; §VII-D süreler (30-40 kare/s, 3-6 ana kare/s, yer tanıma 10 ms).

Kaynak 12:  — Konu 4: Triggs, McLauchlan, Hartley, Fitzgibbon — [Bundle Adjustment — A Modern Synthesis](https://lear.inrialpes.fr/pubs/2000/TMHF00/) (1999). §9 ayar serbestliği (7: dönme, öteleme, ölçek).

Kaynak 13:  — Konu 4: TUM RGB-D veri kümesi, [dosya biçimleri](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats): fr1 iç parametreleri ve bozulma katsayıları; yer gerçeği satırı `zaman tx ty tz qx qy qz qw` (optik merkezin dünyadaki konumu ve yönelimi); derinlik ölçeği 5000.

Kaynak 14:  — Konu 4: Adla anılan makaleler (kaynak notunda yok; bölüm numarası verilmez, bu derste metinleriyle doğrulanmadı): Umeyama, "Least-squares estimation of transformation parameters between two point patterns" (1991); Horn, "Closed-form solution of absolute orientation using unit quaternions" (1987; ORBS3 [77]); Sturm ve ark., "A benchmark for the evaluation of RGB-D SLAM systems" (2012; ORBS3 [81]); Mur-Artal, Montiel, Tardós, "ORB-SLAM" (2015; ORBS3 [2]) — ana kare ölçütleri ve ana kare eleme eşikleri; Gálvez-López, Tardós, "Bags of binary words for fast place recognition" (2012; ORBS3 [9]); Strasdat ve ark., "Scale drift-aware large scale monocular SLAM" (2010; ORBS3 [56]).

Kaynak 15: [Campos ve ark. — ORB-SLAM3](https://arxiv.org/abs/2007.11898) — Konu 5: (2020). §III sistem özeti: Atlas, izleme, yerel haritalama, döngü ve harita birleştirme iş parçacıkları; izleme kaybında yeniden konumlanma ve yeni harita; §V-D izleme kaybına dayanıklılık; §VI harita birleştirme ve döngü kapatma: Sim(3) hizalama, Horn'un kapalı çözümü ([77]); §VII deneyler: RMS ATE ([81]), saf tek kamerada Sim(3), diğerlerinde SE(3), ölçek hatası |1 − *s*|; Tablo VI izleme ve haritalama süreleri (ms); Şekil 4 on çalıştırmanın ATE dağılımı.

Kaynak 16:  — Konu 5: pycolmap 4.2.1 (COLMAP'in Python bağlaması): `extract_features`, `match_sequential` (`SequentialPairingOptions`), `incremental_mapping` (`IncrementalPipelineOptions`), `Reconstruction.compute_mean_reprojection_error`, `Image.cam_from_world`, `estimate_sim3d`, `Database`. Adlar kurulu sürümde denendi.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
