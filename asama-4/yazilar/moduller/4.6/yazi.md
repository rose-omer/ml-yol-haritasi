# Derin Öğrenme 4.6 — Öğrenilmiş öznitelikler ve eşleme: SuperPoint, LightGlue ve eşleme karşılaştırması

Derin Öğrenme Türkçe · Aşama 4 · Ders 4.6 · Okuma süresi: yaklaşık 210 dk

**Bu dersin sonunda:**

- SuperPoint'i üç adımda (MagicPoint, homografik uyarlama, ortak eğitim) anlatır, kodlayıcının 1 300 865 parametresini ve 84 piksellik alıcı alanını elle sayar, 65 kanallı hücre sınıflamasını ve derinlikten uzaya dönüşümü elle uygularsın.
- Tanımlayıcıyı iki kübik ara değerle örnekler, L2 normalleştirir, homografik uyarlamanın küçük sürümünü NumPy ve `warpPerspective` ile kurar, SIFT ve ORB'ye karşı tekrarlanabilirlik ölçersin.
- SuperGlue'nun dikkat katmanlarını ve "eşleşme yok" kutusunu yazar, Sinkhorn yinelemesini türetir, log uzayında NumPy ile uygularsın.
- LightGlue'nun dönen konum kodlamasının yalnız göreli konuma bağlı olduğunu ispatlar, atama matrisini kurar, uyarlamalı derinlik ve genişliği ms olarak ölçer, SuperPoint + LightGlue + RANSAC ile göreli poz kestirirsin.
- SIFT, ORB, SuperPoint + LightGlue ve XFeat'i aynı nokta bütçesiyle karşılaştırır; MMA, köşe hatası ve kare başına süreyi koşullarıyla raporlarsın.

## Bu derste

- Konu 1: SuperPoint: öz-denetimli öznitelik noktası
- Konu 2: Öğrenilmiş eşleme: SuperGlue ve LightGlue
- Konu 3: Proje: öznitelik eşleme karşılaştırması

## Konu 1: SuperPoint: öz-denetimli öznitelik noktası

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 4.3](0012-homografi-dlt-ve-duzlem-esleme.html)): `H = [[1, 0, 6], [0, 1, −2], [0, 0, 1]]`. (3,5; 3,5) noktası nereye gider? `warpPerspective(src, M)` hedef pikseli nasıl doldurur?

**Soru 2.** Soru 2 ([Aşama 3, Ders 0003](../../asama-3/lessons/0003-kayip-fonksiyonlari.html)): logitler (2, 0, 0), doğru sınıf 0. Softmax çapraz entropisi kaçtır?

**Soru 3.** Soru 3 ([Ders 4.2, Konu 2](0006-gradyan-kenar-ve-kose-tespiti.html)): Harris tepkisinde maksimum olmayanı bastırma (NMS) ne yapar? 3×3 pencerede bir piksel ne zaman kalır?

### Neden gerekli

Ders 4.5'te COLMAP ve ORB-SLAM3 SIFT ya da ORB ile başladı. Her iki dedektör de elle tasarlanmıştır. Zayıf yönleri bilinir:

- **Gürültü.** Gece IR modunda ya da yüksek kazançta (Ders 4.1, Konu 3) Harris ve FAST sahte köşe üretir. SuperPoint makalesinde (SP Tablo 2) gürültülü sentetik görüntüde FAST'in ortalama kesinliği 0,405'ten 0,061'e düşer.
- **Işık değişimi.** Gündüz ve akşam kareleri arasında aynı köşe aynı yerde bulunmayabilir.
- **İki ayrı adım.** Klasik hat önce nokta bulur, sonra her noktaya ayrı bir tanımlayıcı hesaplar. İki adım hesap paylaşmaz.

Öğrenilmiş bir dedektör bu sorunları veriden çözebilir. Ama bir engel var: "ilgi noktası" anlamsal bir kavram değildir. "Sol göz" ya da "masa köşesi" etiketlenebilir; "iyi bir öznitelik noktası" etiketlenemez. İnsan etiketçi hangi pikselin tekrarlanabilir olduğunu bilemez. SuperPoint (2017) bu engeli öz-denetimle (self-supervision) aşar: etiketi ağın kendisi, geometriyi kullanarak üretir. Konu 2'deki SuperGlue ve LightGlue, SuperPoint noktalarını eşler. Konu 3'te bu hattı SIFT ve ORB ile karşılaştıracağız.

### Sezgi

Bir öğretmen düşün. Öğretmen yalnız basit şekilleri bilir: üçgen, dörtgen, yıldız. Köşeleri doğru gösterir. Öğrenci önce bu şekillerle çalışır. Sonra gerçek bir fotoğraf gelir. Öğrenci emin değildir. Fotoğrafı yüz kez farklı açıdan, farklı ölçekte görür. Her seferinde bulduğu noktaları fotoğrafın asıl düzlemine geri taşır ve hepsini üst üste koyar. Birçok görünümde tekrar eden noktalar güçlenir; tek görünümde çıkan rastlantılar söner. Bu ortalama, öğrencinin yeni etiketidir. Öğrenci bu etiketle tekrar çalışır ve kendi öğretmenini geçer.

SuperPoint'in üç adımı budur (SP Şekil 2):

![SuperPoint öz-denetimli eğitimin üç adımı](gorsel/k1-sek-01.png)

*Şekil 1. Öz-denetimli eğitimin üç adımı (SP Şekil 2). (a) MagicPoint, köşesi bilinen sentetik şekillerde eğitilir. (b) MagicPoint, homografik uyarlamayla etiketsiz gerçek görüntülere sözde etiket üretir. (c) Bu etiketlerle dedektör ve tanımlayıcı birlikte eğitilir. Turuncu ok: eğitilen model yeni temel dedektör olur; makale (b)'yi iki kez yapar (SP §6).*

İkinci sezgi mimariyle ilgilidir. Klasik hat iki ayrı iş yapar: nokta bul, sonra tanımla. SuperPoint tek bir ağdır. Ortak bir kodlayıcı görüntüyü 8 kat küçültür. Ondan sonra iki başlık ayrılır: biri "burada nokta var mı" sorar, öteki "bu nokta neye benziyor" sorar. Parametrelerin çoğu paylaşılır.

![SuperPoint mimarisi: ortak kodlayıcı, dedektör başlığı ve tanımlayıcı başlığı](gorsel/k1-sek-02.png)

*Şekil 2. SuperPoint mimarisi (SP §3, Şekil 3; katman sayıları SP §6). Kodlayıcı 8×8 piksellik "hücreler" üretir. Dedektör başlığı her hücrede 65 sınıflı bir dağılım verir; öğrenilmeyen bir yeniden düzenleme (derinlikten uzaya) tam çözünürlüğe döner. Tanımlayıcı başlığı hücre başına 256 boyutlu vektör verir; öğrenilmeyen iki kübik ara değer ve L2 normalleştirme tam çözünürlüğe taşır.*

Üçüncü sezgi dedektör çıktısıyla ilgilidir. Ağ her piksel için ayrı bir "nokta mı" kararı vermez. Her 8×8 hücre için tek bir soru sorar: "Bu hücrenin 64 pikselinden hangisi nokta? Ya da hiçbiri mi?" Bu 65 seçenekli bir sınıflamadır. 65. seçenek "nokta yok" kutusudur (dustbin). Softmax hücre içindeki 64 konumu yarıştırır. Eğitim etiketinde hücre başına en çok bir nokta vardır. Çıkarımda ise NMS ve eşik hücre sınırına bakmaz. Bu yüzden bir hücreden birden çok nokta çıkabilir.

### Matematik: adım adım

Gösterim. Görüntü `I ∈ R^(H×W)`, gri ve [0, 1] aralığında. Hücre boyu 8; `H_c = H/8`, `W_c = W/8`. Hücre indisi (*h*, *w*), hücre içi konum (*r*, *c*), *r*, *c* ∈ {0, …, 7}. Kanal indisi kodda 0'dan, makalede 1'den başlar; metinde kodun kuralını kullanırız: kanal *k* = 8*r* + *c* ∈ {0, …, 63}, "nokta yok" kanalı 64. Doğal logaritma ln. Kaynak kısaltmaları: SP (DeTone, Malisiewicz, Rabinovich 2017, arXiv v4), SZ (Szeliski 2010 taslağı), OCV (OpenCV belgesi).

#### 1. Hatırlatma: çok kanallı öğrenilebilir evrişim

Ders 4.2, Konu 1'de bir gri görüntüyü sabit bir *k*×*k* çekirdekle süzdük: `g(i, j) = Σ_(u,v) h(u, v) f(i + u, j + v)` (çapraz korelasyon; derin öğrenmede "evrişim (convolution)" adı bu işlem için kullanılır). Evrişim katmanı bunu iki yönde genişletir. (1) Girdi *C*ᵢₙ kanallıdır; çıktı kanalı bütün girdi kanallarının toplamıdır. (2) *C*ₒᵤₜ ayrı çekirdek vardır ve çekirdek değerleri elle seçilmez, kayıptan geri yayılımla öğrenilir:

![Formül: y[o, i, j] = b_o + \sum_{c=0}^{C_{in}-1}\;\sum_{u,v} W[o, c, u, v]\; x[c,\, i + u,\, j + v].](gorsel/k1-form-01.png)

Ağırlık tensörünün şekli (*C*ₒᵤₜ, *C*ᵢₙ, *k*, *k*), parametre sayısı *C*ₒᵤₜ*C*ᵢₙ*k*² + *C*ₒᵤₜ. Ders 4.2, Konu 1'deki Sobel filtresi *C*ᵢₙ = *C*ₒᵤₜ = 1, *k* = 3 ve sabit ağırlıklı özel durumdur. Dolgu, adım, alıcı alan ve geri geçiş ayrıntısı [Aşama 5, Ders 0001](../../asama-5/lessons/0001-evrisim-dolgu-adim-genisletme.html)'dedir; bu derste yalnız bu formülü ve parametre sayısını kullanırız.

#### 2. Soru: insan etiketi olmadan ilgi noktası

SP §1'in sorusu şudur. Bir tam evrişimli ağ ilgi noktası bulmayı öğrensin. Denetimli öğrenme etiket ister. İnsan vücudu noktalarında ("sol bilek") büyük etiketli veri vardır. İlgi noktasında yoktur, çünkü kavram anlamsal olarak tanımsızdır (SP §1: "semantically ill-defined"). Makalenin cevabı öz-eğitimdir (self-training): etiketleri dedektörün kendisi üretir. Üç parça gerekir:

1. Etiketi kesin bilinen bir başlangıç verisi: sentetik şekiller (4. bölüm, MagicPoint).
2. Gerçek görüntüye etiket taşıyan bir işlem: homografik uyarlama (7. bölüm).
3. Nokta ve tanımlayıcıyı birlikte öğreten bir kayıp: çapraz entropi + hinge (8-9. bölüm).

"Öz-denetim" burada şu demektir: denetim sinyali insan değil, verinin kendi yapısıdır. Yapı, homografinin geometrisidir: aynı düzlemin iki görüntüsü arasındaki nokta eşlemesi bilinir (Ders 4.3).

#### 3. Ortak kodlayıcı: katmanlar, parametre sayısı, alıcı alan

**Katmanlar** (SP §3.1, §6). VGG tarzı 8 evrişim, hepsi 3×3, dolgu 1, adım 1; kanal sayıları 64-64-64-64-128-128-128-128. Her iki evrişimden sonra 2×2 maksimum havuzlama (ilk üç çiftten sonra; toplam 3). Her evrişimden sonra ReLU. Her havuzlama boyutu yarıya indirir; üç havuzlama 2³ = 8 kat indirir. Bu yüzden `H_c = H/8`, `W_c = W/8` ve çıktı `B ∈ R^(H_c×W_c×128)`'dir.

**Parametre sayımı.** 1. bölümün formülüyle (*k* = 3):

![Tablo](gorsel/k1-tab-01.png)

Kodlayıcı: 640 + 3·36 928 + 73 856 + 3·147 584 = 628 032. Dedektör başlığı: 295 168 + 16 705 = 311 873. Tanımlayıcı başlığı: 295 168 + 65 792 = 360 960. Toplam: 1 300 865. Kod bu sayıyı katman katman doğrular. Parametrelerin %48'i paylaşılan kodlayıcıdadır.

**Dikkat: makale ve yayımlanan ağırlıklar.** SP §6 "her evrişimden sonra ReLU ve BatchNorm" der. Yayımlanan `superpoint_v1.pth` ağırlıklarında BatchNorm katmanı yoktur; evrişimlerin sapması vardır (kod: BatchNorm sayısı 0). Bu derste ağırlıkları `lightglue` paketinin SuperPoint sınıfıyla kullanırız; mimari bu sınıfa göre sayıldı.

**Alıcı alan.** Bir çıktı hücresinin gördüğü girdi bölgesi. Katman *l*'nin çekirdeği *k*ₗ, adımı *s*ₗ olsun. Ardışık iki çıktı pikselinin girdideki uzaklığı *j*ₗ = *j*ₗ₋₁*s*ₗ (*j*₀ = 1); alıcı alan *r*ₗ = *r*ₗ₋₁ + (*k*ₗ − 1)*j*ₗ₋₁ (*r*₀ = 1). Her adımı yaz:

![Türetme kartı: 3. Ortak kodlayıcı: katmanlar, parametre sayısı, alıcı alan](gorsel/k1-tur-01.png)

*Türetme kartı: Ortak kodlayıcı: katmanlar, parametre sayısı, alıcı alan (adımlar numaralı).*

Her logit 84×84 piksellik bir pencereye bakar. SP Ek B (Şekil 13), MagicPoint'in 71 piksellik karenin merkezini bulabildiğini ve alıcı alanın "en az 71 piksel" olduğunu söyler; 84 bu alt sınırla uyumludur. Hücre 8 pikseldir, ama karar 84 piksellik bağlamla verilir.

> **Sonuç: kodlayıcı.** 8 evrişim + 3 havuzlama: *H*×*W* → *H*/8×*W*/8×128. Toplam 1 300 865 parametre, kodlayıcıda 628 032. Alıcı alan 84 piksel. *H* ve *W* 8'in katı olmalı.

#### 4. Dedektör başlığı: 65 kanal, softmax, derinlikten uzaya

**Çıktı** (SP §3.2). Başlık 3×3 evrişim (256), ReLU ve 1×1 evrişim (65) uygular: `X ∈ R^(H_c×W_c×65)`. `x_hw ∈ R^65` bir hücrenin logit vektörüdür.

**Adım 1: kanal yönünde softmax.** Her hücrede ayrı ayrı:

![Formül: P_{hwk} = \frac{\exp(x_{hwk})}{\sum_{k'=0}^{64}\exp(x_{hwk'})}, \qquad \sum_{k=0}^{64}P_{hwk} = 1.](gorsel/k1-form-02.png)

Payda 65 kanalın hepsini içerir. Bu yüzden 64 konum ve "nokta yok" birbiriyle yarışır. Hücrede belirgin bir nokta yoksa olasılık kütlesi 64. kanala gider ve 64 konumun hepsi küçük kalır.

**Adım 2: "nokta yok" kanalını at.** `P_(hw,0:64)` kalır. Bu 64 sayının toplamı `1 − P_(hw,64) ≤ 1`'dir. Kanal softmax'tan *sonra* atılır; önce atılsaydı 64 konum zorla 1'e toplanırdı ve boş hücrede bile bir piksel yüksek skor alırdı.

**Adım 3: derinlikten uzaya (depth-to-space).** 64 kanal, hücrenin 8×8 pikseline geri dizilir (SP §3.2, dipnot 1; PyTorch'ta `pixel_shuffle`):

![Formül: \mathcal{H}(8h + r,\; 8w + c) = P_{h,\,w,\,8r + c}, \qquad r, c \in \{0, \dots, 7\}.](gorsel/k1-form-03.png)

Bu eşleme birebirdir: her (*y*, *x*) pikseli için *h* = ⌊*y*/8⌋, *r* = *y* mod 8, *w* = ⌊*x*/8⌋, *c* = *x* mod 8 tektir (bölme ve kalan teoremi). Yani işlem yalnız bir yer değiştirmedir: parametresi yoktur, hesap maliyeti yoktur ve bilgi kaybetmez. SP §3.2, bu seçimin gerekçesini verir: öğrenilen yukarı örnekleme katmanları (ters evrişim) hesap ekler ve dama tahtası artefaktı (checkerboard) üretebilir.

**Tensör işlemi olarak.** NumPy'da `(H_c, W_c, 64)` dizisini `(H_c, W_c, 8, 8)`'e yeniden biçimle; eksen sırasını (*h*, *w*, *r*, *c*) → (*h*, *r*, *w*, *c*) yap; `(8H_c, 8W_c)`'ye biçimle. Satır indisi 8*h* + *r*, sütun indisi 8*w* + *c* olur; formülün aynısıdır. Kod, NumPy sürümünü `pixel_shuffle` ve `lightglue`'nun `permute/reshape` sırasıyla karşılaştırır; fark 0.

![Küçük örnekte derinlikten uzaya: beş kanallı hücre iki çarpı iki piksele dönüşür](gorsel/k1-sek-03.png)

*Şekil 3. Elle örneğin derinlikten uzaya adımı. Hücre 2×2 piksel olduğundan 4 konum + "nokta yok" = 5 kanal vardır. Softmax beş kanal üstünde alınır; "yok" kanalı (turuncu) atılır; kalan dört olasılık k = 2r + c kuralıyla 2×2 bloğa dizilir. Gerçek ağda aynı işlem 65 kanal ve 8×8 blokla yapılır.*

**Neden hücre sınıflaması?** Pikselden piksele ikili sınıflama (*H*×*W* ayrı sigmoid) yerine hücre başına softmax iki şey kazandırır. (1) Hücre içindeki 64 konum yarışır: bir konumun olasılığı artarsa ötekilerinki düşer. Bu, eğitim etiketindeki "hücre başına en çok bir nokta" kuralına uyar. Çıkarımda ise piksel düzeyindeki NMS (*r* = 4) ve eşik hücre sınırını tanımaz; bir hücreden birden çok nokta çıkabilir. (2) Konum bilgisi kanaldadır; kodlayıcı 8 kat küçültse de alt-hücre konumu (64 seçenek) kaybolmaz. Bedeli: aynı hücreye düşen iki gerçek nokta temsil edilemez. SP dipnot 2: eğitimde bu durumda biri rastgele seçilir.

> **Sonuç: dedektör başlığı.** `X ∈ R^(H_c×W_c×65)` → kanal softmax'ı (65 kanal) → 64. kanalı at → `ℋ(8h + r, 8w + c) = P_(h,w,8r+c)`. Parametresiz, kayıpsız yeniden dizme.

#### 5. Tanımlayıcı başlığı: 256 boyut, iki kübik ara değer, L2

**Çıktı** (SP §3.3). 3×3 evrişim (256), ReLU, 1×1 evrişim (256): `D ∈ R^(H_c×W_c×256)`. Hücre başına bir tanımlayıcı vardır: yarı yoğun (semi-dense) ızgara, 8 pikselde bir. SP §3.3: yoğun yerine yarı yoğun öğrenmek eğitim belleğini azaltır. Boyut *D* = 256 (SP §6).

**Pikselden hücre koordinatına.** Bir hücrenin merkezi, piksel merkezli koordinatta 8*w* + 3,5'tedir (pikseller 8*w*, …, 8*w* + 7; ortası 8*w* + 3,5). Bu yüzden *x* pikselinin sürekli hücre koordinatı

![Formül: u = \frac{x - 3{,}5}{8}, \qquad v = \frac{y - 3{,}5}{8}.](gorsel/k1-form-04.png)

**İki kübik ara değer** (bicubic). SZ §3.5.1, (3.79) (s. 146), parametresi *a* olan kübik çekirdek:

![Formül: h(x) = \begin{cases} 1 - (a + 3)x^2 + (a + 2)|x|^3, & |x| < 1,\\ a(|x| - 1)(|x| - 2)^2, & 1 \le |x| < 2,\\ 0, & \text{aksi hâlde.}\end{cases}](gorsel/k1-form-05.png)

İki boyutta çekirdek ayrılabilir uygulanır: *u* = *i*₀ + *t* (*i*₀ = ⌊*u*⌋, *t* ∈ [0, 1)) ve *v* = *j*₀ + *s*′ için

![Formül: \tilde d(u, v) = \sum_{m=-1}^{2}\sum_{n=-1}^{2} h(s' - m)\, h(t - n)\; d_{j_0 + m,\; i_0 + n}.](gorsel/k1-form-06.png)

Her eksende 4 komşu, toplam 16 hücre. Bir eksendeki dört ağırlık: *w*₋₁ = *h*(1 + *t*), *w*₀ = *h*(*t*), *w*₁ = *h*(1 − *t*), *w*₂ = *h*(2 − *t*).

**Önerme 1: ağırlıkların toplamı her *a* için 1'dir.** İspat. *t* ∈ [0, 1), *s* = 1 − *t*.

![Türetme kartı: 5. Tanımlayıcı başlığı: 256 boyut, iki kübik ara değer, L2](gorsel/k1-tur-02.png)

*Türetme kartı: Tanımlayıcı başlığı: 256 boyut, iki kübik ara değer, L2 (adımlar numaralı).*

Sonuç: sabit bir tanımlayıcı alanı sabit kalır.

**Önerme 2: doğrusal bir rampayı yalnız *a* = −1/2 tam üretir.** Değerler *d*ₙ = *n* olsun (komşu indisleri −1, 0, 1, 2). Tam ara değer *t* olmalıdır. İspat.

![Türetme kartı: 5. Tanımlayıcı başlığı: 256 boyut, iki kübik ara değer, L2](gorsel/k1-tur-03.png)

*Türetme kartı: Tanımlayıcı başlığı: 256 boyut, iki kübik ara değer, L2 (adımlar numaralı).*

SZ §3.5.1 aynı sonucu söyler: *a* = −0,5 doğrusal ve ikinci derece fonksiyonları tam ara değerler. PyTorch'un `grid_sample(mode="bicubic")` işlevi *a* = −0,75 kullanır. *t* = 0,25'te hata (2·(−0,75) + 1)·0,75·0,25·(1 − 1,5) = 0,046875 hücredir (elle örnek 1e: rampa 1,25 yerine 1,296875). Makale *a*'yı belirtmez.

**L2 normalleştirme.** Ara değerden sonra *d̂* = *d̃*/‖*d̃*‖₂. İki sonucu var:

- *d̂*ᵀ*d̂*′ = cos ∠(*d̃*, *d̃*′) ∈ [−1, 1]. Hinge kaybının sınırları (*m*ₚ = 1, *m*ₙ = 0,2) bu ölçekte anlamlıdır.
- ‖*d̂* − *d̂*′‖² = ‖*d̂*‖² + ‖*d̂*′‖² − 2*d̂*ᵀ*d̂*′ = 2 − 2*d̂*ᵀ*d̂*′. L2 uzaklığına göre en yakın komşu, en büyük iç çarpıma göre en yakın komşuyla aynıdır. Konu 2'de eşleyici iç çarpımı kullanır.

**Rastgele birim vektörlerin iç çarpımı.** *d̂*′ `R^256`'da birim küre üstünde düzgün dağılsın. Simetriden `E[d̂′] = 0` ve `E[d̂′ d̂′ᵀ] = I_256/256` (köşegen elemanlar eşit ve toplamları `E‖d̂′‖² = 1`). Sabit *d̂* için `E[d̂ᵀ d̂′] = 0`, Var[*d̂*ᵀ*d̂*′] = *d̂*ᵀ(*I*₂₅₆/256)*d̂* = 1/256; standart sapma 1/16 = 0,0625. İlişkisiz iki tanımlayıcının iç çarpımı genellikle ±0,19 (üç standart sapma) içindedir. Negatif sınır *m*ₙ = 0,2 bu bandın hemen üstündedir: kayıp, ilişkisiz tanımlayıcıları "rastgele kadar dik" olmaya iter, −1'e değil.

**Dikkat: makale ve uygulama farkı.** SP §3.3 "iki kübik ara değer, sonra L2" der. `lightglue` paketindeki SuperPoint (Magic Leap'in yayımladığı koddan uyarlanmış) yarı yoğun *D*'yi önce L2 normalleştirir, sonra `grid_sample(mode="bilinear")` ile iki doğrusal örnekler, sonra yeniden normalleştirir. Koordinat eşlemesi de hücre merkezine çok yakın ama birebir aynı değildir. Kod, iki kübik sürümle paketin tanımlayıcısını kosinüsle karşılaştırır.

> **Sonuç: tanımlayıcı.** `D ∈ R^(H_c×W_c×256)`, hücre merkezi 8*w* + 3,5. Noktada 16 komşudan iki kübik ara değer (ağırlıklar toplamı 1; *a* = −0,5 rampayı tam üretir), sonra L2. ‖*d̂* − *d̂*′‖² = 2 − 2*d̂*ᵀ*d̂*′.

#### 6. MagicPoint: sentetik ön eğitim

**Veri: Synthetic Shapes** (SP §4.1, Ek B, Şekil 9). Dörtgen, üçgen, doğru, küp, dama tahtası, yıldız ve elips çizilir. Etiket belirsizliği yoktur: ilgi noktaları Y, L ve T kavşakları, küçük elipslerin merkezleri ve doğru parçalarının uçlarıdır. Bazı görüntülerde hiç köşe yoktur (elips, rastgele gürültü); bunlar negatif örnektir. Her görüntüye rastgele homografi uygulanır. Veri eğitim sırasında üretilir; ağ hiçbir örneği iki kez görmez.

**Model: MagicPoint** (SP §4.2). SuperPoint'in yalnız dedektör yolu (kodlayıcı + dedektör başlığı); kayıp yalnız *L*ₚ (8. bölüm). 200 000 yineleme eğitilir (SP §6).

**Sonuç** (SP Tablo 2). Synthetic Shapes'in 1000 test görüntüsünde ortalama kesinlik (mAP):

![Tablo](gorsel/k1-tab-02.png)

Klasik dedektörler gürültüde çöker; en zoru benek (speckle) gürültüsüdür (SP Ek B, Şekil 12). **Zayıf yön** (SP §4.2, §5 başı): gerçek görüntüde MagicPoint birçok olası noktayı kaçırır; bakış açısı değişiminde tekrarlanabilirliği klasik dedektörlerin altındadır (SP Tablo 3: bakış açısı, NMS = 4: MagicPoint 0,322, Harris 0,556). Sentetikten gerçeğe alan farkı (domain gap) kapanmamıştır. Homografik uyarlama bu farkı kapatmak için tasarlandı.

MagicPoint ağırlıkları yayımlanmadı. Bu derste homografik uyarlamayı iki temel dedektörle deneriz: SuperPoint'in kendisi ve Harris.

#### 7. Homografik uyarlama

**Neden homografi?** (SP §5.1). Homografi üç durumda tam ya da tama yakın görüntü-görüntü dönüşümüdür: kamera merkezi etrafında saf dönme, uzak sahne ve düzlem sahne (Ders 4.3). 3B bilgi gerektirmez; rastgele örneklenip her görüntüye iki doğrusal ara değerle uygulanabilir.

**Gösterim.** `f_θ (·)` temel dedektör, `x = f_θ (I)` bulduğu noktalar (SP (7)). *H*(*I*), *I*'nın *H* ile çarpıtılmış hâli: *I*'daki **x** pikseli *H*(*I*)'da *H***x**'e düşer, yani *H*(*I*)(*H***x**) = *I*(**x**). *H***x**, noktalara homografi uygulamaktır (homojen koordinat ve son bileşene bölme; SP dipnot 3).

**Kovaryans** (SP (8)). İdeal bir dedektör sahneyle birlikte hareket eder: görüntü *H* ile çarpılırsa noktalar da *H* ile çarpılır.

![Formül: H\mathbf x = f_\theta(H(I)) \quad\text{her } H \text{ için.}](gorsel/k1-form-07.png)

**Türetme** (SP (9)). İki tarafı soldan *H*⁻¹ ile çarp. Homografiler bir gruptur (Ders 4.3, 4.1. bölüm): *H*⁻¹*H* = *I*₃ (birim matris) ve *H*⁻¹ de homografidir.

![Formül: \mathbf x = H^{-1} f_\theta(H(I)).](gorsel/k1-form-08.png)

Kovaryant bir dedektörde sağ taraf *H*'den bağımsızdır. Gerçek dedektör kovaryant değildir; farklı *H* farklı **x** verir. **Fikir** (SP (10)): *H*'den bağımsız olması gereken bu büyüklüğün çok sayıda rastgele *H* üstünden deneysel ortalamasını al:

![Formül: \hat F(I; f_\theta) = \frac{1}{N_h}\sum_{i=1}^{N_h} H_i^{-1}\, f_\theta\big(H_i(I)\big).](gorsel/k1-form-09.png)

Burada `f_θ` nokta kümesi değil, yoğun ısı haritası olarak okunur; *H*ᵢ⁻¹ haritayı geri çarpıtır. Geri çarpıtmayı yazalım. `m_i = f_θ (H_i (I))`, çarpılmış görüntüdeki ısı haritasıdır. Orijinal **x** pikselinin skoru, *H*ᵢ(*I*)'da **x**'in düştüğü yerdeki skordur: *m̃*ᵢ(**x**) = *m*ᵢ(*H*ᵢ**x**). `warpPerspective(src, M)` dst(**x**) = src(*M*⁻¹**x**) hesaplar (Ders 4.3. bölüm). *M*⁻¹ = *H*ᵢ istiyoruz, yani *M* = *H*ᵢ⁻¹: `warpPerspective(m_i, inv(H_i))`.

**Geçerli piksel sayımı** (uygulama ayrıntısı). Rastgele *H*ᵢ, orijinal görüntünün yalnız bir yamasını görür. Yamanın dışındaki pikseller o çarpıtmada hiç gözlenmez. Eşitlik (10) bütün pikselleri *N*ₕ'ye böler; bu, kenara yakın pikselleri sistematik olarak küçültür. Kodumuz her pikseli, onu gören çarpıtma sayısına böler: *F̂*(**x**) = Σᵢ *m̃*ᵢ(**x**) *v*ᵢ(**x**)/max(1, Σᵢ *v*ᵢ(**x**)); *v*ᵢ, *H*ᵢ⁻¹ ile geri çarpıtılmış "geçerli" maskesidir. Makale bu ayrıntıyı yazmaz; bu bir uygulama seçimidir.

![Homografik uyarlama: çarpıt, dedektörü uygula, geri çarpıt, ortala](gorsel/k1-sek-04.png)

*Şekil 4. Homografik uyarlama (SP Şekil 5, (10)). Görüntü N rastgele homografiyle çarpıtılır; ilki birim matristir. Temel dedektör her kopyada ısı haritası üretir; her harita kendi H⁻¹'iyle orijinal koordinata geri çarpıtılır (warpPerspective(m, inv(H))); haritalar ortalanır; NMS ve eşik sözde etiketi verir.*

**Homografi seçimi** (SP §5.2, Şekil 6). Her 3×3 matris uygun değildir; gerçekçi kamera dönüşümleri istenir. Makale homografiyi basit parçaların bileşkesi olarak kurar: kök merkez kırpma, öteleme, ölçek, düzlem içi dönme, simetrik perspektif bozulma. Her parametre, önceden belirlenmiş aralıkta kesik normal dağılımdan (truncated normal) çekilir. Merkez kırpma kenar artefaktını azaltır. Bizim sürümümüz (kodda `rastgele_homografi`):

![Türetme kartı: 7. Homografik uyarlama](gorsel/k1-tur-04.png)

*Türetme kartı: Homografik uyarlama (adımlar numaralı).*

Kesik normal, rastgele normal sayıyı [*μ* − sınır, *μ* + sınır] içine düşene kadar yeniden çekerek elde edilir (ret örneklemesi).

***N*ₕ seçimi** (SP §5.2, Ek C). İlk homografi birim matristir; *N*ₕ = 1 uyarlama yapmamaktır. MS-COCO'nun ayrılmış görüntülerinde: uyarlamasız tekrarlanabilirlik 0,67; *N*ₕ = 100 ile %21, *N*ₕ = 1000 ile %22 artış. 100'ün üstünde kazanç küçüktür; makale *N*ₕ = 100 kullanır.

**Ölçek içi ve ölçekler arası birleştirme** (SP Ek C). Aynı ölçekte dönme ve öteleme bir noktayı yok etmemelidir; bu yüzden ölçek içinde *ortalama* (kümeler kesişimine benzer). Ölçekler arasında ise bazı noktalar kaba ölçekte görünmez; ölçekler arası birleştirme *en büyük* değere (birleşime) benzemelidir. Ortalama bir çok ölçekli güven ölçüsü olarak da kullanılabilir. Makalenin bulgusu: tekrarlanabilirliği en çok ölçek içi birleştirme artırır (SP Şekil 14).

**Yinelemeli uyarlama** (SP §5.3, §6). Uyarlanmış etiketlerle eğitilen dedektör, bir sonraki turun temel dedektörü olur. Makale MagicPoint'ten başlar, MS-COCO 2014 eğitim kümesinin 80 000 görüntüsünü 240×320 gri boyutta *N*ₕ = 100 ile etiketler ve bunu iki kez yapar.

> **Sonuç: homografik uyarlama.** Kovaryans `Hx = f_θ (H(I))` → `x = H^(−1) f_θ (H(I))` → ortalama (10). Isı haritası `warpPerspective(m, inv(H))` ile geri çarpıtılır. *H*₁ = *I*₃ (birim matris), *N*ₕ = 100; ölçek içinde ortalama, ölçekler arasında en büyük.

#### 8. Kayıp: dedektör çapraz entropisi

**Toplam kayıp** (SP (1)). Eğitim örneği bir görüntü çiftidir: *I* ve *H*(*I*), rastgele bir *H* ile. İkisinin sözde etiketleri *Y*, *Y*′ ve hücre eşleşmesi *S* bilinir:

![Formül: L(X, X', D, D'; Y, Y', S) = L_p(X, Y) + L_p(X', Y') + \lambda\, L_d(D, D', S).](gorsel/k1-form-10.png)

**Etiket.** `Y ∈ {0, …, 64}^(H_c×W_c)`. Hücrede sözde nokta (*x*, *y*) varsa *y**hw* = 8(*y* mod 8) + (*x* mod 8); yoksa 64. Aynı hücreye iki nokta düşerse biri rastgele seçilir (SP dipnot 2). İkinci görüntünün etiketi *Y*′, noktaların *H* ile taşınmasıyla kurulur.

**Hücre kaybı** (SP (2)-(3)). Makale log yazar; doğal logaritmadır:

![Formül: L_p(X, Y) = \frac{1}{H_cW_c}\sum_{h=1}^{H_c}\sum_{w=1}^{W_c} l_p(x_{hw}; y_{hw}), \qquad l_p(x_{hw}; y) = -\ln\frac{\exp(x_{hwy})}{\sum_{k=0}^{64}\exp(x_{hwk})}.](gorsel/k1-form-11.png)

Bu, 65 sınıflı softmax çapraz entropisidir ([Aşama 3, Ders 0003](../../asama-3/lessons/0003-kayip-fonksiyonlari.html)). Logite göre gradyanı `∂l_p/∂x_hwk = P_hwk − [k = y]`'dir (Aşama 3, Ders 0007). Bu gradyan, doğru kanalın olasılığını yükseltir, ötekileri düşürür. Boş hücrelerde doğru kanal 64'tür: ağ, nokta olmayan yerde "yok" demeyi de öğrenir. Ortalama `H_c W_c` hücre üstündedir; bir görüntü `H_c W_c` ayrı sınıflama örneğidir (240×320'de 1200).

**Dengesizlik.** 300 noktalı bir etikette en çok 300 hücre doludur; 1200 hücrenin en az 900'ü "yok" sınıfındadır. Makale *L*ₚ'ye ağırlık koymaz; 65 sınıflı softmax, konum sınıflarını kendi aralarında da yarıştırır.

> **Sonuç: Lₚ.** Hücre başına 65 sınıflı çapraz entropi; etiket = hücre içi konum ya da 64; ortalama `H_c W_c` hücre üstünde. Gradyan *P* − tekil kodlama.

#### 9. Kayıp: hücre eşleşmesi *S* ve hinge tanımlayıcı kaybı

**Eşleşme** (SP (4)). `p_hw`, (*h*, *w*) hücresinin merkez pikseli; `Ĥp_hw`, `p_hw`'nin *H* ile çarpılıp son bileşene bölünmüş hâli:

![Formül: s_{hwh'w'} = \begin{cases} 1, & \|\widehat{Hp_{hw}} - p_{h'w'}\| \le 8,\\ 0, & \text{aksi hâlde.}\end{cases}](gorsel/k1-form-12.png)

Eşik 8 piksel, hücre aralığına eşittir. Taşınan bir merkez, ikinci görüntüdeki birden çok hücre merkezine 8 pikselden yakın olabilir: kare ızgarada, ızgara içine düşen bir noktanın 8 yarıçaplı dairesinde 1 ile 5 merkez bulunur. En az 1: en yakın merkez en çok 4√2 ≈ 5,66 piksel uzaktadır. En çok 5: nokta tam bir merkeze düşerse kendisi ve tam 8 piksel uzaktaki dört komşusu (elle örnek 1c: 1, 2 ya da 3). Bu yüzden *S* bir permütasyon değildir; "yakın komşuluk" maskesidir.

**Kayıp** (SP (5)-(6)). Bütün hücre çiftleri üstünde:

![Formül: L_d(D, D', S) = \frac{1}{(H_cW_c)^2}\sum_{h,w}\sum_{h',w'} l_d(d_{hw}, d'_{h'w'}; s_{hwh'w'}),](gorsel/k1-form-13.png)

![Formül: l_d(d, d'; s) = \lambda_d\, s\,\max(0,\; m_p - d^\top d') + (1 - s)\max(0,\; d^\top d' - m_n).](gorsel/k1-form-14.png)

Değerler (SP §6): `λ_d = 250`, *m*ₚ = 1, *m*ₙ = 0,2, *λ* = 0,0001. Terimleri tek tek oku:

![Türetme kartı: 9. Kayıp: hücre eşleşmesi S ve hinge tanımlayıcı kaybı](gorsel/k1-tur-05.png)

*Türetme kartı: Kayıp: hücre eşleşmesi S ve hinge tanımlayıcı kaybı (adımlar numaralı).*

**Maliyet.** *S* ve *D*ᵀ*D*′ matrisleri `(H_c W_c)^2` elemanlıdır: 1200 hücrede 1 440 000. Tanımlayıcının yarı yoğun öğrenilmesinin bir nedeni budur; tam çözünürlükte (*HW*)² ≈ 5,9×10⁹ olurdu.

> **Sonuç: L\_d.** *S*: hücre merkezinin *H* ile taşınmış hâli 8 piksel içindeyse 1. Pozitif: 250 max(0, 1 − *d*ᵀ*d*′); negatif: max(0, *d*ᵀ*d*′ − 0,2); ortalama `(H_c W_c)^2` çift üstünde. Toplam `L = L_p + L_p′ + 10^(−4) L_d`.

**Eğitim ayarı** (SP §6). 240×320 gri COCO; her örnek için rastgele homografi (uyarlamadakinden daha kısıtlı; aşırı düzlem içi dönme yok). PyTorch, mini-batch 32, Adam, öğrenme oranı 0,001, *β* = (0,9; 0,999). Veri artırma: Gauss gürültüsü, hareket bulanıklığı, parlaklık değişimi.

#### 10. NMS ile nokta seçimi

Isı haritası ℋ yoğun bir skordur. Nokta kümesi şu dört adımla çıkar (`lightglue` SuperPoint sınıfı; SP §7.2 farklı NMS yarıçaplarını dener):

![Türetme kartı: 10. NMS ile nokta seçimi](gorsel/k1-tur-06.png)

*Türetme kartı: NMS ile nokta seçimi (adımlar numaralı).*

Büyük *r* noktaları görüntüye yayar. SP §7.2: ORB-SLAM gibi sistemler ızgara başına en az nokta ister (Ders 4.3); geniş NMS buna yardım eder. SZ §4.1.1 (s. 215) aynı amaç için uyarlamalı NMS'i (ANMS) anlatır.

> **Sonuç: NMS.** Maksimum havuzlamayla pencere tepesi + 2 düzeltme turu (açgözlü NMS'e yaklaşım) → kenar 4 piksel → eşik 0,0005 → en iyi *k*.

#### 11. Değerlendirme: tekrarlanabilirlik ve homografi doğruluğu

**Tekrarlanabilirlik** (SP Ek A, (13)-(14)). Görüntü 1'de *N*₁, görüntü 2'de *N*₂ nokta; ikisi de ortak görüş bölgesinde. **x**ᵢ'nin doğruluğu: *H* ile taşınınca öteki kümede *ε* içinde bir nokta var mı?

![Formül: \mathrm{Corr}(\mathbf x_i) = \Big(\min_{j} \|H\mathbf x_i - \hat{\mathbf x}_j\| \le \varepsilon\Big), \qquad \mathrm{Rep} = \frac{1}{N_1 + N_2}\Big(\sum_i\mathrm{Corr}(\mathbf x_i) + \sum_j\mathrm{Corr}(\hat{\mathbf x}_j)\Big).](gorsel/k1-form-15.png)

İkinci toplam aynı ölçütün *H*⁻¹ yönüdür. Makale *ε* = 3, 240×320, 300 nokta kullanır (SP §7.2). Tekrarlanabilirlik yalnız dedektörü ölçer. Uyarı (SP §7.3): ORB en yüksek tekrarlanabilirliği alır, ama noktaları kümelenir ve homografi kestiriminde geride kalır. Yalnız tekrarlanabilirliği en iyilemek daha iyi eşleme demek değildir.

**Homografi doğruluğu** (SP (15)). Görüntü 1'in dört köşesi *c*ⱼ gerçek *H* ve kestirilen *Ĥ* ile taşınır. Ortalama köşe hatası *ε* altındaysa homografi doğrudur:

![Formül: \mathrm{Corr}_H = \frac{1}{N}\sum_{i=1}^{N}\Big[\frac14\sum_{j=1}^{4}\|c'_{ij} - \hat c'_{ij}\| \le \varepsilon\Big].](gorsel/k1-form-16.png)

Makalenin hattı (SP §7.3): 480×640, en çok 1000 nokta, birinci görüntüdeki her noktanın ikinci görüntüdeki en yakın komşusu (oran testi yok), `findHomography` + RANSAC (Ders 4.3).

**Makalenin sonuçları** (HPatches; SP Tablo 3-4):

![Tablo](gorsel/k1-tab-03.png)

SIFT *ε* = 1'de öndedir: alt piksel konumlama yapar (SP §7.3), en düşük konum hatası (MLE 0,833) ondadır. SuperPoint *ε* = 3 ve 5'te öndedir; özellikle ışık değişiminde güçlüdür. Düzlem içi aşırı dönmede başarısızdır (SP Şekil 8, 4. satır): eğitimde aşırı dönme yoktu. Hız (SP §7.1): Titan X'te 480×640 için ileri geçiş 11,15 ms; 1000 noktada tanımlayıcı örneklemesi CPU'da yaklaşık 1,5 ms; toplam yaklaşık 13 ms (70 FPS).

#### 12. Sonraki yöntemler: DISK, ALIKED, XFeat

SuperPoint'ten sonra birçok öğrenilmiş dedektör-tanımlayıcı çıktı. Bu derste üçü adıyla anılır; makaleleri bu dersin kaynakları arasında değildir, ayrıntıları burada anlatılmaz. Üçü de kodda ölçülür.

- **DISK** (2020): nokta seçimini olasılıklı bir karar olarak modelleyip pekiştirmeli öğrenmeyle (policy gradient) eğitilen bir yöntem. `lightglue` paketinde 128 boyutlu tanımlayıcıyla gelir.
- **ALIKED** (2023): seyrek noktalarda deforme edilebilir tanımlayıcı çıkaran hafif bir ağ. `lightglue` paketinde 128 boyutlu tanımlayıcıyla gelir.
- **XFeat** (2024): CPU'da gerçek zaman için tasarlanmış hafif dedektör-tanımlayıcı; 64 boyutlu tanımlayıcı. Resmî depo `verlab/accelerated_features`.

Hepsi aynı soruyu sorar: insan etiketi olmadan tekrarlanabilir ve ayırt edici nokta. SuperPoint'in iki fikri (yarı yoğun tanımlayıcı + homografi ile öz-denetim) sonraki yöntemlerin çoğunda başka biçimlerde yaşar. Konu 2'de LightGlue bu dedektörlerin hepsiyle eşleme yapar.

**Lisans.** SuperPoint ağırlıkları ticari olmayan kullanım lisanslıdır (Magic Leap). Ticari bir üründe kullanmadan önce lisansı oku; gerekirse ALIKED ya da DISK gibi başka bir dedektör seç.

### Elle örnek: küçük bir SuperPoint

Gerçek ağın hücresi 8×8'dir; elle hesap için hücreyi 2×2 alırız. Böylece 4 konum + "nokta yok" = 5 kanal olur. Görüntü 2×4 piksel, iki hücre: A (sol) ve B (sağ). Kod (bölüm 1) her sayıyı doğrular.

#### Adım 1: softmax (bölüm 4)

- A'nın logitleri `x_A = (2, 0, 0, 1, 0)`, son kanal "yok". exp: (7,389056; 1; 1; 2,718282; 1); toplam 13,107338.
- `P_A = (7,389056; 1; 1; 2,718282; 1)/13,107338 = (0,563734; 0,076293; 0,076293; 0,207386; 0,076293)`.
- B'nin logitleri `x_B = (0, 0, 0, 0, 3)`. exp: (1, 1, 1, 1, 20,085537); toplam 24,085537. `P_B = (0,041519×4; 0,833925)`.
- B'de olasılığın %83,4'ü "yok" kanalında. Dört konum toplamı yalnız 0,166.

#### Adım 2: derinlikten uzaya (bölüm 4)

"Yok" kanalını at. Kanal *k* = 2*r* + *c*: *k* = 0 → (0, 0), 1 → (0, 1), 2 → (1, 0), 3 → (1, 1). A sütun 0-1'e, B sütun 2-3'e yerleşir:

![Formül: \mathcal{H} = \begin{pmatrix} 0{,}563734 & 0{,}076293 & 0{,}041519 & 0{,}041519 \\ 0{,}076293 & 0{,}207386 & 0{,}041519 & 0{,}041519 \end{pmatrix}.](gorsel/k1-form-17.png)

Kodun NumPy sürümü ve `pixel_shuffle` aynı matrisi verir (fark 0,0). Eşik 0,1 ile iki piksel kalır: (0, 0) = 0,564 ve (1, 1) = 0,207. *r* = 1 NMS ile yalnız (0, 0) kalır. B'de hiçbir piksel 0,05'i geçmez.

#### Adım 3: çapraz entropi (bölüm 8)

- A'nın etiketi *y* = 0 (nokta sol üst pikselde): *l*ₚ = −ln 0,563734 = 0,573172.
- B'nin etiketi *y* = 4 ("yok"): *l*ₚ = −ln 0,833925 = 0,181612.
- *L*ₚ = (0,573172 + 0,181612)/2 = 0,377392. `F.cross_entropy` aynı sayıyı verir (fark 5,6×10⁻¹⁷).
- Gradyan (A, kanal 0): *P* − 1 = −0,436266; kanal 3: +0,207386. Eğitim A'da kanal 0'ı yükseltir, kanal 3'ü düşürür.

#### Adım 4: eşleşme matrisi *S* (bölüm 9)

Şimdi 8×8 hücreli, 2×2 hücrelik bir ızgara. *H* öteleme (6, −2). Hücre merkezleri *p* = (3,5; 3,5), (11,5; 3,5), (3,5; 11,5), (11,5; 11,5). Taşınmış merkezler *Hp* = (9,5; 1,5), (17,5; 1,5), (9,5; 9,5), (17,5; 9,5).

- Hücre (0,0) → (9,5; 1,5): (3,5; 3,5)'e uzaklık √(36 + 4) = 6,324555 (≤ 8: 1); (11,5; 3,5)'e √(4 + 4) = 2,828427 (1); (3,5; 11,5)'e √(36 + 100) = 11,661904 (0); (11,5; 11,5)'e √(4 + 100) = 10,198039 (0).
- Hücre (1,0) → (9,5; 9,5): uzaklıklar 8,485281 (0), 6,324555 (1), 6,324555 (1), 2,828427 (1). Üç pozitif.
- Hücre (0,1) ve (1,1) birer pozitif alır.

![Formül: S = \begin{pmatrix} 1 & 1 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 1 & 1 & 1 \\ 0 & 0 & 0 & 1 \end{pmatrix}, \qquad \text{satır toplamları } (2, 1, 3, 1).](gorsel/k1-form-18.png)

8 piksellik eşik, bir hücreye birden çok pozitif eş verebilir.

#### Adım 5: hinge kaybı (bölüm 9)

*d* = (0,6; 0,8) (birim). Üç eş:

- *d*′ = (0,8; 0,6), *s* = 1: *d*ᵀ*d*′ = 0,48 + 0,48 = 0,96. `l_d = 250·max(0, 1 − 0,96) = 250·0,04 = 10`.
- *d*′ = (0; 1), *s* = 0: *d*ᵀ*d*′ = 0,8. `l_d = max(0, 0,8 − 0,2) = 0,6`.
- *d*′ = (0,8; − 0,6), *s* = 0: *d*ᵀ*d*′ = 0,48 − 0,48 = 0. `l_d = max(0, 0 − 0,2) = 0`. Dik vektör cezasızdır.

Kosinüsü 0,96 olan iyi bir pozitif eş bile, 0,8 kosinüslü kötü bir negatif eşten 16,7 kat büyük ceza alır: `λ_d = 250`'nin etkisi.

#### Adım 6: iki kübik örnekleme ve L2 (bölüm 5)

4×4 hücrelik, 2 kanallı bir tanımlayıcı haritası: kanal 0 *d*₀[*j*, *i*] = *i* (yatay rampa), kanal 1 *d*₁[*j*, *i*] = *j* (dikey rampa). Nokta hücre koordinatında (*u*, *v*) = (1,25; 1,5).

- Yatay: *i*₀ = 1, *t* = 0,25. Komşular *i* = 0, 1, 2, 3; uzaklıklar 1,25; 0,25; 0,75; 1,75.
- *a* = −0,75: *h*(1,25) = −0,75·0,25·0,75² = −0,105469; *h*(0,25) = 1 − 2,25·0,0625 + 1,25·0,015625 = 0,878906; *h*(0,75) = 1 − 2,25·0,5625 + 1,25·0,421875 = 0,261719; *h*(1,75) = −0,75·0,75·0,25² = −0,035156. Toplam 1 (Önerme 1).
- *a* = −0,5: (−0,070312; 0,867188; 0,226562; − 0,023438); toplam 1.
- Rampa (0, 1, 2, 3): *a* = −0,5 ile 0,867188 + 2·0,226562 − 3·0,023438 = 1,25 (tam). *a* = −0,75 ile 0,878906 + 0,523438 − 0,105469 = 1,296875 (hata 0,046875, Önerme 2).
- Dikey: *t* = 0,5, *a* = −0,75: *h*(1,5) = −0,75·0,5·0,25 = −0,09375, *h*(0,5) = 1 − 2,25·0,25 + 1,25·0,125 = 0,59375. Ağırlıklar (−0,09375; 0,59375; 0,59375; − 0,09375). Rampa: 0,59375 + 1,1875 − 0,28125 = 1,5 (tam; *t* = 1/2).
- Örneklenen vektör (1,296875; 1,5). Norm √(1,681885 + 2,25) = 1,982898. Birim: (0,654030; 0,756469).
- `grid_sample(mode="bicubic", align_corners=True)` aynı vektörü verir (fark 0,0): PyTorch *a* = −0,75 kullanır.

#### Adım 7: NMS (bölüm 10)

5×5 skor, *r* = 1:

![Formül: \begin{pmatrix} 0{,}1 & 0{,}2 & 0{,}1 & 0 & 0 \\ 0{,}2 & \mathbf{0{,}9} & 0{,}3 & 0 & 0 \\ 0{,}1 & 0{,}3 & 0{,}8 & 0 & 0{,}4 \\ 0 & 0 & 0 & 0 & \mathbf{0{,}5} \\ 0 & 0 & \mathbf{0{,}6} & 0 & 0 \end{pmatrix}](gorsel/k1-form-19.png)

- 0,9 (1,1): 3×3 penceresinin en büyüğü: kalır.
- 0,8 (2,2): penceresinde 0,9 var: düşer.
- 0,4 (2,4): penceresinde 0,5 var: düşer. 0,5 (3,4): penceresi {0, 0,4, 0, 0,5, 0, 0}: kalır.
- 0,6 (4,2): penceresi sıfır: kalır.
- Sonuç: (1,1) 0,9; (3,4) 0,5; (4,2) 0,6. Kodun NumPy NMS'i ve `lightglue.simple_nms` aynı (fark 0,0).

![Tablo](gorsel/k1-tab-04.png)

### Kod: çıkarım, homografik uyarlama, karşılaştırma ve kayıp

Dosya: `asama-4/kod/0026_superpoint.py`. Ortam: `asama-4/.venv-gpu` (Python 3.12, PyTorch 2.15 + CUDA 13.2, NumPy 2.5.4, SciPy 1.18.1, OpenCV 5.1.0, kornia 0.9.2, `lightglue` resmî depodan); GPU RTX 5070 Ti. Çalıştırma tek GPU süreci kuralıyla:

```
python araclar/gpu_calistir.py asama-4/.venv-gpu/Scripts/python.exe -u asama-4/kod/0026_superpoint.py
```

Tohum 26 (`np.random.default_rng`, `torch.manual_seed`, `cv2.setRNGSeed`). Bu derste kamera karesi yerine OpenCV örnek görüntüsü kullanılır: `vtest.avi` (sabit bir gözetim kamerasının videosu) ve `building.jpg`, `graf1.png`, `box_in_scene.png`, `fruits.jpg`, `messi5.jpg`. Dosya yoksa kod indirme adresini yazdırıp durur. İlk çalıştırmada ağırlıklar iner: SuperPoint (`cvg/LightGlue` GitHub sürümü), DISK (kornia), ALIKED (yazarların GitHub deposu), XFeat (`torch.hub` ile `verlab/accelerated_features`). Model kullanımı [Aşama 3, Ders 0025](../../asama-3/lessons/0025-module-dataloader-egitim-dongusu.html)'teki `nn.Module`, `eval()` ve `torch.inference_mode()` kalıbıdır.

**Yardımcı işlevler.**

- `softmax(x, eksen)`: en büyük değeri çıkararak sayısal taşmayı önler; *e*ˣ⁻ᵐᵃˣ payı ve paydayı aynı oranda küçültür, sonuç değişmez.
- `derinlikten_uzaya(p, s)`: 4. bölümün formülü. `reshape(Hc, Wc, s, s)` kanal *k*'yı (*r*, *c*)'ye böler; `transpose(0, 2, 1, 3)` sırayı (*h*, *r*, *w*, *c*) yapar; son `reshape` satırı 8*h* + *r*, sütunu 8*w* + *c* yapar.
- `uygula(H, p)`: satır vektörlerinde **x**′ ∼ *H***x**; `x @ H.T` ve son bileşene bölme (Ders 4.3).
- `kubik(x, a)`: SZ (3.79) çekirdeği; iki dal ve sıfır dalı.
- `nms_np(s, r)`: `lightglue.simple_nms`'in NumPy karşılığı (10. bölüm). `maximum_filter`, (2*r* + 1)×(2*r* + 1) pencerede en büyüğü verir; skorlar için dolgu −∞, maske için 0'dır (PyTorch `max_pool2d` dolgusu −∞'dur; maske 0/1 olduğundan 0 dolgu aynı sonucu verir). Döngü iki düzeltme turudur.

**Bölüm 1** elle örneğin her adımını yazdırır ve PyTorch karşılıklarıyla (`pixel_shuffle`, `cross_entropy`, `grid_sample`, `simple_nms`) karşılaştırır. `grid_sample`'da `align_corners=True`, normalleştirilmiş −1'i ilk hücrenin, +1'i son hücrenin merkezine koyar; bu yüzden *u* koordinatı `u/(W_c − 1)·2 − 1` olur.

**Bölüm 2** paketteki modelin her `Conv2d` katmanında parametreyi sayar ve 3. bölümün formülüyle karşılaştırır. `kodlayici` ve `basliklar` işlevleri paketin `forward` yöntemindeki katmanları aynı sırayla çağırır; böylece ara tensörler (*B*, *X*, *D*) görülür. `isi_haritasi`: `softmax(X, 1)` (kanal ekseni), `[:, :-1]` ("yok" kanalını at), `pixel_shuffle(…, 8)`. Derinlikten uzaya üç yolla (PyTorch, paketin `permute/reshape` sırası, NumPy) rastgele bir tensörde karşılaştırılır.

**Bölüm 3** `vtest.avi`'nin 100. karesini (576×768, ikisi de 8'in katı) gri ve [0, 1] aralığında verir. Önce paket çıktısı alınır; sonra ısı haritası NumPy'da yeniden kurulur, `nms_np`, 4 piksel kenar ve 0,0005 eşiği uygulanır; iki nokta kümesi karşılaştırılır. Tanımlayıcı için üç örnekleme denenir: makaledeki iki kübik (ham *D* üstünde, sonra L2; hücre merkezi eşlemesi *u* = (*x* − 3,5)/8), aynı eşlemeyle iki doğrusal ve paketin kendi eşlemesiyle iki doğrusal. İki doğrusal sürümler paket gibi önce L2 normalleştirilmiş *D*'yi örnekler. `sure_olc`: ısınma, tekrar, her çağrıdan sonra `torch.cuda.synchronize()` (GPU işi eşzamansızdır; senkronsuz ölçüm yalnız çağrı süresini ölçer) ve medyan.

**Bölüm 4** homografik uyarlamanın küçük sürümüdür (7. bölüm):

- `kesik_normal`: ret örneklemesiyle kesik normal.
- `rastgele_homografi`: 7. bölümün altı adımı. Bir adım yamayı görüntü dışına taşırsa deneme baştan yapılır (en çok 100). `TEST_AYAR` (dönme ±10°, perspektif 0,1, ölçek 0,1) test çiftleri için, `HA_AYAR` (dönme ±25°, perspektif 0,2, ölçek 0,2) uyarlama için. Makale de eğitim çiftlerinde daha kısıtlı homografi kullanır (SP §6).
- `isik_degistir`: ikinci görüntüye kazanç [0,7; 1,3], gama [0,7; 1,5] ve *σ* = 4 Gauss gürültüsü.
- `sp_isi`: temel dedektör olarak SuperPoint'in NMS öncesi ısı haritası; 25'lik gruplarla GPU'da. `harris_isi`: `cornerHarris` (blok 3, Sobel 3, *k* = 0,04; Ders 4.2, Konu 2), negatifler 0, en büyüğe bölünür.
- `homografik_uyarlama`: (10)'un uygulaması. `egik` listesi *H*ᵢ(*I*)'dır; `warpPerspective(m * bir, Hi)` ile *H*ᵢ⁻¹ geri çarpıtması yapılır. `bir` maskesi kenardaki 4 pikseli dışarıda bırakır; geri çarpıtılmış maske `gecerli`, her pikselin kaç çarpıtmada görüldüğünü sayar. `Nh_list`'teki her değer için birikmiş ortalama saklanır; *N*ₕ = 10 sonucu, *N*ₕ = 100'ün ilk 10 homografisidir.
- `nokta_sec`: NMS, kenar, eşik, en iyi *k* (10. bölüm).
- `ortak_bolge`, `tekrarlanabilirlik`: (13)-(14). Her iki yönde yalnız öteki görüntünün içine düşen noktalar sayılır.
- Veri: 5 video karesi + 5 durağan görüntü, 480×640'a kırpılıp küçültülür (`kirp_boyutla`; en-boy oranı korunur). Her birine 4 test homografisi + ışık değişimi: 40 çift. 240×320 sürümü için *H* ölçeklenir: `H_(küçük) = SHS^(−1)`, *S* = diag(0,5; 0,5; 1). Uyarlama deneyi bu çiftlerin 20'sinde, *N*ₕ ∈ {1, 10, 30, 100} ile yapılır.

**Bölüm 5** tekrarlanabilirliği (240×320, 300 nokta, *ε* = 3, NMS 4 ve 8) ölçer. SIFT ve ORB'nin kendi NMS'i farklıdır. SIFT'in bütün adaylarını ve ORB'nin en güçlü 3000 adayını (`nfeatures=3000`) alırız. Onlara `acgozlu_nms` ile kare pencereli açgözlü NMS'i uygularız (en güçlüden başla, Chebyshev uzaklığı ≤ *r* olanları sil). SuperPoint'e paketin NMS'i (`nms_np`, 10. bölüm) uygulanır; bu NMS açgözlü NMS'e yakındır. 5b homografi doğruluğunu (480×640, en çok 1000 nokta) SP §7.3'ün hattıyla ölçer: `BFMatcher.match` (her sorgu için en yakın komşu; ORB'de Hamming, ötekilerde L2), `findHomography(…, RANSAC, 3.0)`, `kose_hatasi` ile (15). DISK ve ALIKED renkli girdi ister; gri görüntü üç kanala kopyalanır. XFeat isteğe bağlıdır; yüklenemezse "çalıştırılmadı" yazılır. Son satır, SuperPoint ve XFeat'i CPU'da sırayla ve aynı görüntüde ölçer.

**Bölüm 6** kayıpları (8-9. bölüm) gerçek bir çiftte hesaplar. Etiket, *N*ₕ = 30'luk homografik uyarlamanın 300 noktasıdır; `etiket` işlevi hücre etiketini kurar ve aynı hücreye düşen fazlalığı sayar (noktalar rastgele sırayla işlenir: dipnot 2). İkinci görüntünün etiketi, noktaların *H* ile taşınmasıdır. *L*ₚ `F.cross_entropy` ile ve NumPy'da log-toplam-üs (log-sum-exp) ile hesaplanır. `L_d` için *S* (4) hücre merkezlerinden, *D* normalleştirilmiş yarı yoğun tanımlayıcıdan kurulur; NumPy ve PyTorch sonuçları karşılaştırılır.

```
"""Ders 0026: SuperPoint — öz-denetimli öznitelik noktası.

Çalıştırma (GPU, tek süreç; kilit ve bellek kapısı):
  python araclar/gpu_calistir.py asama-4/.venv-gpu/Scripts/python.exe asama-4/kod/0026_superpoint.py

Bölümler:
  1. Elle örnek: hücre softmax'ı, derinlikten uzaya, çapraz entropi, eşleşme matrisi S,
     hinge kaybı, iki kübik ağırlıklar, NMS.
  2. Mimari: katman şekilleri ve parametre sayısı.
  3. Önceden eğitilmiş SuperPoint ile çıkarım (vtest.avi karesi), kendi çözümümüzle karşılaştırma, süre.
  4. Homografik uyarlamanın küçük sürümü (NumPy + warpPerspective) ve tekrarlanabilirlik.
  5. SIFT, ORB ve SuperPoint: tekrarlanabilirlik ve homografi doğruluğu (+ DISK, ALIKED, XFeat).
  6. Kayıp: dedektör çapraz entropisi ve tanımlayıcı hinge kaybı gerçek bir çiftte.
"""
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import maximum_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
VERI = KOK / "veri" / "opencv"
CIKTI = KOK / "kod" / "cikti"
CIKTI.mkdir(exist_ok=True)
URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
DOSYALAR = ["vtest.avi", "building.jpg", "graf1.png", "box_in_scene.png", "fruits.jpg", "messi5.jpg"]
for ad in DOSYALAR:
    if not (VERI / ad).exists():
        print(f"eksik: {VERI / ad}\nindir: {URL}{ad}")
        sys.exit(1)

from lightglue import ALIKED, DISK, SuperPoint  # noqa: E402
from lightglue.superpoint import simple_nms  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
np.set_printoptions(precision=6, suppress=True, linewidth=110)
TOHUM = 26
rng = np.random.default_rng(TOHUM)
torch.manual_seed(TOHUM)
cv2.setRNGSeed(TOHUM)
cihaz = torch.device("cuda")
T0 = time.perf_counter()


def softmax(x, eksen=-1):
    e = np.exp(x - x.max(axis=eksen, keepdims=True))
    return e / e.sum(axis=eksen, keepdims=True)


def derinlikten_uzaya(p, s):
    """p: (Hc, Wc, s*s) -> (Hc*s, Wc*s). Kanal k = r*s + c, hücre içi (satır r, sütun c)."""
    Hc, Wc, _ = p.shape
    return p.reshape(Hc, Wc, s, s).transpose(0, 2, 1, 3).reshape(Hc * s, Wc * s)


def uygula(H, p):
    """x' ~ H x; p: (N, 2) satır vektörleri."""
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:]


def kubik(x, a):
    """SZ (3.79): iki kübik ara değer çekirdeği."""
    x = abs(x)
    if x < 1:
        return 1 - (a + 3) * x**2 + (a + 2) * x**3
    if x < 2:
        return a * (x - 1) * (x - 2) ** 2
    return 0.0


def nms_np(s, r):
    """lightglue simple_nms'in NumPy karşılığı: (2r+1)x(2r+1) pencerede en büyük + 2 tur düzeltme."""
    def mp(a, cval):
        return maximum_filter(a, size=2 * r + 1, mode="constant", cval=cval)
    sifir = np.zeros_like(s)
    maks = s == mp(s, -np.inf)
    for _ in range(2):
        bas = mp(maks.astype(np.float32), 0.0) > 0
        bs = np.where(bas, sifir, s)
        yeni = bs == mp(bs, -np.inf)
        maks = maks | (yeni & ~bas)
    return np.where(maks, s, sifir)


# ---------------------------------------------------------------------------
print("=== 1. Elle örnek ===")
print("-- 1a. hücre softmax'ı ve derinlikten uzaya (hücre 2x2: 4 konum + 'nokta yok') --")
X = np.array([[[2.0, 0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0, 3.0]]])  # (Hc=1, Wc=2, 5)
P = softmax(X)
print("exp(A) =", np.exp(X[0, 0]), " toplam =", round(np.exp(X[0, 0]).sum(), 6))
print("olasılık A =", P[0, 0])
print("exp(B) =", np.exp(X[0, 1]), " toplam =", round(np.exp(X[0, 1]).sum(), 6))
print("olasılık B =", P[0, 1])
isi = derinlikten_uzaya(P[..., :-1], 2)
print("ısı haritası (2x4):\n", isi)
ps = F.pixel_shuffle(torch.tensor(P[..., :-1]).permute(2, 0, 1)[None], 2)[0, 0].numpy()
print("pixel_shuffle ile en büyük fark:", np.abs(ps - isi).max())

print("-- 1b. çapraz entropi, denklem (3) --")
y = np.array([0, 4])  # A: nokta hücre içi konum 0'da; B: nokta yok (kanal 4)
lp = -np.log(P[0, [0, 1], y])
print("l_p(A, y=0) =", round(lp[0], 6), " l_p(B, y=4) =", round(lp[1], 6), " L_p =", round(lp.mean(), 6))
lt = F.cross_entropy(torch.tensor(X[0]), torch.tensor(y)).item()
print("torch cross_entropy =", round(lt, 6), " fark =", abs(lt - lp.mean()))

print("-- 1c. eşleşme matrisi S, denklem (4): 2x2 hücre, H = öteleme (6, -2) --")
Hk = np.array([[1.0, 0, 6], [0, 1, -2], [0, 0, 1]])
merkez = np.array([[8 * w + 3.5, 8 * h + 3.5] for h in range(2) for w in range(2)])
Hp = uygula(Hk, merkez)
print("hücre merkezleri p_hw:", merkez.tolist())
print("H p_hw             :", Hp.tolist())
uz = np.linalg.norm(Hp[:, None] - merkez[None], axis=2)
S = (uz <= 8).astype(int)
print("uzaklıklar ||Hp_hw - p_h'w'||:\n", uz)
print("S:\n", S, "\nhücre başına pozitif sayısı:", S.sum(1))

print("-- 1d. tanımlayıcı hinge kaybı, denklem (6): lambda_d=250, m_p=1, m_n=0.2 --")
d = np.array([0.6, 0.8])
ciftler = [(np.array([0.8, 0.6]), 1), (np.array([0.0, 1.0]), 0), (np.array([0.8, -0.6]), 0)]
for dd, s in ciftler:
    ic = float(d @ dd) + 0.0
    ic = 0.0 if abs(ic) < 1e-12 else ic
    l = 250 * s * max(0, 1 - ic) + (1 - s) * max(0, ic - 0.2)
    print(f"d'={dd.tolist()}, s={s}: d.d'={ic:.6f}, l_d={l:.6f}")

print("-- 1e. iki kübik ağırlıklar ve örnekleme --")
for a in (-0.5, -0.75):
    w = [kubik(t, a) for t in (1.25, 0.25, 0.75, 1.75)]
    print(f"a={a}: t=0.25 ağırlıkları (komşu -1, 0, +1, +2) =", np.round(w, 6), " toplam =", round(sum(w), 6),
          " rampa (0,1,2,3) ->", round(float(np.dot(w, [0, 1, 2, 3])), 6))
wy = [kubik(t, -0.75) for t in (1.5, 0.5, 0.5, 1.5)]
print("a=-0.75: t=0.5 ağırlıkları =", np.round(wy, 6))
Dk = np.stack([np.tile(np.arange(4.0), (4, 1)), np.tile(np.arange(4.0)[:, None], (1, 4))])  # (2,4,4)
wx = np.array([kubik(t, -0.75) for t in (1.25, 0.25, 0.75, 1.75)])
elle = np.einsum("i,cij,j->c", np.array(wy), Dk, wx)
print("elle (u=1.25, v=1.5):", elle, " norm =", round(np.linalg.norm(elle), 6), " birim =", elle / np.linalg.norm(elle))
izgara = torch.tensor([[[[1.25 / 3 * 2 - 1, 1.5 / 3 * 2 - 1]]]], dtype=torch.float64)
gs = F.grid_sample(torch.tensor(Dk)[None], izgara, mode="bicubic", align_corners=True)[0, :, 0, 0].numpy()
print("grid_sample bicubic:", gs, " fark:", np.abs(gs - elle).max())

print("-- 1f. NMS (yarıçap 1, 3x3 pencere) --")
s5 = np.array([[0.1, 0.2, 0.1, 0, 0], [0.2, 0.9, 0.3, 0, 0], [0.1, 0.3, 0.8, 0, 0.4],
               [0, 0, 0, 0, 0.5], [0, 0, 0.6, 0, 0]], dtype=np.float32)
n_np = nms_np(s5, 1)
n_lg = simple_nms(torch.tensor(s5)[None], 1)[0].numpy()
print("kalan (satır, sütun, skor):", [(int(i), int(j), round(float(n_np[i, j]), 6)) for i, j in zip(*np.nonzero(n_np))])
print("lightglue simple_nms ile fark:", np.abs(n_np - n_lg).max())

# ---------------------------------------------------------------------------
print("\n=== 2. Mimari ===")
sp = SuperPoint().eval().to(cihaz)
nn = torch.nn
toplam = 0
for ad, m in sp.named_children():
    if isinstance(m, nn.Conv2d):
        k = m.kernel_size[0]
        elle_n = m.in_channels * m.out_channels * k * k + m.out_channels
        n = sum(p.numel() for p in m.parameters())
        toplam += n
        print(f"{ad:7s} ağırlık {tuple(m.weight.shape)!s:20s} parametre {n:7d} (elle {elle_n})")
print("toplam parametre:", toplam)
print("BatchNorm katmanı:", sum(isinstance(m, nn.BatchNorm2d) for m in sp.modules()))


def kodlayici(x):
    r = sp.relu
    x = sp.pool(r(sp.conv1b(r(sp.conv1a(x)))))
    x = sp.pool(r(sp.conv2b(r(sp.conv2a(x)))))
    x = sp.pool(r(sp.conv3b(r(sp.conv3a(x)))))
    return r(sp.conv4b(r(sp.conv4a(x))))


def basliklar(B):
    X = sp.convPb(sp.relu(sp.convPa(B)))  # (b, 65, Hc, Wc) logit
    D = sp.convDb(sp.relu(sp.convDa(B)))  # (b, 256, Hc, Wc)
    return X, D


def isi_haritasi(X):
    return F.pixel_shuffle(F.softmax(X, 1)[:, :-1], 8)[:, 0]


with torch.inference_mode():
    x0 = torch.zeros(1, 1, 240, 320, device=cihaz)
    B0 = kodlayici(x0)
    X0, D0 = basliklar(B0)
    print("girdi", tuple(x0.shape), "-> B", tuple(B0.shape), "-> X", tuple(X0.shape), "-> D", tuple(D0.shape),
          "-> ısı", tuple(isi_haritasi(X0).shape))
    r64 = torch.rand(1, 64, 30, 40, generator=torch.Generator().manual_seed(TOHUM))
    a1 = F.pixel_shuffle(r64, 8)[0, 0].numpy()
    a2 = r64.permute(0, 2, 3, 1).reshape(1, 30, 40, 8, 8).permute(0, 1, 3, 2, 4).reshape(1, 240, 320)[0].numpy()
    a3 = derinlikten_uzaya(r64[0].permute(1, 2, 0).numpy(), 8)
    print("derinlikten uzaya: pixel_shuffle - lightglue farkı", np.abs(a1 - a2).max(), "; - NumPy farkı", np.abs(a1 - a3).max())

# ---------------------------------------------------------------------------
print("\n=== 3. Çıkarım: vtest.avi karesi 100 ===")


def video_kare(i):
    cap = cv2.VideoCapture(str(VERI / "vtest.avi"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, kare = cap.read()
    cap.release()
    return cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)


def tensor(gri):
    return torch.from_numpy(gri).float().div(255)[None, None].to(cihaz)


kare = video_kare(100)
print("kare boyutu:", kare.shape)
t = tensor(kare)
with torch.inference_mode():
    paket = sp({"image": t})
    B = kodlayici(t)
    X, D = basliklar(B)
kp_p = paket["keypoints"][0].cpu().numpy()
print("paket: nokta sayısı", len(kp_p), " tanımlayıcı", tuple(paket["descriptors"].shape))
# kendi çözümümüz: NumPy softmax + derinlikten uzaya + NMS + kenar + eşik
Xn = X[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)
isi_np = derinlikten_uzaya(softmax(Xn)[..., :-1], 8).astype(np.float32)
isi_t = isi_haritasi(X)[0].cpu().numpy()
print("ısı haritası NumPy - torch en büyük fark:", float(np.abs(isi_np - isi_t).max()))
n = nms_np(isi_t, 4)
n[:4], n[-4:], n[:, :4], n[:, -4:] = -1, -1, -1, -1
yy, xx = np.nonzero(n > 0.0005)
kp_k = np.c_[xx, yy].astype(np.float32)
a_set = {tuple(p) for p in kp_p.astype(int).tolist()}
b_set = {tuple(p) for p in kp_k.astype(int).tolist()}
print("kendi çözüm: nokta sayısı", len(kp_k), " ortak", len(a_set & b_set), " yalnız paket", len(a_set - b_set),
      " yalnız kendi", len(b_set - a_set))
# tanımlayıcı: makaledeki iki kübik (ham D, sonra L2) ve paketteki iki doğrusal (önce L2)
Dn = F.normalize(D, dim=1)
Hc, Wc = D.shape[-2:]
kp_t = torch.from_numpy(kp_p).to(cihaz)
u = (kp_t[:, 0] - 3.5) / 8
v = (kp_t[:, 1] - 3.5) / 8
izg = torch.stack([u / (Wc - 1) * 2 - 1, v / (Hc - 1) * 2 - 1], -1)[None, None]
with torch.inference_mode():
    d_kub = F.normalize(F.grid_sample(D, izg, mode="bicubic", align_corners=True)[0, :, 0], dim=0).T
    d_dog = F.normalize(F.grid_sample(Dn, izg, mode="bilinear", align_corners=True)[0, :, 0], dim=0).T
d_pak = paket["descriptors"][0]
cos_kub = (d_kub * d_pak).sum(1).cpu().numpy()
cos_dog = (d_dog * d_pak).sum(1).cpu().numpy()
print(f"kosinüs(iki kübik, paket): ortalama {cos_kub.mean():.6f}, en küçük {cos_kub.min():.6f}")
print(f"kosinüs(iki doğrusal + hücre merkezi, paket): ortalama {cos_dog.mean():.6f}, en küçük {cos_dog.min():.6f}")
# paketin kendi eşlemesi: (x - s/2 + 0.5) / (W_c*s - s/2 - 0.5) * 2 - 1
izg_p = torch.stack([(kp_t[:, 0] - 3.5) / (Wc * 8 - 4.5), (kp_t[:, 1] - 3.5) / (Hc * 8 - 4.5)], -1) * 2 - 1
with torch.inference_mode():
    d_pk = F.normalize(F.grid_sample(Dn, izg_p[None, None], mode="bilinear", align_corners=True)[0, :, 0], dim=0).T
print(f"paket eşlemesiyle iki doğrusal - paket: en büyük fark {(d_pk - d_pak).abs().max().item():.2e}")
dx = ((kp_t[:, 0] - 3.5) / (Wc * 8 - 4.5) * (Wc - 1) - u).abs()
print(f"iki eşlemenin hücre koordinatı farkı: ortalama {dx.mean().item():.4f}, en büyük {dx.max().item():.4f} hücre")
print("tanımlayıcı normu: en küçük", round(float(d_pak.norm(dim=1).min()), 6), "en büyük", round(float(d_pak.norm(dim=1).max()), 6))


def sure_olc(fn, isinma, tekrar, gpu=True):
    for _ in range(isinma):
        fn()
    if gpu:
        torch.cuda.synchronize()
    ss = []
    for _ in range(tekrar):
        a = time.perf_counter()
        fn()
        if gpu:
            torch.cuda.synchronize()
        ss.append((time.perf_counter() - a) * 1000)
    return float(np.median(ss))


k480 = cv2.resize(kare, (640, 480), interpolation=cv2.INTER_AREA)
t480 = tensor(k480)
with torch.inference_mode():
    ms_ag = sure_olc(lambda: basliklar(kodlayici(t480)), 10, 50)
    ms_tum = sure_olc(lambda: sp({"image": t480}), 10, 50)
print(f"480x640 GPU yalnız ağ: {ms_ag:.2f} ms; tam (NMS + örnekleme dahil): {ms_tum:.2f} ms (10 ısınma, 50 tekrar, medyan)")

# ---------------------------------------------------------------------------
print("\n=== 4. Homografik uyarlama (küçük sürüm) ===")


def kesik_normal(ort, std, sinir):
    while True:
        v = rng.normal(ort, std)
        if abs(v - ort) <= sinir:
            return v


def rastgele_homografi(W, H, kirp=0.85, olcek=0.1, persp=0.15, aci=25.0):
    """Şekil 6 (SP §5.2): merkez kırpma -> simetrik perspektif -> ölçek -> öteleme -> dönme.
    Kaynak görüntüde bir yama seçilir; H yamayı bütün kareye taşır: x_egik ~ H x."""
    sinir = np.array([W - 1, H - 1])

    def icinde(q):
        return q.min() >= 0 and (q <= sinir).all()

    cx, cy = W / 2, H / 2
    w2, h2 = kirp * W / 2, kirp * H / 2
    for _ in range(100):
        # 1) merkez kırpma: TL, TR, BR, BL
        yama = np.array([[cx - w2, cy - h2], [cx + w2, cy - h2], [cx + w2, cy + h2], [cx - w2, cy + h2]])
        # 2) simetrik perspektif: bir dikey kenar kısalır, öteki aynı miktar uzar; kenarlar yatayda kayar
        p = kesik_normal(0, persp / 2, persp) * h2
        yama += np.array([[0, p], [0, -p], [0, p], [0, -p]])
        hs, hd = kesik_normal(0, persp / 2, persp) * w2, kesik_normal(0, persp / 2, persp) * w2
        yama += np.array([[hs, 0], [hd, 0], [hd, 0], [hs, 0]])
        # 3) ölçek (yama merkezine göre)
        m = yama.mean(0)
        yama = m + (yama - m) * kesik_normal(1, olcek / 2, olcek)
        # 4) öteleme: yama görüntü içinde kalacak aralıktan düzgün
        alt, ust = -yama.min(0), sinir - yama.max(0)
        if (alt > ust).any():
            continue
        yama += rng.uniform(alt, ust)
        # 5) düzlem içi dönme: yama içeride kalan bir açı
        m = yama.mean(0)
        for _ in range(50):
            th = np.deg2rad(rng.uniform(-aci, aci))
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            aday = m + (yama - m) @ R.T
            if icinde(aday):
                yama = aday
                break
        if icinde(yama):
            break
    hedef = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    return cv2.getPerspectiveTransform(yama.astype(np.float32), hedef).astype(np.float64)


TEST_AYAR = dict(kirp=0.85, olcek=0.1, persp=0.1, aci=10.0)
HA_AYAR = dict(kirp=0.85, olcek=0.2, persp=0.2, aci=25.0)


def isik_degistir(g):
    kazanc, gama = rng.uniform(0.7, 1.3), rng.uniform(0.7, 1.5)
    out = 255 * kazanc * (g / 255.0) ** gama + rng.normal(0, 4, g.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def sp_isi(goruntuler):
    """f_theta: SuperPoint'in yoğun ısı haritası (NMS öncesi). goruntuler: (N, H, W) uint8."""
    out = []
    with torch.inference_mode():
        for i in range(0, len(goruntuler), 25):
            tb = torch.from_numpy(np.stack(goruntuler[i:i + 25])).float().div(255)[:, None].to(cihaz)
            out.append(isi_haritasi(basliklar(kodlayici(tb))[0]).cpu().numpy())
    return np.concatenate(out)


def harris_isi(goruntuler):
    out = []
    for g in goruntuler:
        r = np.maximum(cv2.cornerHarris(g.astype(np.float32), 3, 3, 0.04), 0)
        out.append(r / max(r.max(), 1e-12))
    return np.stack(out).astype(np.float32)


def homografik_uyarlama(gri, dedektor, Nh_list):
    """Denklem (10): F(I) = 1/Nh sum H_i^-1 f(H_i(I)); geçerli piksel sayısına bölünür.
    Nh_list'teki her Nh için birikmiş ortalamayı döndürür (ilk H birim matristir)."""
    Hh, Ww = gri.shape
    Nmax = max(Nh_list)
    Hs = [np.eye(3)] + [rastgele_homografi(Ww, Hh, **HA_AYAR) for _ in range(Nmax - 1)]
    egik = [cv2.warpPerspective(gri, H, (Ww, Hh), flags=cv2.INTER_LINEAR) for H in Hs]
    isiler = dedektor(egik)
    bir = np.ones((Hh, Ww), np.float32)
    bir[:4], bir[-4:], bir[:, :4], bir[:, -4:] = 0, 0, 0, 0
    top = np.zeros((Hh, Ww), np.float64)
    say = np.zeros((Hh, Ww), np.float64)
    sonuc = {}
    for i, (H, m) in enumerate(zip(Hs, isiler), 1):
        Hi = np.linalg.inv(H)
        gecerli = cv2.warpPerspective(bir, Hi, (Ww, Hh), flags=cv2.INTER_NEAREST)
        top += cv2.warpPerspective(m * bir, Hi, (Ww, Hh), flags=cv2.INTER_LINEAR)
        say += gecerli
        if i in Nh_list:
            sonuc[i] = (top / np.maximum(say, 1)).astype(np.float32)
    return sonuc


def nokta_sec(isi, k=300, r=4, esik=0.0):
    n = nms_np(isi, r)
    n[:4], n[-4:], n[:, :4], n[:, -4:] = 0, 0, 0, 0
    yy, xx = np.nonzero(n > esik)
    sk = n[yy, xx]
    sira = np.argsort(-sk, kind="stable")[:k]
    return np.c_[xx[sira], yy[sira]].astype(np.float64)


def ortak_bolge(p, H, W, Hh):
    q = uygula(H, p)
    ic = (q[:, 0] >= 0) & (q[:, 0] <= W - 1) & (q[:, 1] >= 0) & (q[:, 1] <= Hh - 1)
    return p[ic], q[ic]


def tekrarlanabilirlik(p1, p2, H, W, Hh, eps=3.0):
    """Denklem (13)-(14), ortak görüş bölgesinde."""
    if len(p1) == 0 or len(p2) == 0:
        return 0.0
    p1i, q1 = ortak_bolge(p1, H, W, Hh)  # görüntü 1'in ortak bölgedeki noktaları ve 2'deki yerleri
    p2i, q2 = ortak_bolge(p2, np.linalg.inv(H), W, Hh)
    if len(q1) == 0 or len(q2) == 0:
        return 0.0
    d12 = np.linalg.norm(q1[:, None] - p2i[None], axis=2).min(1) <= eps
    d21 = np.linalg.norm(q2[:, None] - p1i[None], axis=2).min(1) <= eps
    return (d12.sum() + d21.sum()) / (len(q1) + len(q2))


def kirp_boyutla(g, W, Hh):
    h, w = g.shape
    if w / h > W / Hh:
        yeni = int(round(h * W / Hh))
        g = g[:, (w - yeni) // 2:(w - yeni) // 2 + yeni]
    else:
        yeni = int(round(w * Hh / W))
        g = g[(h - yeni) // 2:(h - yeni) // 2 + yeni]
    return cv2.resize(g, (W, Hh), interpolation=cv2.INTER_AREA)


temel = [(f"vtest#{i}", video_kare(i)) for i in (0, 160, 320, 480, 640)]
temel += [(ad, cv2.imread(str(VERI / ad), cv2.IMREAD_GRAYSCALE)) for ad in DOSYALAR[1:]]
gor480 = [(ad, kirp_boyutla(g, 640, 480)) for ad, g in temel]
ciftler = []
for ad, g in gor480:
    for _ in range(4):
        H = rastgele_homografi(640, 480, **TEST_AYAR)
        g2 = isik_degistir(cv2.warpPerspective(g, H, (640, 480), flags=cv2.INTER_LINEAR))
        ciftler.append((ad, g, g2, H))
print("test çifti:", len(ciftler), "(10 görüntü x 4 homografi, ikinci görüntüde ışık değişimi)")
Skuc = np.diag([0.5, 0.5, 1.0])
kucuk = [(cv2.resize(a, (320, 240), interpolation=cv2.INTER_AREA), cv2.resize(b, (320, 240), interpolation=cv2.INTER_AREA),
          Skuc @ H @ np.linalg.inv(Skuc)) for _, a, b, H in ciftler]
H_ornek = rastgele_homografi(320, 240, **HA_AYAR)
print("örnek HA homografisi (h33=1):\n", H_ornek / H_ornek[2, 2])

NH = [1, 10, 30, 100]
ha_sonuc = {}
ha_cift = kucuk[::4][:10] + kucuk[1::4][:10]  # 20 çift
a = time.perf_counter()
for ad_d, ded in (("SuperPoint", sp_isi), ("Harris", harris_isi)):
    reps = {n: [] for n in NH}
    sayi = {n: [] for n in NH}
    for g1, g2, H in ha_cift:
        r1 = homografik_uyarlama(g1, ded, NH)
        r2 = homografik_uyarlama(g2, ded, NH)
        for n in NH:
            p1, p2 = nokta_sec(r1[n]), nokta_sec(r2[n])
            reps[n].append(tekrarlanabilirlik(p1, p2, H, 320, 240))
            sayi[n].append((len(p1) + len(p2)) / 2)
    ha_sonuc[ad_d] = reps
    for n in NH:
        print(f"{ad_d:10s} Nh={n:3d}: tekrarlanabilirlik {np.mean(reps[n]):.3f} (20 çift, eps=3, en çok 300 nokta,"
              f" ort. nokta {np.mean(sayi[n]):.0f})")
print(f"HA süresi: {time.perf_counter() - a:.1f} s")
ha_ornek_sp = homografik_uyarlama(kucuk[0][0], sp_isi, [1, 100])
ha_ornek_h = homografik_uyarlama(kucuk[0][0], harris_isi, [1, 100])

# ---------------------------------------------------------------------------
print("\n=== 5. Karşılaştırma: tekrarlanabilirlik (240x320, 300 nokta) ===")


def acgozlu_nms(xy, skor, r, k):
    """Klasik dedektörler için kare pencereli açgözlü NMS (Chebyshev uzaklığı <= r bastırılır)."""
    sira = np.argsort(-skor, kind="stable")
    tut = []
    for i in sira:
        if all(max(abs(xy[i, 0] - xy[j, 0]), abs(xy[i, 1] - xy[j, 1])) > r for j in tut):
            tut.append(i)
            if len(tut) == k:
                break
    return xy[tut]


sift = cv2.SIFT_create()
orb = cv2.ORB_create(nfeatures=3000)


def klasik_nokta(det, g, r, k=300):
    kps = det.detect(g, None)
    if not kps:
        return np.zeros((0, 2))
    xy = np.array([kp.pt for kp in kps])
    sk = np.array([kp.response for kp in kps])
    return acgozlu_nms(xy, sk, r, k)


rep = {}
for r in (4, 8):
    sonuc = {"SuperPoint": [], "SIFT": [], "ORB": []}
    for g1, g2, H in kucuk:
        i1, i2 = sp_isi([g1, g2])
        sonuc["SuperPoint"].append(tekrarlanabilirlik(nokta_sec(i1, 300, r, 0.0005), nokta_sec(i2, 300, r, 0.0005),
                                                      H, 320, 240))
        sonuc["SIFT"].append(tekrarlanabilirlik(klasik_nokta(sift, g1, r), klasik_nokta(sift, g2, r), H, 320, 240))
        sonuc["ORB"].append(tekrarlanabilirlik(klasik_nokta(orb, g1, r), klasik_nokta(orb, g2, r), H, 320, 240))
    rep[r] = {k: float(np.mean(v)) for k, v in sonuc.items()}
    print(f"NMS={r}: " + ", ".join(f"{k} {v:.3f}" for k, v in rep[r].items()))

print("\n=== 5b. Homografi doğruluğu (480x640, en çok 1000 nokta, en yakın komşu + RANSAC 3 px) ===")


def kose_hatasi(Hk, H, W=640, Hh=480):
    c = np.array([[0, 0], [W - 1, 0], [W - 1, Hh - 1], [0, Hh - 1]], dtype=np.float64)
    return float(np.linalg.norm(uygula(H, c) - uygula(Hk, c), axis=1).mean())


def opencv_cikar(det, norm):
    bf = cv2.BFMatcher(norm)

    def f(g):
        kps, d = det.detectAndCompute(g, None)
        return np.array([k.pt for k in kps]).reshape(-1, 2), d
    return f, bf


def ag_cikar(model, rgb=False):
    def f(g):
        t = tensor(g)
        if rgb:
            t = t.expand(-1, 3, -1, -1)
        with torch.inference_mode():
            o = model({"image": t})
        return o["keypoints"][0].cpu().numpy(), o["descriptors"][0].cpu().numpy().astype(np.float32)
    return f, cv2.BFMatcher(cv2.NORM_L2)


yontemler = {
    "SIFT": opencv_cikar(cv2.SIFT_create(nfeatures=1000), cv2.NORM_L2),
    "ORB": opencv_cikar(cv2.ORB_create(nfeatures=1000), cv2.NORM_HAMMING),
    "SuperPoint": ag_cikar(SuperPoint(max_num_keypoints=1000).eval().to(cihaz)),
    "DISK": ag_cikar(DISK(max_num_keypoints=1000).eval().to(cihaz), rgb=True),
    "ALIKED": ag_cikar(ALIKED(max_num_keypoints=1000).eval().to(cihaz), rgb=True),
}
try:
    xfeat = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, top_k=1000,
                           trust_repo=True, verbose=False)

    def xfeat_f(g):
        with torch.inference_mode():
            o = xfeat.detectAndCompute(torch.from_numpy(g).float()[None, None].to(xfeat.dev), top_k=1000)[0]
        return o["keypoints"].cpu().numpy(), o["descriptors"].cpu().numpy().astype(np.float32)
    yontemler["XFeat"] = (xfeat_f, cv2.BFMatcher(cv2.NORM_L2))
except Exception as e:  # isteğe bağlı
    xfeat = None
    print("XFeat: çalıştırılmadı:", type(e).__name__, str(e)[:120])

hdog = {}
for ad, (f, bf) in yontemler.items():
    for g in (ciftler[0][1], ciftler[0][2], ciftler[0][1]):  # ısınma
        f(g)
    hatalar, sureler, sayilar = [], [], []
    for _, g1, g2, H in ciftler:
        a = time.perf_counter()
        k1, d1 = f(g1)
        torch.cuda.synchronize()
        sureler.append((time.perf_counter() - a) * 1000)
        k2, d2 = f(g2)
        sayilar.append((len(k1) + len(k2)) / 2)
        Hk = None
        if d1 is not None and d2 is not None and len(k1) >= 4 and len(k2) >= 4:
            es = bf.match(d1, d2)
            if len(es) >= 4:
                a1 = np.float32([k1[m.queryIdx] for m in es])
                a2 = np.float32([k2[m.trainIdx] for m in es])
                Hk, _ = cv2.findHomography(a1, a2, cv2.RANSAC, 3.0)
        hatalar.append(kose_hatasi(Hk, H) if Hk is not None else np.inf)
    h = np.array(hatalar)
    hdog[ad] = [float((h <= e).mean()) for e in (1, 3, 5)]
    print(f"{ad:10s} eps=1: {hdog[ad][0]:.3f}  eps=3: {hdog[ad][1]:.3f}  eps=5: {hdog[ad][2]:.3f}"
          f"  medyan köşe hatası {np.median(h):.2f} px  ort. nokta {np.mean(sayilar):.0f}"
          f"  çıkarma medyanı {np.median(sureler):.2f} ms")
sp_cpu = SuperPoint().eval()
tc = torch.from_numpy(k480).float().div(255)[None, None]
cpu_fn = {"SuperPoint": lambda: sp_cpu({"image": tc})}
if xfeat is not None:
    xfeat.dev = torch.device("cpu")
    xfeat.net = xfeat.net.cpu()
    cpu_fn["XFeat"] = lambda: xfeat_f(k480)
cpu_ms = {k: [] for k in cpu_fn}
with torch.inference_mode():
    for f_ in cpu_fn.values():  # ısınma
        f_(), f_()
    for _ in range(10):  # sırayla, aynı yük koşulunda
        for k, f_ in cpu_fn.items():
            a = time.perf_counter()
            f_()
            cpu_ms[k].append((time.perf_counter() - a) * 1000)
print(f"CPU 480x640 (vtest karesi 100), {torch.get_num_threads()} iş parçacığı, 10 tekrar medyanı: "
      + ", ".join(f"{k} {np.median(v):.1f} ms" for k, v in cpu_ms.items()))

# ---------------------------------------------------------------------------
print("\n=== 6. Kayıp: gerçek bir çiftte L_p ve L_d (240x320) ===")
g1, _, _ = kucuk[0]
Hc_ = rastgele_homografi(320, 240, **TEST_AYAR)
g2 = cv2.warpPerspective(g1, Hc_, (320, 240), flags=cv2.INTER_LINEAR)
etiket_isi = homografik_uyarlama(g1, sp_isi, [30])[30]
p1 = nokta_sec(etiket_isi, 300, 4, 0.0)
_, q1 = ortak_bolge(p1, Hc_, 320, 240)


def etiket(p, Hc=30, Wc=40):
    """Hücre etiketi: noktalı hücrede 8*r + c, boş hücrede 64. Aynı hücrede iki nokta: rastgele biri (dipnot 2)."""
    Y = np.full((Hc, Wc), 64, dtype=np.int64)
    pi = np.round(p).astype(int)
    pi = pi[(pi[:, 0] >= 0) & (pi[:, 0] < Wc * 8) & (pi[:, 1] >= 0) & (pi[:, 1] < Hc * 8)]
    cift = 0
    for x, y in pi[rng.permutation(len(pi))]:
        h, w = y // 8, x // 8
        if Y[h, w] != 64:
            cift += 1
            continue
        Y[h, w] = 8 * (y % 8) + (x % 8)
    return Y, cift


Y1, c1 = etiket(p1)
Y2, c2 = etiket(q1)
print(f"etiket: görüntü 1'de {len(p1)} nokta, {(Y1 != 64).sum()} dolu hücre / 1200, aynı hücreye düşen fazlalık {c1}")
print(f"etiket: görüntü 2'de {len(q1)} nokta, {(Y2 != 64).sum()} dolu hücre, fazlalık {c2}")
with torch.inference_mode():
    tb = torch.from_numpy(np.stack([g1, g2])).float().div(255)[:, None].to(cihaz)
    Xb, Db = basliklar(kodlayici(tb))
    Db = F.normalize(Db, dim=1)
    Lp1 = F.cross_entropy(Xb[0:1], torch.from_numpy(Y1)[None].to(cihaz)).item()
    Lp2 = F.cross_entropy(Xb[1:2], torch.from_numpy(Y2)[None].to(cihaz)).item()
Xn1 = Xb[0].permute(1, 2, 0).reshape(-1, 65).cpu().double().numpy()
lse = np.log(np.exp(Xn1 - Xn1.max(1, keepdims=True)).sum(1)) + Xn1.max(1)
Lp1_np = float(np.mean(lse - Xn1[np.arange(1200), Y1.ravel()]))
print(f"L_p(X, Y) = {Lp1:.6f} (NumPy {Lp1_np:.6f}),  L_p(X', Y') = {Lp2:.6f}")
mrk = np.array([[8 * w + 3.5, 8 * h + 3.5] for h in range(30) for w in range(40)])
uzk = np.linalg.norm(uygula(Hc_, mrk)[:, None] - mrk[None], axis=2)
Smat = (uzk <= 8).astype(np.float64)
d1 = Db[0].reshape(256, -1).T.cpu().double().numpy()
d2 = Db[1].reshape(256, -1).T.cpu().double().numpy()
ic = d1 @ d2.T
poz = 250 * Smat * np.maximum(0, 1 - ic)
neg = (1 - Smat) * np.maximum(0, ic - 0.2)
Ld = (poz + neg).sum() / 1200**2
print(f"S: {int(Smat.sum())} pozitif çift / {1200**2}; pozitif hücre başına ort. {Smat.sum(1)[Smat.sum(1) > 0].mean():.3f}")
print(f"d.d' ortalaması: pozitif {ic[Smat == 1].mean():.4f}, negatif {ic[Smat == 0].mean():.4f}")
print(f"L_d = {Ld:.6f}  (pozitif kısmı {poz.sum() / 1200**2:.6f}, negatif kısmı {neg.sum() / 1200**2:.6f})")
Dt1, Dt2 = Db[0].reshape(256, -1).T.double(), Db[1].reshape(256, -1).T.double()
St = torch.from_numpy(Smat).to(cihaz)
it = Dt1 @ Dt2.T
Ld_t = (250 * St * torch.clamp(1 - it, min=0) + (1 - St) * torch.clamp(it - 0.2, min=0)).mean().item()
print(f"torch L_d = {Ld_t:.6f}, fark {abs(Ld_t - Ld):.2e}")
print(f"toplam L = L_p + L_p' + 0.0001 L_d = {Lp1 + Lp2 + 1e-4 * Ld:.6f}")

# ---------------------------------------------------------------------------
print("\n=== Şekiller ===")
kp_sift = np.array([k.pt for k in cv2.SIFT_create(nfeatures=1000).detect(kare, None)])
kp_orb = np.array([k.pt for k in cv2.ORB_create(nfeatures=1000).detect(kare, None)])
fig, ax = plt.subplots(2, 2, figsize=(12, 9.2))
ax[0, 0].imshow(kare, cmap="gray")
ax[0, 0].scatter(kp_p[:, 0], kp_p[:, 1], s=4, c="lime")
ax[0, 0].set_title(f"SuperPoint: {len(kp_p)} nokta (eşik 0,0005, NMS 4)")
ax[0, 1].imshow(np.log10(isi_t + 1e-4), cmap="magma", vmin=-4, vmax=0)
ax[0, 1].set_title("ısı haritası, log10 ölçek (-4 ... 0)")
ax[1, 0].imshow(kare, cmap="gray")
ax[1, 0].scatter(kp_sift[:, 0], kp_sift[:, 1], s=4, c="cyan")
ax[1, 0].set_title(f"SIFT: {len(kp_sift)} nokta")
ax[1, 1].imshow(kare, cmap="gray")
ax[1, 1].scatter(kp_orb[:, 0], kp_orb[:, 1], s=4, c="orange")
ax[1, 1].set_title(f"ORB: {len(kp_orb)} nokta")
for a_ in ax.ravel():
    a_.axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0026_cikarim.png", dpi=90)
plt.close(fig)
print("yazıldı: 0026_cikarim.png")

fig, ax = plt.subplots(2, 3, figsize=(14, 7.6))
for j, (ad_d, r_) in enumerate((("SuperPoint", ha_ornek_sp), ("Harris", ha_ornek_h))):
    for i, n_ in enumerate((1, 100)):
        ax[j, i].imshow(np.log10(r_[n_] + 1e-4), cmap="magma", vmin=-4, vmax=0)
        p_ = nokta_sec(r_[n_])
        ax[j, i].scatter(p_[:, 0], p_[:, 1], s=6, c="lime")
        ax[j, i].set_title(f"{ad_d}, Nh={n_}: log10 ısı ve 300 nokta")
        ax[j, i].axis("off")
    ax[j, 2].plot(NH, [np.mean(ha_sonuc[ad_d][n_]) for n_ in NH], "o-")
    ax[j, 2].set_xscale("log")
    ax[j, 2].set_xticks(NH, [str(n_) for n_ in NH])
    ax[j, 2].set_xlabel("Nh (homografi sayısı)")
    ax[j, 2].set_ylabel("tekrarlanabilirlik (eps=3)")
    ax[j, 2].set_title(f"{ad_d}: 20 çift ortalaması")
    ax[j, 2].set_ylim(0.70, 0.85)
    ax[j, 2].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0026_homografik_uyarlama.png", dpi=90)
plt.close(fig)
print("yazıldı: 0026_homografik_uyarlama.png")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
adlar = ["SuperPoint", "SIFT", "ORB"]
xk = np.arange(3)
ax[0].bar(xk - 0.18, [rep[4][a_] for a_ in adlar], 0.36, label="NMS=4")
ax[0].bar(xk + 0.18, [rep[8][a_] for a_ in adlar], 0.36, label="NMS=8")
ax[0].set_xticks(xk, adlar)
ax[0].set_ylabel("tekrarlanabilirlik (eps=3)")
ax[0].set_title("240x320, 300 nokta, 40 çift")
ax[0].legend()
ad2 = list(hdog)
xk = np.arange(len(ad2))
for i, e in enumerate((1, 3, 5)):
    ax[1].bar(xk + (i - 1) * 0.26, [hdog[a_][i] for a_ in ad2], 0.26, label=f"eps={e}")
ax[1].set_xticks(xk, ad2)
ax[1].set_ylabel("doğru homografi oranı")
ax[1].set_title("480x640, en çok 1000 nokta, NN + RANSAC")
ax[1].legend()
fig.tight_layout()
fig.savefig(CIKTI / "0026_karsilastirma.png", dpi=90)
plt.close(fig)
print("yazıldı: 0026_karsilastirma.png")
print(f"\ntepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
print(f"toplam süre: {time.perf_counter() - T0:.1f} s")
```

Bu makinedeki gerçek çıktı (standart çıktı; indirme ilerlemesi standart hataya gider):

```
=== 1. Elle örnek ===
-- 1a. hücre softmax'ı ve derinlikten uzaya (hücre 2x2: 4 konum + 'nokta yok') --
exp(A) = [7.389056 1.       1.       2.718282 1.      ]  toplam = 13.107338
olasılık A = [0.563734 0.076293 0.076293 0.207386 0.076293]
exp(B) = [ 1.        1.        1.        1.       20.085537]  toplam = 24.085537
olasılık B = [0.041519 0.041519 0.041519 0.041519 0.833925]
ısı haritası (2x4):
 [[0.563734 0.076293 0.041519 0.041519]
 [0.076293 0.207386 0.041519 0.041519]]
pixel_shuffle ile en büyük fark: 0.0
-- 1b. çapraz entropi, denklem (3) --
l_p(A, y=0) = 0.573172  l_p(B, y=4) = 0.181612  L_p = 0.377392
torch cross_entropy = 0.377392  fark = 5.551115123125783e-17
-- 1c. eşleşme matrisi S, denklem (4): 2x2 hücre, H = öteleme (6, -2) --
hücre merkezleri p_hw: [[3.5, 3.5], [11.5, 3.5], [3.5, 11.5], [11.5, 11.5]]
H p_hw             : [[9.5, 1.5], [17.5, 1.5], [9.5, 9.5], [17.5, 9.5]]
uzaklıklar ||Hp_hw - p_h'w'||:
 [[ 6.324555  2.828427 11.661904 10.198039]
 [14.142136  6.324555 17.204651 11.661904]
 [ 8.485281  6.324555  6.324555  2.828427]
 [15.231546  8.485281 14.142136  6.324555]]
S:
 [[1 1 0 0]
 [0 1 0 0]
 [0 1 1 1]
 [0 0 0 1]] 
hücre başına pozitif sayısı: [2 1 3 1]
-- 1d. tanımlayıcı hinge kaybı, denklem (6): lambda_d=250, m_p=1, m_n=0.2 --
d'=[0.8, 0.6], s=1: d.d'=0.960000, l_d=10.000000
d'=[0.0, 1.0], s=0: d.d'=0.800000, l_d=0.600000
d'=[0.8, -0.6], s=0: d.d'=0.000000, l_d=0.000000
-- 1e. iki kübik ağırlıklar ve örnekleme --
a=-0.5: t=0.25 ağırlıkları (komşu -1, 0, +1, +2) = [-0.070312  0.867188  0.226562 -0.023438]  toplam = 1.0  rampa (0,1,2,3) -> 1.25
a=-0.75: t=0.25 ağırlıkları (komşu -1, 0, +1, +2) = [-0.105469  0.878906  0.261719 -0.035156]  toplam = 1.0  rampa (0,1,2,3) -> 1.296875
a=-0.75: t=0.5 ağırlıkları = [-0.09375  0.59375  0.59375 -0.09375]
elle (u=1.25, v=1.5): [1.296875 1.5     ]  norm = 1.982898  birim = [0.65403  0.756469]
grid_sample bicubic: [1.296875 1.5     ]  fark: 0.0
-- 1f. NMS (yarıçap 1, 3x3 pencere) --
kalan (satır, sütun, skor): [(1, 1, 0.9), (3, 4, 0.5), (4, 2, 0.6)]
lightglue simple_nms ile fark: 0.0

=== 2. Mimari ===
conv1a  ağırlık (64, 1, 3, 3)        parametre     640 (elle 640)
conv1b  ağırlık (64, 64, 3, 3)       parametre   36928 (elle 36928)
conv2a  ağırlık (64, 64, 3, 3)       parametre   36928 (elle 36928)
conv2b  ağırlık (64, 64, 3, 3)       parametre   36928 (elle 36928)
conv3a  ağırlık (128, 64, 3, 3)      parametre   73856 (elle 73856)
conv3b  ağırlık (128, 128, 3, 3)     parametre  147584 (elle 147584)
conv4a  ağırlık (128, 128, 3, 3)     parametre  147584 (elle 147584)
conv4b  ağırlık (128, 128, 3, 3)     parametre  147584 (elle 147584)
convPa  ağırlık (256, 128, 3, 3)     parametre  295168 (elle 295168)
convPb  ağırlık (65, 256, 1, 1)      parametre   16705 (elle 16705)
convDa  ağırlık (256, 128, 3, 3)     parametre  295168 (elle 295168)
convDb  ağırlık (256, 256, 1, 1)     parametre   65792 (elle 65792)
toplam parametre: 1300865
BatchNorm katmanı: 0
girdi (1, 1, 240, 320) -> B (1, 128, 30, 40) -> X (1, 65, 30, 40) -> D (1, 256, 30, 40) -> ısı (1, 240, 320)
derinlikten uzaya: pixel_shuffle - lightglue farkı 0.0 ; - NumPy farkı 0.0

=== 3. Çıkarım: vtest.avi karesi 100 ===
kare boyutu: (576, 768)
paket: nokta sayısı 1528  tanımlayıcı (1, 1528, 256)
ısı haritası NumPy - torch en büyük fark: 1.7881393432617188e-07
kendi çözüm: nokta sayısı 1528  ortak 1528  yalnız paket 0  yalnız kendi 0
kosinüs(iki kübik, paket): ortalama 0.957133, en küçük 0.824253
kosinüs(iki doğrusal + hücre merkezi, paket): ortalama 0.964089, en küçük 0.825092
paket eşlemesiyle iki doğrusal - paket: en büyük fark 1.87e-06
iki eşlemenin hücre koordinatı farkı: ortalama 0.2386, en büyük 0.4329 hücre
tanımlayıcı normu: en küçük 1.0 en büyük 1.0
480x640 GPU yalnız ağ: 4.17 ms; tam (NMS + örnekleme dahil): 5.87 ms (10 ısınma, 50 tekrar, medyan)

=== 4. Homografik uyarlama (küçük sürüm) ===
test çifti: 40 (10 görüntü x 4 homografi, ikinci görüntüde ışık değişimi)
örnek HA homografisi (h33=1):
 [[  1.338268   0.018771  -9.391064]
 [  0.064813   1.228334 -22.03183 ]
 [  0.000686   0.00001    1.      ]]
SuperPoint Nh=  1: tekrarlanabilirlik 0.754 (20 çift, eps=3, en çok 300 nokta, ort. nokta 300)
SuperPoint Nh= 10: tekrarlanabilirlik 0.793 (20 çift, eps=3, en çok 300 nokta, ort. nokta 300)
SuperPoint Nh= 30: tekrarlanabilirlik 0.805 (20 çift, eps=3, en çok 300 nokta, ort. nokta 300)
SuperPoint Nh=100: tekrarlanabilirlik 0.808 (20 çift, eps=3, en çok 300 nokta, ort. nokta 300)
Harris     Nh=  1: tekrarlanabilirlik 0.807 (20 çift, eps=3, en çok 300 nokta, ort. nokta 300)
Harris     Nh= 10: tekrarlanabilirlik 0.807 (20 çift, eps=3, en çok 300 nokta, ort. nokta 300)
Harris     Nh= 30: tekrarlanabilirlik 0.810 (20 çift, eps=3, en çok 300 nokta, ort. nokta 300)
Harris     Nh=100: tekrarlanabilirlik 0.809 (20 çift, eps=3, en çok 300 nokta, ort. nokta 300)
HA süresi: 13.3 s

=== 5. Karşılaştırma: tekrarlanabilirlik (240x320, 300 nokta) ===
NMS=4: SuperPoint 0.759, SIFT 0.599, ORB 0.658
NMS=8: SuperPoint 0.747, SIFT 0.502, ORB 0.512

=== 5b. Homografi doğruluğu (480x640, en çok 1000 nokta, en yakın komşu + RANSAC 3 px) ===
SIFT       eps=1: 1.000  eps=3: 1.000  eps=5: 1.000  medyan köşe hatası 0.14 px  ort. nokta 985  çıkarma medyanı 29.15 ms
ORB        eps=1: 0.200  eps=3: 0.775  eps=5: 0.875  medyan köşe hatası 1.65 px  ort. nokta 1000  çıkarma medyanı 5.93 ms
SuperPoint eps=1: 0.600  eps=3: 0.925  eps=5: 1.000  medyan köşe hatası 0.84 px  ort. nokta 927  çıkarma medyanı 7.40 ms
DISK       eps=1: 0.850  eps=3: 0.975  eps=5: 1.000  medyan köşe hatası 0.41 px  ort. nokta 1000  çıkarma medyanı 16.55 ms
ALIKED     eps=1: 1.000  eps=3: 1.000  eps=5: 1.000  medyan köşe hatası 0.24 px  ort. nokta 877  çıkarma medyanı 12.47 ms
XFeat      eps=1: 0.175  eps=3: 0.650  eps=5: 0.800  medyan köşe hatası 1.85 px  ort. nokta 1000  çıkarma medyanı 9.04 ms
CPU 480x640 (vtest karesi 100), 8 iş parçacığı, 10 tekrar medyanı: SuperPoint 619.1 ms, XFeat 61.7 ms

=== 6. Kayıp: gerçek bir çiftte L_p ve L_d (240x320) ===
etiket: görüntü 1'de 300 nokta, 269 dolu hücre / 1200, aynı hücreye düşen fazlalık 31
etiket: görüntü 2'de 217 nokta, 204 dolu hücre, fazlalık 13
L_p(X, Y) = 0.942575 (NumPy 0.942575),  L_p(X', Y') = 1.055980
S: 2437 pozitif çift / 1440000; pozitif hücre başına ort. 2.983
d.d' ortalaması: pozitif 0.8113, negatif 0.0225
L_d = 0.093354  (pozitif kısmı 0.079842, negatif kısmı 0.013512)
torch L_d = 0.093354, fark 0.00e+00
toplam L = L_p + L_p' + 0.0001 L_d = 1.998564

=== Şekiller ===
yazıldı: 0026_cikarim.png
yazıldı: 0026_homografik_uyarlama.png
yazıldı: 0026_karsilastirma.png

tepe GPU belleği: 1.88 GB
toplam süre: 56.9 s
```

**Çıktının yorumu.**

- **Bölüm 1:** elle örneğin bütün sayıları tuttu. `grid_sample`'ın iki kübik sonucu *a* = −0,75 ile birebir aynı (fark 0,0): PyTorch'un çekirdeği budur.
- **Bölüm 2:** 12 evrişim katmanının hepsi elle sayımla aynı; toplam 1 300 865. BatchNorm yok. 240×320 girdi 30×40 hücre verir.
- **Bölüm 3:** kendi çözümümüz paketle aynı 1528 noktayı buldu (ortak 1528, fark 0). Isı haritası NumPy ile PyTorch arasında 1,8×10⁻⁷ farklı (float32 yuvarlaması). Paketin eşlemesiyle kurulan iki doğrusal tanımlayıcı paketle 1,9×10⁻⁶ farklıdır: paket tam olarak budur. Hücre merkezi eşlemesiyle iki doğrusal sürümde kosinüs ortalaması 0,964; iki kübikte 0,957. Fark, iki eşlemenin yatayda ortalama 0,24, en çok 0,43 hücre kaymasından ve çekirdekten gelir. Eşleme için önemli olan, iki görüntüde *aynı* örneklemeyi kullanmaktır. GPU'da 480×640 ileri geçiş 4,17 ms, NMS ve örnekleme dahil 5,87 ms (makale: Titan X'te 11,15 ms + 1,5 ms).
- **Bölüm 4:** SuperPoint temel dedektörüyle tekrarlanabilirlik *N*ₕ = 1'de 0,754, *N*ₕ = 10'da 0,793, 30'da 0,805, 100'de 0,808. Kazanç azalan getirilidir; 30'dan 100'e yalnız 0,003. Makalenin bulgusuyla aynı biçim (SP §5.2: 100'den sonra küçük kazanç). Harris'te değişim yok denecek kadar küçük (0,807 → 0,809). Neden? Harris tepkisi neredeyse kovaryanttır: türev tabanlıdır ve dönme ve ötelemeyle birlikte hareket eder (Ders 4.2, Konu 2: 30°'de 0,974). Ortalanacak "tutarsızlık" azdır. Ders: homografik uyarlama, temel dedektörün kovaryanslıktan sapmasını düzeltir; sapma küçükse kazanç küçüktür. MagicPoint büyük sapmalıydı; SuperPoint makalesindeki %21'lik artış oradan gelir.
- **Bölüm 5:** NMS 4'te SuperPoint 0,759, ORB 0,658, SIFT 0,599. NMS 8'de klasikler belirgin düşer (ORB 0,512, SIFT 0,502); SuperPoint az düşer (0,747). Klasik noktalar kümelendiği için geniş NMS onların en iyi noktalarını siler (Şekil 5'te ORB kümeleri). Makalede (Tablo 4) ORB tekrarlanabilirlikte SuperPoint'in önündedir (0,641 ve 0,581; SIFT 0,495). Bizde SuperPoint öndedir. Nedeni çiftlerimizin kısıtlı homografi ve ışık değişimi olmasıdır. Ayrıca ORB'ye de aynı NMS'i uyguladık.
- **Bölüm 5b:** 40 çiftte doğru homografi oranı (*ε* = 1 / 3 / 5) ve medyan köşe hatası: SIFT 1,000 / 1,000 / 1,000 (0,14 piksel); ALIKED 1,000 / 1,000 / 1,000 (0,24); DISK 0,850 / 0,975 / 1,000 (0,41); SuperPoint 0,600 / 0,925 / 1,000 (0,84); ORB 0,200 / 0,775 / 0,875 (1,65); XFeat 0,175 / 0,650 / 0,800 (1,85). SIFT'in *ε* = 1'deki üstünlüğü makaleyle aynıdır: SIFT alt piksel konumlama yapar, SuperPoint noktaları piksel ızgarasındadır (SP §7.3). Bizim çiftlerimiz HPatches'ten kolaydır (kısıtlı homografi), bu yüzden oranlar makaleden yüksektir. Bütün yöntemlere aynı basit en yakın komşu eşlemesi uygulandı (oran testi ya da karşılıklı denetim yok); XFeat deposunun kendi eşleyicileri burada denenmedi, XFeat sonucu bu koşula özgüdür. Çıkarma süresi (görüntü başına medyan): SIFT 29,15 ms ve ORB 5,93 ms CPU'da; ağlar GPU'da: SuperPoint 7,40; XFeat 9,04; ALIKED 12,47; DISK 16,55 ms (tensöre dönüşüm ve CPU'ya kopyalama dahil). CPU'da aynı karede, sırayla ölçülen SuperPoint 619,1 ms, XFeat 61,7 ms: bu çalıştırmada XFeat yaklaşık 10 kat hızlı. Oran yüke çok bağlıdır: aynı makinedeki öteki ölçümlerde 5,8 ve 9,2 kat çıktı; GPU ve CPU başka işlerle doluyken 1,1 kata kadar indi. Tek ölçüme güvenme; boş makinede birkaç bağımsız ölçümün medyanını al. Süreler bu makineye ve o anki yüke özgüdür.
- **Bölüm 6:** 300 etiket noktası 269 hücreye düştü; 31 nokta başka bir noktayla aynı hücredeydi ve atıldı (dipnot 2'nin bedeli: %10). İkinci görüntüde 217 nokta ortak bölgede kaldı. *L*ₚ = 0,943; "doğru" etiket bile kaybı sıfırlamaz, çünkü etiket ağın kendi uyarlanmış çıktısıdır ve tek bir piksele kesin olasılık vermez. *S*'de 2437 pozitif çift var; pozitif hücre başına ortalama 2,98 eş (elle örnekteki 1-3 aralığı). Pozitif çiftlerin ortalama iç çarpımı 0,811, negatiflerinki 0,023: eğitilmiş ağ eşleşen hücreleri yakın, ötekileri neredeyse dik tutar. Negatif ortalama, rastgele birim vektör bandının (±0,19) içindedir. `L_d = 0,0934`; bunun 0,0798'i pozitif kısımdır: 2437 pozitif çift, 1,44 milyon negatif çiftten daha çok kayıp üretir. `λ_d = 250`'nin dengelediği budur. `λL_d ≈ 9×10^(−6)`, *L*ₚ yanında çok küçüktür; ama gradyanın büyüklüğü `λλ_d` çarpımıyla ve pozitif çiftlerle ölçeklenir.

![vtest.avi karesinde SuperPoint noktaları, ısı haritası, SIFT ve ORB noktaları](gorsel/k1-sek-05.png)

*Şekil 5. Kodun 3. bölümü. Sol üst: SuperPoint, eşik 0,0005 ve NMS 4 ile 1528 nokta; çim gibi dokusuz bölgelerde de seyrek nokta var. Sağ üst: ısı haritası (log10 ölçek); 8 piksellik hücre ızgarası belirgin. Alt: SIFT ve ORB, 1000 nokta. ORB noktaları birkaç yüksek karşıtlıklı bölgede (araç, yayalar) kümelenir; SuperPoint daha düzgün dağılır.*

![Nh=1 ve Nh=100 için SuperPoint ve Harris ısı haritaları ve Nh'ye göre tekrarlanabilirlik](gorsel/k1-sek-06.png)

*Şekil 6. Kodun 4. bölümü. Üst: SuperPoint temel dedektörü; Nh = 1 ve Nh = 100 ile ısı haritası (log10 ölçek, −4 ... 0) ve seçilen 300 nokta (yeşil); sağda 20 çiftte tekrarlanabilirlik Nh ile 0,754'ten 0,808'e çıkar. Alt: Harris temel dedektörü; eğri yataydır (0,807 → 0,809). Dikey eksenler aynı aralıktadır.*

![SuperPoint, SIFT ve ORB tekrarlanabilirliği; altı yöntemde doğru homografi oranı](gorsel/k1-sek-07.png)

*Şekil 7. Kodun 5. bölümü. Sol: 240×320, 300 nokta, 40 çiftte tekrarlanabilirlik; NMS 8'de klasik dedektörler düşer, SuperPoint az etkilenir. Sağ: 480×640, en çok 1000 nokta, en yakın komşu + RANSAC ile doğru homografi oranı, ε = 1, 3, 5 piksel.*

**`lightglue.SuperPoint` kullanım notları.** Yapılandırma: `nms_radius` (varsayılan 4), `detection_threshold` (0,0005), `max_num_keypoints` (`None` = sınırsız), `remove_borders` (4), `descriptor_dim` (256). Girdi: `{"image": tensor}`, şekil (*B*, 1, *H*, *W*), değer [0, 1]; 3 kanallı verilirse griye çevrilir. Çıktı: `keypoints` (*B*, *N*, 2) ve sıra (*x*, *y*); `keypoint_scores`; `descriptors` (*B*, *N*, 256), birim norm. `extract()` yöntemi görüntüyü uzun kenarı 1024 olacak biçimde yeniden boyutlar ve noktaları orijinal ölçeğe geri taşır; `forward` boyutlamaz. Konu 2'de bu çıktı doğrudan LightGlue'ya verilir.

### Sık yapılan hatalar

**Hata 1: "nokta yok" kanalını softmax'tan önce atmak.** Belirti: boş bölgelerde (gökyüzü, düz duvar) çok sayıda düşük kaliteli nokta. Neden: 64 kanal üstünde softmax alınırsa her hücrenin olasılıkları 1'e toplanır; hiç köşe olmayan hücrede bile bir piksel en az 1/64 alır. Düzeltme: softmax'ı 65 kanalda al, sonra `[:, :-1]` (4. bölüm). Elle örnekte B hücresinde doğru sırayla en büyük skor 0,042; yanlış sırayla 0,25 olurdu.

**Hata 2: derinlikten uzaya kanal sırasını ters kurmak.** Belirti: noktalar köşelerin yanında ama birkaç piksel kaymış; tekrarlanabilirlik düşük, homografi *ε* = 1'de kötü. Neden: *k* = 8*r* + *c* yerine *k* = 8*c* + *r* kullanmak hücre içinde *x* ile *y*'yi değiştirir; hata 7√2 ≈ 9,9 piksele kadar çıkar. Düzeltme: `pixel_shuffle` kullan ya da NumPy sırasını (*h*, *r*, *w*, *c*) ile kur; kodun 2. bölümündeki gibi üç yolu karşılaştır.

**Hata 3: ısı haritasını yanlış matrisle geri çarpıtmak.** Belirti: homografik uyarlamada ortalama harita bulanık; *N*ₕ arttıkça tekrarlanabilirlik *düşer*. Neden: `warpPerspective(m, H)`, dst(**x**) = *m*(*H*⁻¹**x**) verir; istenen *m*(*H***x**)'tir. Düzeltme: `warpPerspective(m, inv(H))`; birim matrisle (*H*₁ = *I*₃) ve bilinen bir noktayla denetle (Ders 4.3, Hata 1).

**Hata 4: girdiyi yanlış ölçekte ya da boyutta vermek.** Belirti: neredeyse hiç nokta yok ya da her yerde nokta; ya da `pixel_shuffle`/örnekleme sırasında şekil hatası. Neden: model [0, 1] aralığında gri görüntüyle eğitildi; 0-255 değer logitleri ölçekler. *H* ya da *W* 8'in katı değilse kodlayıcı çıktısı aşağı yuvarlanır ve ısı haritası görüntüden küçük kalır. Düzeltme: `/255`, gri; kenarları 8'in katına kırp ya da doldur (alıştırma 2).

**Hata 5: tekrarlanabilirliği tek ölçüt sanmak.** Belirti: en yüksek tekrarlanabilirlikli dedektör seçilir, ama poz ya da homografi kötü çıkar. Neden: kümelenmiş noktalar kolayca tekrar eder ama geometriyi zayıf kısıtlar; tanımlayıcı da ölçülmez. SP §7.3: ORB en yüksek tekrarlanabilirlik (0,641), en düşük homografi doğruluğu. Düzeltme: homografi doğruluğu ya da eşleşme doğruluğu gibi uçtan uca bir ölçüt de ölç (Konu 3).

**Hata 6: SuperPoint'i dönmeye değişmez sanmak.** Belirti: kamera eğik takılmış ya da görüntü 90° döndürülmüş; eşleşme çöker. Neden: SuperPoint'in yönelim kestirimi yoktur ve eğitimde aşırı düzlem içi dönme kullanılmadı (SP §6; Şekil 8'in 4. satırı başarısızlık örneğidir). Düzeltme: görüntüyü bilinen açıyla düzelt; ya da dönme gereken uygulamada SIFT/ORB gibi yönelimli bir tanımlayıcı kullan.

**Hata 7: GPU süresini senkronizasyonsuz ölçmek.** Belirti: ağ 0,1 ms gibi gerçek dışı hızlı görünür. Neden: CUDA çağrıları eşzamansızdır; `time.perf_counter()` yalnız kuyruğa eklemeyi ölçer. Düzeltme: ısınma, her ölçümden sonra `torch.cuda.synchronize()`, tekrar ve medyan (kodda `sure_olc`).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 480×640 gri girdi için dedektör başlığının logit tensörü *X* hangi şekildedir?

a) 480×640×1

b) 60×80×64

c) 60×80×65

d) 120×160×65

**Soru 2.** Bir hücrenin logitleri (0, 0, …, 0, 5) (64 sıfır, "yok" kanalı 5). Isı haritasında bu hücrenin her pikseli yaklaşık kaçtır?

a) 1/(64 + *e*⁵) ≈ 0,0047

b) 1/64 ≈ 0,0156

c) *e*⁵/(64 + *e*⁵) ≈ 0,70

d) 0, çünkü "yok" kanalı kazandı

**Soru 3.** Homografik uyarlamada `m_i = f_θ (H_i (I))` ısı haritası orijinal koordinata nasıl getirilir?

a) `warpPerspective(m_i, H_i)`

b) `warpPerspective(m_i, inv(H_i))`

c) `warpPerspective(m_i, H_i.T)`

d) Gerekmez; ısı haritası homografiden bağımsızdır

**Soru 4.** Pozitif bir hücre çiftinde *d*ᵀ*d*′ = 0,9, negatif bir çiftte *d*ᵀ*d*′ = 0,5. `λ_d = 250`, *m*ₚ = 1, *m*ₙ = 0,2 ile iki `l_d` değeri nedir?

a) 0,1 ve 0,5

b) 25 ve 0

c) 0,1 ve 0,3

d) 25 ve 0,3

**Soru 5.** SP Tablo 4'te ORB en yüksek tekrarlanabilirliği (0,641) aldığı hâlde homografi doğruluğunda en geridedir. En iyi açıklama hangisidir?

a) ORB'nin tekrarlanabilirliği yanlış hesaplanmıştır

b) ORB nokta sayısı 1000'den azdır

c) ORB noktaları kümelenir; tekrar eden ama geometriyi zayıf kısıtlayan noktalar ve zayıf ikili tanımlayıcı homografiyi bozar

d) RANSAC Hamming uzaklığıyla çalışmaz

### Kendin yap

1. **Küçük MagicPoint'in parametresi.** SP Ek B, MagicPointS'in kanal dizisini 9-9-16-16-32-32-32-32-32 verir. İlk sekizi kodlayıcı (3×3 evrişimler, girdi 1 kanal), dokuzuncusu dedektör başlığının 3×3 evrişimi olsun; ardından 1×1 evrişim 65 kanal verir. Parametre sayısını hesapla ve SuperPoint'in dedektör yoluyla (kodlayıcı + dedektör başlığı) karşılaştır. **Cevap:**  *C*ₒᵤₜ*C*ᵢₙ·9 + *C*ₒᵤₜ: conv1a 9·1·9 + 9 = 90; conv1b 9·9·9 + 9 = 738; conv2a 16·9·9 + 16 = 1312; conv2b 16·16·9 + 16 = 2320; conv3a 32·16·9 + 32 = 4640; conv3b, conv4a, conv4b 32·32·9 + 32 = 9248 (×3). Kodlayıcı: 90 + 738 + 1312 + 2320 + 4640 + 27 744 = 36 844. Başlık: 9248 + (65·32 + 65) = 9248 + 2145 = 11 393. Toplam 48 237. SuperPoint dedektör yolu 628 032 + 311 873 = 939 905: yaklaşık 19,5 kat büyük. Ama SP Tablo 5'in büyük modeli SuperPoint değil, MagicPointL'dir. Ek B, onun dizisini 64-64-64-64-128-128-128-128-128 verir: başlık evrişimi 128 kanallıdır, SuperPoint'inki 256. Aynı yorumla MagicPointL: 628 032 + (128·128·9 + 128) + (65·128 + 65) = 628 032 + 147 584 + 8385 = 784 001; MagicPointS'in yaklaşık 16,3 katı. Tablo 5'e göre gürültüsüz mAP'leri hemen hemen aynıdır (MagicPointS 0,980, MagicPointL 0,979); gürültüde küçük model geride kalır (0,939 ve 0,971). Bu sayım, makaledeki dizinin yorumuna dayanır; makale başlık katmanını ayrıca yazmaz.
2. **8'in katı olmayan görüntü.** 500×700 bir kare geliyor. (a) Kırpma ve doldurma ile hangi boyutlar elde edilir? (b) Doldurulmuş boyutta `H_c`, `W_c`, *S* matrisinin eleman sayısı ve 1. bölümdeki alıcı alan nedir? **Cevap:**  (a) 500 = 8·62 + 4, 700 = 8·87 + 4. Kırpma: 496×696 (her eksende 4 piksel at; ortalamak için 2'şer). Doldurma: 504×704 (4'er piksel ekle). (b) Doldurmada `H_c = 63`, `W_c = 88`, `H_c W_c = 5544`; *S* ve *D*ᵀ*D*′ matrisleri 5544² = 30 735 936 eleman. float32'de her biri yaklaşık 123 MB; eğitimde neden 240×320 (1200 hücre, 1,44 milyon eleman) kullanıldığını açıklar. Alıcı alan görüntü boyutuna bağlı değildir: 84 piksel. Kırpmada noktaların koordinatına kırpma ofsetini geri ekle.
3. **Geçerli piksel sayımı.** *N*ₕ = 4. Bir piksel üç çarpıtmada görülüyor ve geri çarpıtılmış skorları 0,6; 0; 0,3. Dördüncü çarpıtmanın yaması bu pikseli içermiyor. (a) Eşitlik (10)'un düz ortalamasıyla ve (b) kodumuzun geçerli sayıya bölmesiyle skor kaçtır? Eşik 0,25 ise hangisi pikseli tutar? Kenar ve merkez pikselleri için bunun anlamı nedir? **Cevap:**  (a) (0,6 + 0 + 0,3 + 0)/4 = 0,225: eşiğin altında, atılır. (b) (0,6 + 0 + 0,3)/3 = 0,3: eşiğin üstünde, kalır. Merkez pikselleri hemen her yamada görülür; iki yöntem aynı sonucu verir. Kenar pikselleri daha az yamada görülür; düz ortalama onları sistematik olarak küçültür ve sözde etiket kenarlarda seyrekleşir. Geçerli sayıya bölmek bu yanlılığı kaldırır; ama az görülen pikselin ortalaması daha gürültülüdür. Uygulamada çok az görülen pikseller (ör. 5'ten az) ayrıca atılabilir. `homografik_uyarlama` işlevinde `say` dizisiyle dene.

**Yazı fikri.** Başlık: "Etiketsiz köşe öğrenmek: SuperPoint'in homografik uyarlaması bir gözetim kamerasında". Üç şekil: (1) öz-denetimin üç adımı (Şekil 1), (2) 65 kanal ve derinlikten uzaya (Şekil 3), (3) *N*ₕ ile tekrarlanabilirlik ve Harris'le karşılaştırma (Şekil 6).

## Konu 2: Öğrenilmiş eşleme: SuperGlue ve LightGlue

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 4.3, Konu 1](0009-sift-olcek-uzayi-ve-tanimlayici.html)): Lowe oran testi ve karşılıklı denetim neyi süzer? İkisi birlikte bile hangi hatayı önleyemez?

**Soru 2.** Soru 2 ([Konu 1](0026-superpoint.html)): SuperPoint tanımlayıcısı kaç boyutlu ve hangi normdadır? İki tanımlayıcının iç çarpımı ile L2 uzaklığı arasındaki bağ nedir?

**Soru 3.** Soru 3 ([Ders 4.4](0016-esas-matris-ve-goreli-poz.html)): eşleşmelerden göreli poz nasıl bulunur? `recoverPose` dört çözümden birini nasıl seçer?

### Neden gerekli

Klasik hat dört adımdır: nokta bul, tanımlayıcı çıkar, en yakın komşuyla eşle, RANSAC ile aykırıları at (Ders 4.3). Eşleme adımı en zayıf halkadır:

- **Bağımsız karar.** En yakın komşu her noktaya ayrı karar verir. "Sol komşum şu noktaya gitti, ben de onun yanına gitmeliyim" diyemez.
- **Bire bir kısıt yok.** İki nokta aynı noktaya eşlenebilir. Karşılıklı denetim bunu sert biçimde keser ve doğru eşleşmeleri de atar.
- **"Eşi yok" kavramı yok.** Örtülen ya da tekrarlanamayan noktanın da bir en yakın komşusu vardır. Eşik elle seçilir.
- **RANSAC'ın yükü.** Aykırı oranı 1 − *w* büyüdükçe gereken yineleme *N* = ln(1 − *p*)/ln(1 − *w*ˢ) hızla artar (Ders 4.3).

SuperGlue (2020) eşlemeyi öğrenilen bir ara katman (middle-end) yapar: iki görüntünün bütün noktaları birbirine bakar, sonra bir optimal taşıma problemi kısmi atamayı çözer (SG §1, Şekil 1). LightGlue (2023) aynı fikri daha hızlı, daha kolay eğitilen ve kolay çiftte daha az hesap yapan bir ağa çevirir. Bugün SfM (Ders 4.5), SLAM (Ders 4.5) ve görsel konumlamada SuperPoint + LightGlue ikilisi yaygın bir varsayılandır. Bu derste kamera karesi yerine OpenCV örnek görüntüsü (`building.jpg`, `graf1/3.png`) ve TUM RGB-D kareleri kullanılır.

### Sezgi

İnsan iki fotoğrafta belirsiz bir noktayı eşlerken gözünü iki görüntü arasında gezdirir. Önce aday noktalara bakar. Sonra çevredeki belirgin noktaları (bir köşe, bir tabela) bulur ve "bu pencere tabelanın iki sağındaki" diye bağlam kurar (SG §3.1). Öz-dikkat (self-attention) bu "kendi görüntümdeki komşulara bak" adımıdır. Çapraz dikkat (cross-attention) "öteki görüntüde bana benzeyenlere bak" adımıdır. Katmanlar sırayla tekrarlanır; her tekrarda tanımlayıcı bağlamla zenginleşir.

İkinci sezgi atamadır. Her noktanın öteki görüntüde *en fazla bir* eşi vardır; bazı noktaların hiç eşi yoktur. Bu bir "kısmi atama"dır. SuperGlue her iki tarafa birer "çöp kutusu" (dustbin) ekler: eşi olmayan nokta oraya gider. Sonra satır ve sütun toplamlarını sırayla düzelten Sinkhorn yinelemesi, puan matrisini bu kısıtlara uyan yumuşak bir atamaya çevirir.

Üçüncü sezgi hızdır. Kolay bir çiftte (ardışık video kareleri) birkaç katmandan sonra karar bellidir; dokuz katmanın hepsini koşmak boşa hesaptır. Örtüşmeyen bölgedeki noktalar da erkenden "eşim yok" diye bellidir; onları sonraki katmanlara taşımak boşa hesaptır. LightGlue her katmanda bu iki soruyu sorar: "durayım mı?" ve "kimi atayım?"

![SuperGlue ve LightGlue mimarilerinin karşılaştırması](gorsel/k2-sek-01.png)

*Şekil 1. Üstte SuperGlue: mutlak konum yalnız girişte tanımlayıcıya eklenir; dokuz öz + çapraz çiftinden (18 dikkat katmanı) sonra puan matrisi dustbin ile genişletilir ve 100 Sinkhorn yinelemesiyle kısmi atamaya çevrilir (SG Şekil 3). Altta LightGlue: konum her öz-dikkat biriminde göreli olarak (döner kodlama) kullanılır; her katmandan sonra güven sınıflayıcısı durma kararını verir, eşleşemeyecek noktalar budanır; atama tek geçişte benzerlik ve eşleşebilirlikten kurulur (LG Şekil 3).*

### Matematik: adım adım

Gösterim. İki görüntü A ve B. A'da *M*, B'de *N* nokta; dizinler `A = {1, …, M}`, `B = {1, …, N}`. Nokta *i*'nin konumu *p*ᵢ, tanımlayıcısı `d_i ∈ R^D`, *D* = 256. `1_M`: *M* tane 1'den oluşan sütun. ln doğal logaritmadır. Katman sayısı makalelerdeki gibi *L* = 9, katman dizini ℓ. Dizinin gösterim kuralı katman sayısına *M* der; burada *M* nokta sayısıdır. Bu yüzden yalnız bu derste katman sayısı *L* olur ve kayıp için simge yerine "kayıp" sözcüğü yazılır. Kaynaklar: SuperGlue (SG) ve LightGlue (LG) makaleleri; denklem numaraları makalelerinkidir.

#### 1. Dikkat formülü: tek paragraf hatırlatma

Sorgu-anahtar-değer dikkati (query-key-value attention) bir kümeden ağırlıklı ortalama alır. Sorgular `Q ∈ R^(n×d_k)`, anahtarlar `K ∈ R^(m×d_k)`, değerler `V ∈ R^(m×d_v)`:

![Formül: \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V,](gorsel/k2-form-01.png)

softmax her satırda ayrı alınır; satır *i*, sorgu *i*'nin *m* öğeye dağıttığı ağırlıklardır ve toplamı 1'dir. *Q*, *K*, *V* aynı kümeden gelirse öz-dikkat, *Q* bir kümeden *K*, *V* başka kümeden gelirse çapraz dikkattir. Çok başlı dikkat bu işlemi *h* ayrı izdüşümde yapar ve sonuçları birleştirir. Bu derste dikkat kara kutu olarak kullanılır; türetme ve ayrıntı [Aşama 5, Ders 0008](../../asama-5/lessons/0008-oz-dikkat-ve-vit.html) ve [Aşama 7, Ders 0003](../../asama-7/lessons/0003-gomme-ve-olcekli-nokta-carpimi-dikkat.html)-[0004](../../asama-7/lessons/0004-cok-basli-dikkat-ve-maskeleme.html)'tedir. Önemli tek özellik: dikkat, sıralamaya eşdeğişkendir (permütasyona eşdeğişken): girdi sırası değişirse çıktı da aynı biçimde yer değiştirir (SG §3.4).

#### 2. En yakın komşunun sınırı ve bağlamsal eşleme

**En yakın komşu.** Her `i ∈ A` için *j*\*(*i*) = arg maxⱼ *d*ᵢᵀ*d*ⱼ. Karar yalnız *d*ᵢ'ye ve B'nin tanımlayıcılarına bağlıdır; A'nın öteki noktaları karara girmez. Sınırlar:

![Türetme kartı: 2. En yakın komşunun sınırı ve bağlamsal eşleme](gorsel/k2-tur-01.png)

*Türetme kartı: En yakın komşunun sınırı ve bağlamsal eşleme (adımlar numaralı).*

**Atama problemi olarak eşleme** (SG §3.2). Her çift için bir puan *S*ᵢⱼ olsun. Eşlemeyi bir matris *P* ∈ {0, 1}ᴹˣᴺ ile yaz: *P*ᵢⱼ = 1 ise *i* ile *j* eşleşir. Fiziksel kısıt: her nokta en fazla bir kez eşleşir (SG (1), yumuşak biçimde *P* ∈ [0, 1]ᴹˣᴺ):

![Formül: P\,\mathbf 1_N \le \mathbf 1_M, \qquad P^\top\mathbf 1_M \le \mathbf 1_N.](gorsel/k2-form-02.png)

Amaç `Σ_(i,j) S_ij P_ij`'yi bu kısıtlar altında en büyük yapmaktır. Bu doğrusal atama problemidir. Burada kararlar birbirine bağlıdır: *i* bir *j*'yi alırsa öteki noktalar o *j*'yi alamaz. "Bağlamsal eşleme" iki yerden gelir: (1) *S*ᵢⱼ, komşulara bakan bir ağla hesaplanır (3. bölüm); (2) atama, bütün çiftleri birlikte çözer (4-5. bölüm).

> **Sonuç: sorun.** En yakın komşu her noktaya tek başına karar verir; bire bir kısıt ve "eşi yok" kararı dışarıdan eklenir. Eşlemeyi kısmi atama problemi olarak yazmak ve puanı bağlamla hesaplamak bu iki boşluğu kapatır.

#### 3. SuperGlue: konum kodlayıcı, öz ve çapraz dikkat

**Girdi.** SuperGlue'da konum *p*ᵢ = (*x*, *y*, *c*)ᵢ: görüntü koordinatı ve tespit güveni (SG §3). Koordinatlar görüntünün büyük kenarına bölünerek normalleştirilir (SG Ek E).

![Türetme kartı: 3. SuperGlue: konum kodlayıcı, öz ve çapraz dikkat](gorsel/k2-tur-02.png)

*Türetme kartı: SuperGlue: konum kodlayıcı, öz ve çapraz dikkat (adımlar numaralı).*

**Boyutlar** (SG §4): *D* = 256, *L* = 9 katman, 4 baş, *T* = 100 Sinkhorn yinelemesi, 12 milyon parametre. SG Ek C: toplam 18 dikkat katmanı (9 öz + 9 çapraz, katman başına 0,66M parametre); §4'teki *L* = 9, öz + çapraz çiftlerinin sayısıdır. Yani SuperGlue, LightGlue ile aynı derinliktedir (LightGlue: 9 katman × öz + çapraz); GTX 1080'de iç mekân çiftinde ortalama 69 ms.

**Neden çapraz dikkat?** SG §5.4 ablasyonunda çapraz dikkat kaldırılınca (aynı parametre sayısıyla yalnız öz-dikkat) ağ ikiz (Siamese) bir ağa döner: her görüntü ötekini görmeden işlenir. Belirsiz noktayı çözen bilgi, öteki görüntüde hangi adayların olduğudur; onu yalnız çapraz dikkat taşır.

> **Sonuç: SuperGlue ağı.** *x*⁽⁰⁾ = *d* + MLP(*p*); 9 öz + 9 çapraz = 18 dikkat katmanı, sırayla öz ve çapraz, artık güncelleme *x* ← *x* + MLP([*x*‖ *m*]); sonda *S*ᵢⱼ = ⟨*f*ᵢᴬ, *f*ⱼᴮ⟩.

#### 4. Kısmi atama ve "eşleşme yok" kutusu

**Genişletme** (SG (8)). *S*'ye bir satır ve bir sütun eklenir; hepsi tek bir öğrenilen sayı *z* ile doldurulur:

![Formül: \bar S_{i,N+1} = \bar S_{M+1,j} = \bar S_{M+1,N+1} = z, \qquad \bar S \in \mathbb R^{(M+1)\times(N+1)}.](gorsel/k2-form-03.png)

**Kenar toplamları** (SG (9)). A'daki her nokta ya bir B noktasına ya da B'nin kutusuna gider: satır toplamı 1. A'nın kutusu (satır *M* + 1) ise B'nin her noktasını alabilir: kapasitesi *N*. Simetrik olarak B için de aynı:

![Formül: \bar P\,\mathbf 1_{N+1} = a, \quad \bar P^\top\mathbf 1_{M+1} = b, \qquad a = \begin{pmatrix}\mathbf 1_M \\ N\end{pmatrix}, \; b = \begin{pmatrix}\mathbf 1_N \\ M\end{pmatrix}.](gorsel/k2-form-04.png)

**Toplam kütle tutarlı mı?** **1**ᵀ*a* = *M* + *N* = **1**ᵀ*b*. Eşit olmasaydı *P̄* bulunamazdı (satır toplamlarının toplamı sütun toplamlarının toplamına eşittir).

**Önerme: dustbin puanı ne anlama gelir?** *P̄* tam sayı değerli olsun (gerçek bloklar 0-1, köşe *k*) ve *k* tane gerçek eşleşme içersin. O zaman toplam puan

![Formül: \sum_{i,j}\bar S_{ij}\bar P_{ij} = \sum_{(i,j)\text{ eşleşmiş}} S_{ij} + z\,(M + N - k).](gorsel/k2-form-05.png)

**İspat.**

![Türetme kartı: 4. Kısmi atama ve "eşleşme yok" kutusu](gorsel/k2-tur-03.png)

*Türetme kartı: Kısmi atama ve "eşleşme yok" kutusu (adımlar numaralı).*

**Yorum.** Bir eşleşme eklemek *k*'yi 1 artırır ve puanı *S*ᵢⱼ − *z* kadar değiştirir. Yani *bir çift ancak puanı *z*'den büyükse eşleşmeye değer* (kısıtlar izin verdiği sürece). *z* öğrenilen bir eşiktir; elle seçilen oran testi eşiğinin yerini alır.

> **Sonuç: dustbin.** *S̄*: *S* + *z* dolu bir satır ve sütun. Kenarlar `a = (1_M, N)`, `b = (1_N, M)`. Tam sayı atamada puan Σ *S*ᵢⱼ + *z*(*M* + *N* − *k*): her eşleşme *S*ᵢⱼ − *z* kazandırır.

![Dustbin ile genişletilmiş atama matrisi ve LightGlue'nun eşleşebilirlik çarpanları](gorsel/k2-sek-02.png)

*Şekil 2. Elle örneğin iki ataması (S = [[3, 0], [0, 2], [1, 1]]). Solda SuperGlue: dustbin satırı ve sütunu (turuncu) ile genişletilmiş P̄; satır ve sütun toplamları Sinkhorn ile tam tutar. Yeşil hücreler seçilen eşleşmeler. A2'nin kutu olasılığı (0,554) eşleşme olasılığından büyük; seçim kutular atılarak yapılır. Sağda LightGlue: kutu yerine nokta başına 1 − σ (mavi); satır toplamı σ ile sınırlıdır, yineleme gerekmez.*

#### 5. Optimal taşıma, entropi ve Sinkhorn yinelemesi

SG §3.2 "çözüm, *a* ve *b* ayrık dağılımları arasında *S̄* puanlı optimal taşımadır; entropi düzenlileştirmeli biçimi Sinkhorn algoritmasıyla çözülür" der ve formülü vermez. Türetmeyi burada tam yapıyoruz. Varsayımlar: *a*ᵢ > 0, *b*ⱼ > 0, Σ *a* = Σ *b*, *S̄* sonlu, *ε* > 0.

**Problem.** Uygun küme *U*(*a*, *b*) = {*P̄* ≥ 0: *P̄***1** = *a*, *P̄*ᵀ**1** = *b*}. Entropili amaç:

![Formül: \max_{\bar P \in U(a,b)} \;\; \sum_{i,j}\bar S_{ij}\bar P_{ij} \;-\; \varepsilon\sum_{i,j}\bar P_{ij}\big(\ln\bar P_{ij} - 1\big).](gorsel/k2-form-06.png)

İkinci terim −*ε* Σ *P* ln *P* entropidir (+*ε* Σ *P* sabit bir kayma; Σ *P* = *M* + *N* sabittir). *P* ln *P* kesin dışbükey olduğundan amaç kesin içbükeydir: en fazla bir en iyi nokta vardır. SuperGlue *ε* = 1 kullanır (SG §3.2: exp(*S̄*) normalleştirilir); ölçek ağın puan büyüklüğüne bırakılır.

![Türetme kartı: 5. Optimal taşıma, entropi ve Sinkhorn yinelemesi](gorsel/k2-tur-04.png)

*Türetme kartı: Optimal taşıma, entropi ve Sinkhorn yinelemesi (adımlar numaralı).*

**Log uzayı.** `K_ij = e^(S̄_ij/ε)` büyük puanda taşar (*e*¹⁰⁰). *f*, *g* ile yaz (işareti çevirip *ε*'a bölerek *f* ← −*f*/*ε*, *g* ← −*g*/*ε*; böylece ln *P̄*ᵢⱼ = *S̄*ᵢⱼ/*ε* + *f*ᵢ + *g*ⱼ):

![Formül: f_i \leftarrow \ln a_i - \operatorname{logsumexp}_j\big(\bar S_{ij}/\varepsilon + g_j\big), \qquad g_j \leftarrow \ln b_j - \operatorname{logsumexp}_i\big(\bar S_{ij}/\varepsilon + f_i\big).](gorsel/k2-form-07.png)

`logsumexp_j (x_j) = m + ln Σ_j e^(x_j−m)`, *m* = maxⱼ *x*ⱼ: en büyük üs 0 olur, taşma olmaz. Bu, softmax'ın sayısal kararlı yazımıyla aynı hiledir ([Aşama 3, Ders 0007](../../asama-3/lessons/0007-softmax-capraz-entropi-gradyani.html)). Kaynak notunun uyarısı da budur: Sinkhorn log uzayında yapılır.

**Önerme: her yarım adım ikili amacı artırır.** İkili fonksiyon (2. adımdaki *P̄*'yi *ℒ*'ye koyarak; log biçimli *f*, *g* ile):

![Formül: D(f, g) = \varepsilon\Big(\sum_i f_ia_i + \sum_j g_jb_j - \sum_{ij} e^{\bar S_{ij}/\varepsilon + f_i + g_j}\Big).](gorsel/k2-form-08.png)

![Türetme kartı: 5. Optimal taşıma, entropi ve Sinkhorn yinelemesi](gorsel/k2-tur-05.png)

*Türetme kartı: Optimal taşıma, entropi ve Sinkhorn yinelemesi (adımlar numaralı).*

**Önerme: *ε* → 0 iken doğrusal atama.** Amaç *ε*'a bölünürse Σ *S̄P̄*/*ε* − Σ *P*(ln *P* − 1) olur; *ε* küçüldükçe entropi teriminin payı sıfıra gider ve çözüm doğrusal programın (en büyük Σ *S̄P̄*) çözümüne yaklaşır. *a*, *b* tam sayı olduğunda bu doğrusal programın köşe çözümü 0-1 değerlidir (ulaştırma matrisinin tam tek modüllüğü); yani 4. bölümün tam sayı kısmi ataması. Macar algoritması (Hungarian) aynı problemi kesin çözer; Sinkhorn onun türevlenebilir, yumuşak sürümüdür (SG §3.2). Kod bunu kaba kuvvetle doğrular.

**Maliyet.** Her yinelemede iki logsumexp: ≈ 2(*M* + 1)(*N* + 1) üstel. *T* = 100 ile ≈ 200 *MN*. SuperGlue bunu her çift için son katmanda bir kez yapar.

> **Sonuç: Sinkhorn.** Entropili optimal taşımanın çözümü ln *P̄*ᵢⱼ = *S̄*ᵢⱼ/*ε* + *f*ᵢ + *g*ⱼ. *f*: satır kenarını, *g*: sütun kenarını tutturur; sırayla güncelle. Her yarım adım ikili amacı tam en büyükler. *ε* → 0: Macar algoritmasının sonucu.

#### 6. SuperGlue kaybı ve eşleşme seçimi

**Etiketler** (SG §3.3, Ek E). Gerçek dönüşüm (homografi ya da poz + derinlik) ile her nokta öteki görüntüye izdüşürülür; *M*×*N* izdüşüm hatası matrisi kurulur. Satırında ve sütununda en küçük olan ve eşikten (homografi 3, iç mekân 5, dış mekân 3 piksel) küçük girişler gerçek eşleşmelerdir: `M`. Eşi olmayan noktalar `I ⊆ A`, `J ⊆ B`.

**Kayıp** (SG (10)): atamanın negatif log olabilirliği,

![Formül: \text{kayıp} = -\sum_{(i,j)\in\mathbb M}\ln\bar P_{ij} - \sum_{i\in\mathbb I}\ln\bar P_{i,N+1} - \sum_{j\in\mathbb J}\ln\bar P_{M+1,j}.](gorsel/k2-form-09.png)

Birinci terim doğru eşleşmeyi (geri çağırma), son iki terim doğru reddi (kesinlik) ödüllendirir. Gradyan Sinkhorn'un 100 yinelemesinden geri yayılır; yinelemeler türevlenebilir işlemlerdir (logsumexp, toplama).

**Seçim.** *T* yinelemeden sonra kutular atılır: `P = P̄_(1:M,1:N)`. Bir çift, satırında ve sütununda en büyükse (karşılıklı) ve *P*ᵢⱼ > 0,2 ise eşleşme kabul edilir. Makale (§4) yalnız 0,2 güven eşiğini verir; karşılıklı en büyük kuralı resmî SuperGlue kodundadır. §3.4 yalnız OT'nin karşılıklılığı yumuşak biçimde sağladığını söyler. Not: `P̄_(i,N+1)` "eşsiz olma olasılığı"dır; satır toplamı 1 olduğundan karşılaştırma ona göre değil, *P* içinde yapılır. Elle örnekte bu farkın sonucu görülecek.

#### 7. LightGlue: omurga ve dönen konum kodlaması

**Girdi** (LG §3). Konum *p*ᵢ = (*x*, *y*)ᵢ, görüntü boyutuyla normalleştirilir (bu derste *c* yoktur). Durum *x*ᵢ ← *d*ᵢ ile başlar; konum tanımlayıcıya *eklenmez*.

**Katman** (LG §3.1). Bir katman = bir öz-dikkat birimi + bir çapraz dikkat birimi. Birimin güncellemesi SuperGlue'nunkiyle aynı biçimdir (LG (1)): `x_i^I ← x_i^I + MLP([x_i^I | m_i^(I←S)])`, ileti `m_i^(I←S) = Σ_(j∈S) Softmax_(k∈S) (a_ik^IS)_jWx_j^S` (LG (2)). MLP: 2*d* gizli boyut, LayerNorm, GELU, (2*d* → *d*) izdüşüm (LG Ek C.1).

**Öz-dikkat puanı** (LG (3)): *a*ᵢⱼ = *q*ᵢᵀ*R*(*p*ⱼ − *p*ᵢ) *k*ⱼ. `R(·) ∈ R^(d×d)`, blok köşegen bir dönme matrisidir (LG (4)):

![Formül: R(p) = \begin{pmatrix}\hat R(b_1^\top p) & & 0\\ & \ddots & \\ 0 & & \hat R(b_{d/2}^\top p)\end{pmatrix}, \qquad \hat R(\theta) = \begin{pmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{pmatrix}.](gorsel/k2-form-10.png)

`b_k ∈ R^2` öğrenilen bir frekans vektörüdür. Uzay *d*/2 tane 2B alt uzaya bölünür; *k*. alt uzay *θ*ₖ = *b*ₖᵀ*p* açısı kadar döndürülür.

**Önerme: döndürülmüş sorgu ve anahtarın iç çarpımı yalnız *p*ⱼ − *p*ᵢ'ye bağlıdır.**

![Türetme kartı: 7. LightGlue: omurga ve dönen konum kodlaması](gorsel/k2-tur-06.png)

*Türetme kartı: LightGlue: omurga ve dönen konum kodlaması (adımlar numaralı).*

**Neden göreli?** LG §3.1: kamera görüntü düzleminde ötelenince, kameraya paralel bir düzlemdeki noktaların hepsi aynı miktarda kayar; aralarındaki uzaklık değişmez. Doğru kodlama mutlak konumu değil göreli konumu taşımalıdır. Ayrıca kodlama değere (*v*ⱼ) uygulanmaz; konum duruma sızmaz, her katmanda yeniden verilir. Kodlama bütün katmanlarda aynıdır; bir kez hesaplanıp önbelleğe alınır. SuperGlue'da konum yalnız girişte toplanıyordu ve ağ onu katmanlar boyunca "unutma" eğilimindeydi (LG §3.5).

**Kodda.** Resmî pakette (`lightglue/lightglue.py`) `LearnableFourierPositionalEncoding`: *W*ᵣ (2 → 32, sapmasız) açıları *θ* = *W*ᵣ*p* verir; cos *θ*, sin *θ* her biri iki kez tekrarlanır (64 = baş boyutu). `apply_cached_rotary_emb`: *t* cos *θ* + rotate\\_half(*t*) sin *θ*, `rotate_half` (*x*₁, *x*₂) → (−*x*₂, *x*₁). Bir çift için (*x*₁ cos *θ* − *x*₂ sin *θ*, *x*₂ cos *θ* + *x*₁ sin *θ*) = *R̂*(*θ*)(*x*₁, *x*₂)ᵀ. Koordinatlar en-boy oranı korunarak [−1, 1]'e çekilir (LG Ek C.1; `normalize_keypoints`: merkezden çıkar, büyük kenarın yarısına böl).

**Çapraz dikkat** (LG (5)). Her noktaya yalnız bir anahtar *k*ᵢ hesaplanır, sorgu ayrı değildir: `a_ij^IS = k_i^IT k_j^S = a_ji^SI`. Benzerlik matrisi bir kez hesaplanır; A→B iletisi satır softmax'ıyla, B→A iletisi sütun softmax'ıyla alınır (çift yönlü dikkat). *O*(*NMd*)'lik en pahalı adım yarıya iner. Görüntüler arası göreli konum anlamsız olduğundan çapraz dikkatte konum kodlaması yoktur.

> **Sonuç: omurga.** *a*ᵢⱼ = *q*ᵢᵀ*R*(*p*ⱼ − *p*ᵢ)*k*ⱼ, *R*(*p*ᵢ)ᵀ*R*(*p*ⱼ) = *R*(*p*ⱼ − *p*ᵢ): döner kodlama göreli konumu her öz-dikkatte verir. Çapraz dikkatte tek anahtar, simetrik puan, konum yok.

#### 8. LightGlue: eşleşebilirlik ve benzerlikten atama

Hafif başlık herhangi bir katmandan sonra çalışabilir (LG §3.2):

![Türetme kartı: 8. LightGlue: eşleşebilirlik ve benzerlikten atama](gorsel/k2-tur-07.png)

*Türetme kartı: LightGlue: eşleşebilirlik ve benzerlikten atama (adımlar numaralı).*

**Önerme: *P* kısmi atama kısıtını (SG (1)) sağlar.** Σⱼ *P*ᵢⱼ ≤ *σ*ᵢᴬ ≤ 1.

![Türetme kartı: 8. LightGlue: eşleşebilirlik ve benzerlikten atama](gorsel/k2-tur-08.png)

*Türetme kartı: LightGlue: eşleşebilirlik ve benzerlikten atama (adımlar numaralı).*

**Kodda log biçim.** `sigmoid_log_double_softmax` (*M* + 1)×(*N* + 1) bir log matrisi döndürür: iç blok ln *P*ᵢⱼ; son sütun ln(1 − *σ*ᵢᴬ), son satır ln(1 − *σ*ⱼᴮ) (ln sigmoid(−*z*) = ln(1 − sigmoid(*z*))). Dustbin yine vardır ama artık öğrenilen tek bir *z* değil, nokta başına 1 − *σ*'dır ve benzerliği etkilemez.

**Neden dustbin değil?** LG §3.5: SuperGlue'nun dustbin'i bütün noktaların benzerlik puanlarını birbirine dolar (bir satırı normalleştirmek dustbin'i de içerir) ve eğitim dinamiğini bozar. LightGlue benzerlik ile eşleşebilirliği ayırır; gradyanlar daha temizdir.

> **Sonuç: atama başlığı.** *P* = *σ*ᴬ*σ*ᴮ· satır softmax · sütun softmax; Σⱼ *P*ᵢⱼ ≤ *σ*ᵢ. Seçim: karşılıklı en büyük ve *P* > 0,1. Tek geçiş, *O*(*MN*).

#### 9. Uyarlamalı derinlik: güven sınıflayıcısı ve erken çıkış

![Türetme kartı: 9. Uyarlamalı derinlik: güven sınıflayıcısı ve erken çıkış](gorsel/k2-tur-09.png)

*Türetme kartı: Uyarlamalı derinlik: güven sınıflayıcısı ve erken çıkış (adımlar numaralı).*

#### 10. Uyarlamalı genişlik: eşleşemeyecek noktaların budanması

![Türetme kartı: 10. Uyarlamalı genişlik: eşleşemeyecek noktaların budanması](gorsel/k2-tur-10.png)

*Türetme kartı: Uyarlamalı genişlik: eşleşemeyecek noktaların budanması (adımlar numaralı, sonuç kutusu en altta).*

#### 11. Sinkhorn'un kaldırılması ve hız kazancı

LG §3.5 üç farkı sayar:

![Türetme kartı: 11. Sinkhorn'un kaldırılması ve hız kazancı](gorsel/k2-tur-11.png)

*Türetme kartı: Sinkhorn'un kaldırılması ve hız kazancı (adımlar numaralı).*

#### 12. Eğitim reçetesi

**Kayıp** (LG (11)), her katmanda, katmanlar üzerinden ortalama:

![Formül: \text{kayıp} = -\frac{1}{L}\sum_{\ell}\left(\frac{1}{|\mathbb M|}\sum_{(i,j)\in\mathbb M}\ln{}^\ell P_{ij} + \frac{1}{2|\bar{\mathbb A}|}\sum_{i\in\bar{\mathbb A}}\ln\big(1 - {}^\ell\sigma^A_i\big) + \frac{1}{2|\bar{\mathbb B}|}\sum_{j\in\bar{\mathbb B}}\ln\big(1 - {}^\ell\sigma^B_j\big)\right).](gorsel/k2-form-11.png)

Pozitif ve negatif etiketler dengelenir (her terim kendi sayısına bölünür). `Ā`, `B̄`: eşleşmez etiketli noktalar.

![Türetme kartı: 12. Eğitim reçetesi](gorsel/k2-tur-12.png)

*Türetme kartı: Eğitim reçetesi (adımlar numaralı).*

Eğitimin ayrıntılı optimizasyon tarafı (AdamW, öğrenme oranı çizelgesi, karışık duyarlık) Aşama 3'ün konusudur; burada tekrar edilmez.

#### 13. Hız-doğruluk ayarları

![Tablo](gorsel/k2-tab-01.png)

Paket README'si en yüksek doğruluk için `max_num_keypoints=None`, `depth_confidence=-1`, `width_confidence=-1`; daha çok hız için 1024 nokta, 0,9 ve 0,95 önerir.

#### 14. Yoğun eşleyicilere gönderme: LoFTR (2021)

SuperGlue ve LightGlue seyrek eşleyicidir: önce nokta bulunur, sonra eşlenir. Nokta bulunamayan dokusuz bölgede eşleşme de olmaz. LoFTR (2021) dedektörsüz (detector-free) yoğun bir eşleyicidir: noktayı önceden seçmez, öznitelik haritası üstünde eşleme yapar. LoFTR makalesi bu dersin kaynak listesinde yoktur; mimarisini burada anlatmıyoruz. Yalnız LG'nin ölçtüğü sonuçları aktarıyoruz: LG Tablo 1 (HPatches) LightGlue 5 piksel AUC'de LoFTR'den iyi; LG Tablo 2 (MegaDepth-1500) sıradan RANSAC ile yoğun eşleyiciler (LoFTR, MatchFormer, ASpanFormer) poz AUC'sinde daha iyi, LO-RANSAC ile LightGlue LoFTR ve MatchFormer'ı geçer, ASpanFormer yine en iyisidir; LG Tablo 8'de süre LoFTR 181 ms, SuperPoint + LightGlue 44,2 ms. Yoğun eşlemenin uç noktası olan DUSt3R/MASt3R Ders 4.7'dedir.

#### 15. SuperPoint + LightGlue ve RANSAC ile poz kestirimi hattı

![Türetme kartı: 15. SuperPoint + LightGlue ve RANSAC ile poz kestirimi hattı](gorsel/k2-tur-13.png)

*Türetme kartı: SuperPoint + LightGlue ve RANSAC ile poz kestirimi hattı (adımlar numaralı).*

Yer gerçeği: TUM verisi kamera pozunu dünya çerçevesinde verir: `X_w = R_k X_k + t_k`. Kamera 1'den 2'ye: *X*₂ = *R*₂ᵀ(*R*₁*X*₁ + *t*₁ − *t*₂), yani *R*₂₁ = *R*₂ᵀ*R*₁, *t*₂₁ = *R*₂ᵀ(*t*₁ − *t*₂). `recoverPose` da *x*₂ = *Rx*₁ + *t* kuralını kullanır (Ders 4.4).

### Elle örnek: 3 × 2 noktada Sinkhorn ve LightGlue ataması

A'da 3 nokta, B'de 2 nokta. Puanlar ve dustbin puanı:

![Formül: S = \begin{pmatrix} 3 & 0 \\ 0 & 2 \\ 1 & 1 \end{pmatrix}, \qquad z = 1, \qquad \varepsilon = 1.](gorsel/k2-form-12.png)

Beklenti: A1↔B1 (puan 3), A2↔B2 (puan 2); A3'ün iki adaya puanı eşit ve *z*'den büyük değil: eşsiz.

#### Adım 1: kaba kuvvet en iyi kısmi atama

4. bölümün formülü: puan = Σ *S*ᵢⱼ + *z*(*M* + *N* − *k*), *M* + *N* = 5.

- *k* = 0: 0 + 5 = 5.
- *k* = 1: en iyisi A1-B1: 3 + 4 = 7.
- *k* = 2: A1-B1, A2-B2: 3 + 2 + 3 = 8; A1-B1, A3-B2: 3 + 1 + 3 = 7; A3-B1, A2-B2: 1 + 2 + 3 = 6.

En iyi: {(*A*1, *B*1), (*A*2, *B*2)}, puan 8. A2-B2 eklemek *S*₂₂ − *z* = 2 − 1 = 1 kazandırır; A3-B2 eklemek 1 − 1 = 0 kazandırır (eşitlik, eklense de eklenmese de aynı); ama B2 dolu olduğu için A3 dışarıda kalır.

#### Adım 2: genişletilmiş matris ve kenarlar

![Formül: \bar S = \begin{pmatrix} 3 & 0 & 1 \\ 0 & 2 & 1 \\ 1 & 1 & 1 \\ 1 & 1 & 1 \end{pmatrix}, \quad a = (1, 1, 1, 2), \quad b = (1, 1, 3).](gorsel/k2-form-13.png)

*a*'nın son elemanı *N* = 2, *b*'nin son elemanı *M* = 3. Toplam kütle Σ *a* = 5 = Σ *b*. `K = e^(S̄)`: *e*³ = 20,085537, *e*² = 7,389056, *e*¹ = 2,718282, *e*⁰ = 1.

#### Adım 3: birinci yineleme

- *v* = (1, 1, 1). *Kv* = satır toplamları: 20,085537 + 1 + 2,718282 = 23,803819; 1 + 7,389056 + 2,718282 = 11,107338; 3·2,718282 = 8,154845 (iki kez).
- `u = a ⊘ Kv`: 1/23,803819 = 0,042010; 1/11,107338 = 0,090031; 1/8,154845 = 0,122626; 2/8,154845 = 0,245253.
- *K*ᵀ*u*, sütun 1: 20,085537·0,042010 + 1·0,090031 + 2,718282·(0,122626 + 0,245253) = 0,843795 + 0,090031 + 1,000000 = 1,933825. Sütun 2: 0,042010 + 7,389056·0,090031 + 1,000000 = 1,707251. Sütun 3: 2,718282·(0,042010 + 0,090031 + 0,122626 + 0,245253) = 2,718282·0,499920 = 1,358924.
- `v = b ⊘ Kᵀu`: 1/1,933825 = 0,517110; 1/1,707251 = 0,585737; 3/1,358924 = 2,207630.
- Bu anda sütun toplamları tam (1, 1, 3) (son yarım adım sütunu tutturdu). Satır toplamları (0,713042; 0,976482; 1,103492; 2,206984): satır kenarı bozuldu. Örneğin satır 1: *u*₁(*K*₁₁*v*₁ + *K*₁₂*v*₂ + *K*₁₃*v*₃) = 0,042010 (10,386428 + 0,585737 + 6,000959) = 0,713.

#### Adım 4: ikinci yineleme ve yakınsama

- *Kv* = (16,973124; 10,846112; 8,998807; 8,998807); *u* = (0,058917; 0,092199; 0,111126; 0,222252).
- *K*ᵀ*u* = (2,181786; 1,646394; 1,316989); *v* = (0,458340; 0,607388; 2,277924).
- Satır toplamları (0,942987; 1,026949; 1,010021; 2,020043): en büyük hata 0,287'den 0,057'ye indi.
- *T* = 100'de (log uzayı) hata 2,2×10⁻¹⁶:

![Formül: \bar P = \begin{pmatrix} 0{,}564788 & 0{,}039344 & 0{,}395868 \\ 0{,}039344 & 0{,}406763 & 0{,}553893 \\ 0{,}131956 & 0{,}184631 & 0{,}683413 \\ 0{,}263912 & 0{,}369262 & 1{,}366826 \end{pmatrix}.](gorsel/k2-form-14.png)

Denetim: satır 2 toplamı 0,039344 + 0,406763 + 0,553893 = 1,000000; sütun 3 toplamı 0,395868 + 0,553893 + 0,683413 + 1,366826 = 3,000000.

#### Adım 5: eşleşme seçimi ve dikkat edilecek nokta

- Kutuları at: `P = P̄_(1:3,1:2)`. A1: satır en büyüğü B1 (0,5648); B1 sütununun en büyüğü A1. Karşılıklı ve 0,5648 > 0,2: eşleşme.
- A2: B2 (0,4068); B2 sütunu (0,0393; 0,4068; 0,1846), en büyük A2: eşleşme.
- A3: satır en büyüğü B2 (0,1846) ama B2'nin en büyüğü A2: karşılıklı değil, eşsiz.
- Sonuç: {(*A*1, *B*1), (*A*2, *B*2)}, kaba kuvvetle aynı.
- **Dikkat.** A2'nin eşsiz olma olasılığı `P̄_(2,3) = 0,5539`, B2 ile eşleşme olasılığından (0,4068) büyük. Karar *P̄*'nin satır en büyüğüyle verilseydi A2 kutuya giderdi. *ε* = 1'de entropi atamayı bulanıklaştırır; *S*₂₂ − *z* = 1 küçük bir paydır. Eğitilmiş SuperGlue'nun puanları çok daha geniş aralıktadır. SuperGlue seçim kuralı (kutuları at, karşılıklı en büyük, > 0,2) bu yüzden önemlidir.
- *ε* = 0,1'de (yakınsamış, kenar hatası 10⁻¹²) `P ≈ [[0,99992, 0], [0, 0,98842], [0,00003, 0,00386]]`: tam atamaya uzaklık 0,0116, entropi bulanıklığıdır. *ε* = 0,02'de *P* 5 basamakta tam atamadır. 5. bölümün *ε* → 0 önermesi.
- Küçük *ε*'da Sinkhorn yavaş yakınsar: *ε* = 1'de 20 yineleme yeter, *ε* = 0,1'de ~100 000 gerekir. *ε* = 0,02'de 200 000 yinelemede bile kenar hatası 4×10⁻⁶; tam atamaya uzaklık 3×10⁻⁶ de bu yineleme kalıntısıdır, yineleme arttıkça iner.

#### Adım 6: aynı puanlarla LightGlue ataması

Eşleşebilirlik: *σ*ᴬ = (0,95; 0,90; 0,20), *σ*ᴮ = (0,95; 0,90).

- **Satır softmax** (her satır B üstünde): satır 1 (3, 0): *e*³/(*e*³ + 1) = 20,085537/21,085537 = 0,952574, öteki 0,047426. Satır 2 (0, 2): (0,119203; 0,880797). Satır 3 (1, 1): (0,5; 0,5).
- **Sütun softmax** (her sütun A üstünde): sütun 1 (3, 0, 1): payda 20,085537 + 1 + 2,718282 = 23,803819; (0,843795; 0,042010; 0,114195). Sütun 2 (0, 2, 1): payda 11,107338; (0,090031; 0,665241; 0,244728).
- *P*₁₁ = 0,95·0,95·0,952574·0,843795 = 0,9025·0,803777 = 0,725409.
- *P*₂₂ = 0,9·0,9·0,880797·0,665241 = 0,81·0,585942 = 0,474613.
- *P*₃₂ = 0,2·0,9·0,5·0,244728 = 0,022026; *P*₃₁ = 0,2·0,95·0,5·0,114195 = 0,010849.
- *P*₁₂ = 0,95·0,9·0,047426·0,090031 = 0,003651; *P*₂₁ = 0,9·0,95·0,119203·0,042010 = 0,004282.
- Seçim (*τ* = 0,1): *P*₁₁ ve *P*₂₂ karşılıklı en büyük ve > 0,1. A3'ün en büyüğü 0,022 < 0,1. Sonuç yine {(*A*1, *B*1), (*A*2, *B*2)}; yineleme yok.
- Kısıt denetimi (8. bölüm önermesi): satır 1 toplamı 0,725409 + 0,003651 = 0,729060 ≤ *σ*₁ᴬ = 0,95.
- Resmî pakette son sütun 1 − *σ*ᴬ = (0,05; 0,1; 0,8), son satır 1 − *σ*ᴮ = (0,05; 0,1).

#### Adım 7: dönen kodlama, tek alt uzay

*q* = (1, 2), *k* = (0,5; − 1), *θ*ᵢ = 0,3, *θ*ⱼ = 1,1. Sol taraf: *R̂*(0,3)*q* = (cos 0,3 − 2 sin 0,3; sin 0,3 + 2 cos 0,3) = (0,955336 − 0,591040; 0,295520 + 1,910673) = (0,364296; 2,206193). *R̂*(1,1)*k* = (0,5 cos 1,1 + sin 1,1; 0,5 sin 1,1 − cos 1,1) = (0,226798 + 0,891207; 0,445604 − 0,453596) = (1,118005; − 0,007992). İç çarpım 0,364296·1,118005 − 2,206193·0,007992 = 0,407284 − 0,017632 = 0,389652. Sağ taraf: *R̂*(0,8)*k* = (0,5 cos 0,8 + sin 0,8; 0,5 sin 0,8 − cos 0,8) = (0,348353 + 0,717356; 0,358678 − 0,696707) = (1,065709; − 0,338029); *q*ᵀ ile 1,065709 − 0,676058 = 0,389651. İki taraf eşit (son basamak yuvarlama).

![Tablo](gorsel/k2-tab-02.png)

### Kod: Sinkhorn, LightGlue ataması, poz hattı ve ms ölçümü

Dosya: `asama-4/kod/0027_superglue_lightglue.py`. Ortam: `asama-4/.venv-gpu`; Python 3.12, PyTorch 2.15.0+cu132, NumPy 2.5.4, OpenCV 5.1.0, kornia 0.9.2, Matplotlib 3.11.2, `lightglue` (resmî cvg/LightGlue deposu, düzenlenebilir kurulum). GPU: RTX 5070 Ti. Çalıştırma: `python araclar/gpu_calistir.py asama-4/.venv-gpu/Scripts/python.exe asama-4/kod/0027_superglue_lightglue.py` (tek GPU süreci; kilit bekler). Toplam süre 367,2 s (CPU başka işlerle yüklüyken; yüksüz makinede ~72 s), GPU tepe bellek 0,60 GB. Tohum sabit (`np.random.default_rng(0)`, `torch.manual_seed(0)`, `cv2.setRNGSeed(0)`). İlk çalıştırmada SuperPoint ve LightGlue ağırlıkları paketin GitHub sürümünden iner. Bu derste kamera karesi yerine OpenCV örnek görüntüleri (`building.jpg`, `graf1.png`, `graf3.png`) ve TUM RGB-D `fr1_xyz` kareleri kullanılır. Dosya yoksa kod indirme adresini yazdırıp durur. XFeat bu derste çalıştırılmadı (Konu 3'te ek yöntem).

**İşlevler.**

- `logsumexp(x, eksen)`: en büyüğü çıkararak kararlı ln Σ *e*ˣ (5. bölüm).
- `dustbin_ekle(S, z)`, `kenarlar(M, N)`: SG (8) ve (9).
- `sinkhorn_log(Sb, a, b, T, eps)`: 5. bölümün log uzayı güncellemeleri. Önce `f` (satır), sonra `g` (sütun). `kayit=True` her yinelemede satır kenarı hatasını ve ikili amacı saklar.
- `ikili_amac`: *D*(*f*, *g*) formülü.
- `en_iyi_kismi_atama(S, z)`: bütün kısmi eşlemeleri sayar; puan Σ *S* + *z*(*M* + *N* − *k*) (4. bölüm önermesi). Yalnız küçük örnek için.
- `atamadan_eslesme(P, M, N, esik)`: kutuları atar, karşılıklı en büyük ve eşik kuralı (SG §4: 0,2; LG: *τ* = 0,1).
- `lightglue_atama(S, sA, sB)`: LG (8) NumPy ile; `sigmoid_log_double_softmax` resmî işlevdir (log biçim, dustbin satırı ve sütunu ile).
- `olc(fn, isinma, tekrar, cuda)`: ısınma, `torch.cuda.synchronize()` ile sınırlanmış tekrar, medyan ms. GPU çağrıları zaman uyumsuzdur; senkronizasyonsuz ölçüm yalnız çekirdeği kuyruğa koyma süresini verir.
- `sinkhorn_torch`: aynı yineleme, GPU'da.
- `cikar(cikarici, img)`: `extract(…, resize=None)`. Varsayılan `resize=1024` görüntüyü büyük kenarı 1024 olacak biçimde yeniden boyutlar (graf1'i büyütür); burada asıl çözünürlük korunur. Noktalar özgün piksel koordinatındadır.
- `nn_karsilikli(f0, f1)`: tanımlayıcı iç çarpımı, iki yönde `argmax`, karşılıklı denetim.
- `rastgele_homografi`: dört köşeyi görüntü boyutunun %18'ine kadar oynatır; `getPerspectiveTransform`.
- `quat_R`, `poz_gt`, `aci`: TUM dörtlüsünden (quaternion) dönme matrisi; en yakın zaman damgalı yer gerçeği; dönme açısı arccos((tr*R* − 1)/2).

```
"""Ders 0027 — Öğrenilmiş eşleme: SuperGlue ve LightGlue.

Bölümler:
  1. Elle örnek: kısmi atama, dustbin ve log uzayında Sinkhorn (NumPy)
  2. Sinkhorn denetimleri: kenar toplamları, KKT biçimi, ikili amaç artışı,
     eps -> 0 iken kaba kuvvet en iyi kısmi atamayla aynı sonuç
  3. LightGlue ataması: eşleşebilirlik x çift softmax; resmî işlevle karşılaştırma
  4. Hız: Sinkhorn (T = 100) ve çift softmax (GPU, M = N = 2048)
  5. Dönen (rotary) konum kodlaması: göreli olma denetimi (eğitilmiş ağırlıkla)
  6. Uyarlamalı derinlik ve genişlik eşikleri (lambda_l, alpha, beta)
  7. SuperPoint + LightGlue ve SuperPoint + NN-karşılıklı: bilinen homografide doğruluk
  8. Poz hattı: TUM fr1_xyz iki kare, LightGlue + RANSAC + recoverPose, yer gerçeğiyle açı farkı
  9. ms ölçümü: uyarlamalı derinlik açık / kapalı, genişlik açık / kapalı, nokta sayısı; CPU ve GPU

Bu derste kamera karesi yerine OpenCV örnek görüntüleri (building.jpg, graf1.png, graf3.png)
ve TUM RGB-D fr1_xyz kareleri kullanılır. GPU betiği: araclar/gpu_calistir.py ile çalıştırılır.
Süreler bu makineye özgüdür. Isınma + tekrar + medyan.
"""
import itertools
import math
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch

from lightglue import LightGlue, SuperPoint
from lightglue.lightglue import apply_cached_rotary_emb, sigmoid_log_double_softmax
from lightglue.utils import numpy_image_to_torch

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri"
OPENCV = VERI / "opencv"
TUM = VERI / "tum" / "rgbd_dataset_freiburg1_xyz"
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
TUM_ADRES = "https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download (fr1/xyz)"

np.set_printoptions(precision=6, suppress=True, linewidth=110)
torch.manual_seed(0)
RNG = np.random.default_rng(0)
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"


def gecti(kosul):
    return "GEÇTİ" if kosul else "KALDI"


def dosya_var_mi():
    eksik = [n for n in ("building.jpg", "graf1.png", "graf3.png") if not (OPENCV / n).exists()]
    for n in eksik:
        print(f"Eksik: {OPENCV / n}  ->  {ADRES}{n}")
    if not (TUM / "rgb.txt").exists():
        print(f"Eksik: {TUM}  ->  {TUM_ADRES}")
        eksik.append("tum")
    if eksik:
        sys.exit(1)


# ---------------------------------------------------------------------------
# 1-2. Sinkhorn (NumPy, log uzayı)
# ---------------------------------------------------------------------------
def logsumexp(x, eksen):
    m = x.max(axis=eksen, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=eksen, keepdims=True))).squeeze(eksen)


def dustbin_ekle(S, z):
    """S (M x N) -> S_bar ((M+1) x (N+1)); son satır ve sütun z (SG (8))."""
    M, N = S.shape
    Sb = np.full((M + 1, N + 1), float(z))
    Sb[:M, :N] = S
    return Sb


def kenarlar(M, N):
    """a = (1_M, N), b = (1_N, M) (SG (9))."""
    a = np.concatenate([np.ones(M), [N]])
    b = np.concatenate([np.ones(N), [M]])
    return a, b


def sinkhorn_log(Sb, a, b, T, eps=1.0, kayit=False):
    """log P = Sb/eps + f + g; f ve g sırayla satır ve sütun kenarını tutturur."""
    C = Sb / eps
    loga, logb = np.log(a), np.log(b)
    f = np.zeros(len(a))
    g = np.zeros(len(b))
    gecmis = []
    for _ in range(T):
        f = loga - logsumexp(C + g[None, :], 1)      # satır normalleştirme
        g = logb - logsumexp(C + f[:, None], 0)      # sütun normalleştirme
        if kayit:
            P = np.exp(C + f[:, None] + g[None, :])
            gecmis.append((np.abs(P.sum(1) - a).max(), ikili_amac(Sb, a, b, f, g, eps)))
    P = np.exp(C + f[:, None] + g[None, :])
    return P, f, g, gecmis


def sinkhorn_esik(Sb, a, b, eps, tol=1e-12, T_en_cok=200_000):
    """Satır kenar hatası tol altına inene kadar (en çok T_en_cok) Sinkhorn; (P, T, hata)."""
    C = Sb / eps
    loga, logb = np.log(a), np.log(b)
    f = np.zeros(len(a))
    g = np.zeros(len(b))
    for t in range(1, T_en_cok + 1):
        f = loga - logsumexp(C + g[None, :], 1)
        g = logb - logsumexp(C + f[:, None], 0)
        if t % 10 == 0 or t == T_en_cok:
            P = np.exp(C + f[:, None] + g[None, :])
            hata = np.abs(P.sum(1) - a).max()
            if hata < tol:
                break
    return P, t, hata


def ikili_amac(Sb, a, b, f, g, eps):
    """D(f, g) = <f,a> + <g,b> - sum exp(C + f + g), log ölçeğinde (eps ile çarpılmış)."""
    C = Sb / eps
    return eps * (f @ a + g @ b - np.exp(C + f[:, None] + g[None, :]).sum())


def en_iyi_kismi_atama(S, z):
    """Kaba kuvvet: bütün kısmi eşlemeler; puan = sum S_ij + z (M + N - k)."""
    M, N = S.shape
    en_iyi, secim = -np.inf, None
    for k in range(0, min(M, N) + 1):
        for satirlar in itertools.combinations(range(M), k):
            for sutunlar in itertools.permutations(range(N), k):
                puan = sum(S[i, j] for i, j in zip(satirlar, sutunlar)) + z * (M + N - k)
                if puan > en_iyi:
                    en_iyi, secim = puan, list(zip(satirlar, sutunlar))
    return en_iyi, secim


def atamadan_eslesme(P, M, N, esik):
    """Dustbin atılır (P = P_bar[:M,:N]); satırda ve sütunda en büyük (karşılıklı) ve P > esik."""
    P = P[:M, :N]
    es = []
    for i in range(M):
        j = int(np.argmax(P[i]))
        if int(np.argmax(P[:, j])) == i and P[i, j] > esik:
            es.append((i, j))
    return es


def bolum_1_2():
    print("=== 1. Elle örnek: dustbin ve Sinkhorn (M = 3, N = 2, z = 1) ===")
    S = np.array([[3.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    z = 1.0
    M, N = S.shape
    Sb = dustbin_ekle(S, z)
    a, b = kenarlar(M, N)
    print("S_bar =\n", Sb)
    print("a =", a, " b =", b, " toplam kütle:", a.sum(), b.sum())
    K = np.exp(Sb)
    print("K = exp(S_bar) =\n", K)
    # Çarpımsal biçimle ilk iki yineleme (elle örneğin ara sonuçları)
    v = np.ones(N + 1)
    for t in (1, 2):
        Kv = K @ v
        u = a / Kv
        KTu = K.T @ u
        v = b / KTu
        P = u[:, None] * K * v[None, :]
        print(f"-- yineleme {t}: K v =", Kv)
        print(f"   u = a / (K v) =", u)
        print(f"   K^T u =", KTu)
        print(f"   v = b / (K^T u) =", v)
        print(f"   satır toplamı =", P.sum(1), " sütun toplamı =", P.sum(0))
    P100, f, g, gecmis = sinkhorn_log(Sb, a, b, 100, kayit=True)
    print("-- T = 100 (log uzayı) P_bar =\n", P100)
    print("   satır toplamı =", P100.sum(1), " sütun toplamı =", P100.sum(0))
    hata_r = np.abs(P100.sum(1) - a).max()
    hata_c = np.abs(P100.sum(0) - b).max()
    print(f"   kenar hatası: satır {hata_r:.2e}, sütun {hata_c:.2e}  (eşik 1e-9): {gecti(max(hata_r, hata_c) < 1e-9)}")
    print("   P (dustbin atılmış, P = P_bar[:M,:N]) =\n", P100[:M, :N])
    print("   eşleşmeme olasılığı P_bar[i, N+1] =", P100[:M, N])
    es = atamadan_eslesme(P100, M, N, 0.2)
    print("   karşılıklı en büyük (resmî kod) ve P > 0.2 (SG §4) eşleşmeler (A, B; 0'dan sayılır):", es)

    print("\n=== 2. Sinkhorn denetimleri ===")
    # (a) KKT biçimi: log P - S_bar = f_i + g_j  ->  rütbe-1 yapı (çift farklar sıfır)
    R = np.log(P100) - Sb
    kkt = np.abs(R - R[:, :1] - R[:1, :] + R[0, 0]).max()
    print(f"(a) log P - S_bar = f_i + g_j biçimi, en büyük sapma {kkt:.2e} (eşik 1e-12): {gecti(kkt < 1e-12)}")
    # (b) ikili amaç her yinelemede artar
    D = np.array([d for _, d in gecmis])
    artis = np.diff(D)
    print(f"(b) ikili amaç D: 1. yineleme {D[0]:.6f}, 2. {D[1]:.6f}, 100. {D[-1]:.6f}; en küçük artış {artis.min():.2e} (>= -1e-12): {gecti(artis.min() >= -1e-12)}")
    # (c) eps -> 0: kaba kuvvet en iyi kısmi atama
    puan, secim = en_iyi_kismi_atama(S, z)
    print(f"(c) kaba kuvvet en iyi kısmi atama: {secim}, puan {puan:.1f}")
    #     küçük eps'te Sinkhorn yavaş yakınsar: T, kenar hatası 1e-12 altına inene kadar (en çok 200000)
    tam = np.zeros((M, N))
    for i, j in secim:
        tam[i, j] = 1
    for eps in (1.0, 0.1, 0.02):
        Pe, T_e, hata_e = sinkhorn_esik(Sb, a, b, eps)
        es_e = atamadan_eslesme(Pe, M, N, 0.2)
        fark = np.abs(Pe[:M, :N] - tam).max()
        print(f"    eps = {eps:<4}: T = {T_e}, satır kenar hatası {hata_e:.1e}, tam atamaya uzaklık {fark:.2e}")
        print("               P[:M,:N] =", np.round(Pe[:M, :N], 5).tolist(), " eşleşme:", es_e)
    print(f"    eps = 0.02 ile tam atamaya en büyük uzaklık {fark:.2e} (eşik 1e-3): {gecti(fark < 1e-3)}")
    # (d) rastgele büyük örnek: yakınsama eğrisi
    Mr, Nr = 512, 400
    Sr = RNG.normal(0, 2, (Mr, Nr))
    perm = RNG.permutation(Nr)[:300]
    Sr[np.arange(300), perm] += 8.0             # 300 gerçek eşleşme
    Sbr = dustbin_ekle(Sr, 4.0)
    ar, br = kenarlar(Mr, Nr)
    _, _, _, gecmis_r = sinkhorn_log(Sbr, ar, br, 100, kayit=True)
    hr = [h for h, _ in gecmis_r]
    print(f"(d) M = 512, N = 400, 300 gerçek eşleşme: satır kenar hatası T=1: {hr[0]:.2e}, T=10: {hr[9]:.2e}, T=100: {hr[99]:.2e}")
    return S, z, gecmis, hr


# ---------------------------------------------------------------------------
# 3. LightGlue ataması
# ---------------------------------------------------------------------------
def softmax(x, eksen):
    e = np.exp(x - x.max(axis=eksen, keepdims=True))
    return e / e.sum(axis=eksen, keepdims=True)


def lightglue_atama(S, sA, sB):
    """P_ij = sA_i sB_j softmax_j(S_i.) softmax_i(S_.j)  (LG (8))."""
    return sA[:, None] * sB[None, :] * softmax(S, 1) * softmax(S, 0)


def bolum_3(S):
    print("\n=== 3. LightGlue ataması: eşleşebilirlik ve çift softmax ===")
    sA = np.array([0.95, 0.90, 0.20])
    sB = np.array([0.95, 0.90])
    print("satır softmax =\n", softmax(S, 1))
    print("sütun softmax =\n", softmax(S, 0))
    P = lightglue_atama(S, sA, sB)
    print("P = sigma_A sigma_B x satır x sütun =\n", P)
    # resmî işlev: log atama; z = logit(sigma)
    zA = torch.tensor(np.log(sA / (1 - sA)), dtype=torch.float64)[None, :, None]
    zB = torch.tensor(np.log(sB / (1 - sB)), dtype=torch.float64)[None, :, None]
    logP = sigmoid_log_double_softmax(torch.tensor(S)[None], zA, zB)[0].numpy()
    fark = np.abs(np.exp(logP[:3, :2]) - P).max()
    print("resmî sigmoid_log_double_softmax, exp(log P) =\n", np.exp(logP))
    print(f"NumPy ile fark {fark:.2e} (eşik 1e-12): {gecti(fark < 1e-12)}")
    print("son sütun = 1 - sigma_A:", np.exp(logP[:3, 2]), " son satır = 1 - sigma_B:", np.exp(logP[3, :2]))
    tau = 0.1
    es = atamadan_eslesme(P, 3, 2, tau)
    print(f"tau = {tau}: karşılıklı en büyük ve P > tau olan eşleşmeler:", es)


# ---------------------------------------------------------------------------
# 4. Hız: Sinkhorn ve çift softmax
# ---------------------------------------------------------------------------
def olc(fn, isinma=10, tekrar=50, cuda=True):
    for _ in range(isinma):
        fn()
    if cuda:
        torch.cuda.synchronize()
    sureler = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        sureler.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(sureler))


def sinkhorn_torch(Sb, loga, logb, T):
    f = torch.zeros_like(loga)
    g = torch.zeros_like(logb)
    for _ in range(T):
        f = loga - torch.logsumexp(Sb + g[None, :], 1)
        g = logb - torch.logsumexp(Sb + f[:, None], 0)
    return Sb + f[:, None] + g[None, :]


def bolum_4():
    print("\n=== 4. Hız: Sinkhorn (T = 100) ve çift softmax, M = N = 2048, GPU float32 ===")
    M = N = 2048
    S = torch.randn(M, N, device=CIHAZ)
    Sb = torch.full((M + 1, N + 1), 1.0, device=CIHAZ)
    Sb[:M, :N] = S
    loga = torch.cat([torch.zeros(M, device=CIHAZ), torch.tensor([math.log(N)], device=CIHAZ)])
    logb = torch.cat([torch.zeros(N, device=CIHAZ), torch.tensor([math.log(M)], device=CIHAZ)])
    z0 = torch.randn(1, M, 1, device=CIHAZ)
    z1 = torch.randn(1, N, 1, device=CIHAZ)
    with torch.inference_mode():
        t_sk = olc(lambda: sinkhorn_torch(Sb, loga, logb, 100), isinma=3, tekrar=20)
        t_sk1 = olc(lambda: sinkhorn_torch(Sb, loga, logb, 1), isinma=5, tekrar=50)
        t_ds = olc(lambda: sigmoid_log_double_softmax(S[None], z0, z1), isinma=10, tekrar=50)
    print(f"Sinkhorn T=100: {t_sk:.3f} ms | T=1: {t_sk1:.3f} ms | çift softmax: {t_ds:.3f} ms | oran {t_sk / t_ds:.1f}x")
    print(f"Sinkhorn, çift softmaxtan yavaş mı (oran > 10): {gecti(t_sk / t_ds > 10)}")
    # NumPy, CPU, küçük boyut
    Mn = 512
    Sn = RNG.normal(0, 1, (Mn, Mn))
    Sbn = dustbin_ekle(Sn, 1.0)
    an, bn = kenarlar(Mn, Mn)
    t0 = time.perf_counter()
    for _ in range(3):
        sinkhorn_log(Sbn, an, bn, 100)
    t_np = (time.perf_counter() - t0) / 3 * 1e3
    sA = np.full(Mn, 0.5)
    t0 = time.perf_counter()
    for _ in range(20):
        lightglue_atama(Sn, sA, sA)
    t_np2 = (time.perf_counter() - t0) / 20 * 1e3
    print(f"NumPy CPU, M = N = 512: Sinkhorn T=100 {t_np:.1f} ms, çift softmax {t_np2:.2f} ms (ortalama)")


# ---------------------------------------------------------------------------
# 5. Dönen konum kodlaması
# ---------------------------------------------------------------------------
def bolum_5(eslestirici):
    print("\n=== 5. Dönen (rotary) konum kodlaması ===")
    # (a) 2B bir alt uzayda özdeşlik: (R(ti) q)^T (R(tj) k) = q^T R(tj - ti) k
    def R2(t):
        return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    q = np.array([1.0, 2.0])
    k = np.array([0.5, -1.0])
    ti, tj = 0.3, 1.1
    sol = (R2(ti) @ q) @ (R2(tj) @ k)
    sag = q @ R2(tj - ti) @ k
    print(f"(a) (R(0.3) q)^T (R(1.1) k) = {sol:.6f}; q^T R(0.8) k = {sag:.6f}")
    # (b) eğitilmiş LightGlue ağırlığıyla: bütün noktaları aynı t kadar kaydır, puanlar değişmez
    pe = eslestirici.posenc
    n = 6
    p = torch.rand(1, n, 2, device=CIHAZ) * 2 - 1              # normalleştirilmiş [-1, 1]
    t = torch.tensor([0.25, -0.4], device=CIHAZ)
    qv = torch.randn(1, 4, n, 64, device=CIHAZ)
    kv = torch.randn(1, 4, n, 64, device=CIHAZ)
    with torch.inference_mode():
        def puan(pp):
            enc = pe(pp)                                        # [2, 1, 1, n, 64]
            qr = apply_cached_rotary_emb(enc, qv)
            kr = apply_cached_rotary_emb(enc, kv)
            return torch.einsum("bhid,bhjd->bhij", qr, kr)
        A0, A1 = puan(p), puan(p + t)
        fark = (A0 - A1).abs().max().item()
        olcek = A0.abs().max().item()
        # karşılaştırma: mutlak kodlama (q + e(p), k + e(p))
        enc0, enc1 = pe(p), pe(p + t)
        e0 = enc0[0, :, 0]                                      # cos bileşenleri [1, n, 64]
        e1 = enc1[0, :, 0]
        Am0 = torch.einsum("bhid,bhjd->bhij", qv + e0[:, None], kv + e0[:, None])
        Am1 = torch.einsum("bhid,bhjd->bhij", qv + e1[:, None], kv + e1[:, None])
        fark_m = (Am0 - Am1).abs().max().item()
    print(f"(b) eğitilmiş Wr ({tuple(pe.Wr.weight.shape)}), öteleme t = (0.25, -0.4): dönen kodlamada en büyük puan farkı {fark:.2e} "
          f"(puan ölçeği {olcek:.1f}; eşik 1e-3): {gecti(fark < 1e-3)}")
    print(f"    aynı frekanslarla toplamsal mutlak kodlamada fark {fark_m:.2f}  (göreli değil)")


# ---------------------------------------------------------------------------
# 6. Uyarlamalı eşikler
# ---------------------------------------------------------------------------
def bolum_6(eslestirici):
    print("\n=== 6. Uyarlamalı derinlik ve genişlik eşikleri ===")
    L = eslestirici.conf.n_layers
    lam = [0.8 + 0.1 * math.exp(-4 * l / L) for l in range(L)]
    print("lambda_l = 0.8 + 0.1 exp(-4 l / L), l = 0..8:", np.round(lam, 4).tolist())
    print("paketteki confidence_thresholds:     ", np.round(eslestirici.confidence_thresholds.cpu().numpy(), 4).tolist())
    print(f"alpha = depth_confidence = {eslestirici.conf.depth_confidence}; beta = 1 - width_confidence = {1 - eslestirici.conf.width_confidence:.2f}")
    print(f"katman sayısı L = {L}, baş sayısı = {eslestirici.conf.num_heads}, d = {eslestirici.conf.descriptor_dim}")
    sayi = sum(p.numel() for p in eslestirici.parameters())
    print(f"LightGlue parametre sayısı: {sayi:,} ({sayi / 1e6:.2f} M)")
    print("budama alt sınırı (nokta sayısı):", eslestirici.pruning_keypoint_thresholds, "-> bu makinede", eslestirici.pruning_min_kpts(torch.device(CIHAZ)))


# ---------------------------------------------------------------------------
# 7. SuperPoint + LightGlue: bilinen homografi
# ---------------------------------------------------------------------------
def tensore(img_bgr):
    return numpy_image_to_torch(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).to(CIHAZ)


def cikar(cikarici, img_bgr):
    with torch.inference_mode():
        return cikarici.extract(tensore(img_bgr), resize=None)


def esle(eslestirici, f0, f1):
    with torch.inference_mode():
        out = eslestirici({"image0": f0, "image1": f1})
    return out


def nn_karsilikli(f0, f1):
    d0 = f0["descriptors"][0]
    d1 = f1["descriptors"][0]
    with torch.inference_mode():
        sim = d0 @ d1.T
        i01 = sim.argmax(1)
        i10 = sim.argmax(0)
        ok = i10[i01] == torch.arange(len(d0), device=d0.device)
    idx0 = torch.nonzero(ok)[:, 0]
    return torch.stack([idx0, i01[idx0]], 1).cpu().numpy()


def rastgele_homografi(w, h, rng):
    oran = 0.18
    kose = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    oynat = rng.uniform(-oran, oran, (4, 2)) * np.array([w, h])
    return cv2.getPerspectiveTransform(kose, np.float32(kose + oynat))


def bolum_7(cikarici, eslestirici):
    print("\n=== 7. SuperPoint + LightGlue: building.jpg ve bilinen homografi ===")
    img0 = cv2.imread(str(OPENCV / "building.jpg"))
    h, w = img0.shape[:2]
    H = rastgele_homografi(w, h, RNG)
    img1 = cv2.warpPerspective(img0, H, (w, h), borderMode=cv2.BORDER_CONSTANT)
    # ışık değişimi: kazanç, gama ve gürültü
    img1 = np.clip(255 * ((img1 / 255.0) ** 1.4) * 0.8 + RNG.normal(0, 4, img1.shape), 0, 255).astype(np.uint8)
    print("gerçek H =\n", H / H[2, 2])
    f0, f1 = cikar(cikarici, img0), cikar(cikarici, img1)
    k0 = f0["keypoints"][0].cpu().numpy()
    k1 = f1["keypoints"][0].cpu().numpy()
    print(f"SuperPoint nokta sayısı: {len(k0)}, {len(k1)} (max_num_keypoints = 2048)")
    proj = cv2.perspectiveTransform(k0[None].astype(np.float64), H)[0]
    # "eşleşebilir" nokta: izdüşümü öteki görüntüde 3 piksel içinde bir nokta olan
    dmat = np.linalg.norm(proj[:, None] - k1[None], axis=2)
    eslesebilir = (dmat.min(1) < 3).sum()
    sonuc = {}
    for ad, es in (("NN+karşılıklı", nn_karsilikli(f0, f1)),
                   ("LightGlue", esle(eslestirici, f0, f1)["matches"][0].cpu().numpy())):
        hata = np.linalg.norm(proj[es[:, 0]] - k1[es[:, 1]], axis=1)
        dogru = hata < 3
        sonuc[ad] = (es, dogru)
        print(f"{ad:<14}: {len(es):4d} eşleşme, {dogru.sum():4d} doğru (< 3 px), kesinlik {dogru.mean():.3f}, "
              f"geri çağırma {dogru.sum() / eslesebilir:.3f} (eşleşebilir {eslesebilir})")
    p_nn = sonuc["NN+karşılıklı"][1].mean()
    p_lg = sonuc["LightGlue"][1].mean()
    print(f"LightGlue kesinliği > NN+karşılıklı ve >= 0.90: {gecti(p_lg > p_nn and p_lg >= 0.90)}")
    # RANSAC'sız DLT ile homografi: köşe hatası
    for ad in ("NN+karşılıklı", "LightGlue"):
        es, _ = sonuc[ad]
        Hd, _ = cv2.findHomography(k0[es[:, 0]], k1[es[:, 1]], 0)
        Hr, _ = cv2.findHomography(k0[es[:, 0]], k1[es[:, 1]], cv2.USAC_MAGSAC, 3.0)
        kose = np.float64([[[0, 0], [w, 0], [w, h], [0, h]]])
        g = cv2.perspectiveTransform(kose, H)[0]
        ed = np.linalg.norm(cv2.perspectiveTransform(kose, Hd)[0] - g, axis=1).mean()
        er = np.linalg.norm(cv2.perspectiveTransform(kose, Hr)[0] - g, axis=1).mean()
        print(f"{ad:<14}: ortalama köşe hatası, DLT (RANSAC'sız) {ed:9.2f} px | MAGSAC {er:6.2f} px")
    ciz_eslesme(img0, img1, k0, k1, sonuc)
    return img0, img1


def ciz_eslesme(img0, img1, k0, k1, sonuc):
    fig, eks = plt.subplots(2, 1, figsize=(10, 7.6))
    h, w = img0.shape[:2]
    birlesik = np.concatenate([img0, img1], 1)[:, :, ::-1]
    for ax, ad in zip(eks, ("NN+karşılıklı", "LightGlue")):
        es, dogru = sonuc[ad]
        ax.imshow(birlesik)
        for (i, j), d in zip(es, dogru):
            ax.plot([k0[i, 0], k1[j, 0] + w], [k0[i, 1], k1[j, 1]],
                    color="#2e9d4f" if d else "#d13b2f", lw=0.5, alpha=0.8 if not d else 0.5)
        ax.set_title(f"SuperPoint + {ad}: {len(es)} eşleşme, {dogru.sum()} doğru, "
                     f"{len(es) - dogru.sum()} yanlış (kesinlik {dogru.mean():.3f})", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0027_eslesmeler.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Poz hattı: TUM fr1_xyz
# ---------------------------------------------------------------------------
K_TUM = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])
D_TUM = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])


def tum_kareleri():
    rgb = [s.split() for s in (TUM / "rgb.txt").read_text().splitlines() if not s.startswith("#")]
    gt = np.array([[float(x) for x in s.split()] for s in (TUM / "groundtruth.txt").read_text().splitlines()
                   if not s.startswith("#")])
    return rgb, gt


def quat_R(qx, qy, qz, qw):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def poz_gt(gt, ts):
    s = gt[np.argmin(np.abs(gt[:, 0] - ts))]
    return quat_R(*s[4:8]), s[1:4], abs(s[0] - ts)


def aci(R):
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def bolum_8(cikarici, eslestirici):
    print("\n=== 8. Poz hattı: TUM fr1_xyz, kare 0 ve kare 30 ===")
    rgb, gt = tum_kareleri()
    i0, i1 = 0, 30
    img0 = cv2.imread(str(TUM / rgb[i0][1]))
    img1 = cv2.imread(str(TUM / rgb[i1][1]))
    R1, t1, d1 = poz_gt(gt, float(rgb[i0][0]))
    R2, t2, d2 = poz_gt(gt, float(rgb[i1][0]))
    R_gt = R2.T @ R1                        # kamera 1 -> kamera 2
    t_gt = R2.T @ (t1 - t2)
    print(f"zaman farkı (kare - yer gerçeği): {d1 * 1e3:.1f} ms, {d2 * 1e3:.1f} ms")
    print(f"yer gerçeği: dönme açısı {aci(R_gt):.3f}°, öteleme {np.linalg.norm(t_gt) * 100:.2f} cm")
    f0, f1 = cikar(cikarici, img0), cikar(cikarici, img1)
    k0 = f0["keypoints"][0].cpu().numpy().astype(np.float64)
    k1 = f1["keypoints"][0].cpu().numpy().astype(np.float64)
    u0 = cv2.undistortPoints(k0[:, None], K_TUM, D_TUM, P=K_TUM)[:, 0]
    u1 = cv2.undistortPoints(k1[:, None], K_TUM, D_TUM, P=K_TUM)[:, 0]
    cv2.setRNGSeed(0)
    sonuc = {}
    for ad, es in (("NN+karşılıklı", nn_karsilikli(f0, f1)),
                   ("LightGlue", esle(eslestirici, f0, f1)["matches"][0].cpu().numpy())):
        p0, p1 = u0[es[:, 0]], u1[es[:, 1]]
        E, maske = cv2.findEssentialMat(p0, p1, K_TUM, cv2.RANSAC, 0.999, 1.0)
        _, R, t, maske2 = cv2.recoverPose(E, p0, p1, K_TUM, mask=maske.copy())
        e_R = aci(R.T @ R_gt)
        e_t = math.degrees(math.acos(np.clip(float(t.ravel() @ t_gt / np.linalg.norm(t_gt)), -1, 1)))
        sonuc[ad] = max(e_R, e_t)
        print(f"{ad:<14}: {len(es):4d} eşleşme, RANSAC iç {int(maske.sum()):4d} ({maske.mean():.3f}), "
              f"dönme hatası {e_R:.3f}°, öteleme yönü hatası {e_t:.2f}°, poz hatası (büyüğü) {max(e_R, e_t):.2f}°")
    print(f"LightGlue poz hatası < 5° (LG §5.2'deki en sıkı AUC eşiği): {gecti(sonuc['LightGlue'] < 5)}")
    return img0, img1


# ---------------------------------------------------------------------------
# 9. ms ölçümü
# ---------------------------------------------------------------------------
def bolum_9(cikarici_2048):
    print("\n=== 9. ms ölçümü (yalnız eşleyici; ısınma 10, tekrar 50, medyan) ===")
    rgb, _ = tum_kareleri()
    kolay = (cv2.imread(str(TUM / rgb[0][1])), cv2.imread(str(TUM / rgb[1][1])))
    zor = (cv2.imread(str(OPENCV / "graf1.png")), cv2.imread(str(OPENCV / "graf3.png")))
    ayarlar = [("derinlik kapalı, genişlik kapalı", -1, -1),
               ("derinlik açık (0.95), genişlik kapalı", 0.95, -1),
               ("derinlik açık, genişlik açık (0.99)", 0.95, 0.99)]
    tablo = {}
    for cift_ad, (a0, a1) in (("kolay: TUM kare 0-1", kolay), ("zor: graf1-graf3", zor)):
        f0, f1 = cikar(cikarici_2048, a0), cikar(cikarici_2048, a1)
        n0, n1 = f0["keypoints"].shape[1], f1["keypoints"].shape[1]
        print(f"-- {cift_ad}: {n0} ve {n1} nokta")
        for ad, dc, wc in ayarlar:
            es = LightGlue(features="superpoint", depth_confidence=dc, width_confidence=wc).eval().to(CIHAZ)
            out = esle(es, f0, f1)
            ms = olc(lambda: esle(es, f0, f1))
            pr = out["prune0"][0]
            budanan = (pr < pr.max()).float().mean().item() if wc > 0 else 0.0
            tablo[(cift_ad, ad)] = (ms, out["stop"], len(out["matches"][0]))
            print(f"   {ad:<40}: {ms:7.2f} ms, durduğu katman {out['stop']}, eşleşme {len(out['matches'][0])}, "
                  f"A'da budanan nokta oranı {budanan:.3f}")
    for cift_ad in ("kolay: TUM kare 0-1", "zor: graf1-graf3"):
        kapali = tablo[(cift_ad, ayarlar[0][0])][0]
        acik = tablo[(cift_ad, ayarlar[1][0])][0]
        print(f"{cift_ad}: derinlik açıkken hızlanma {kapali / acik:.2f}x")
    k_kapali = tablo[("kolay: TUM kare 0-1", ayarlar[0][0])][0]
    k_acik = tablo[("kolay: TUM kare 0-1", ayarlar[1][0])][0]
    print(f"kolay çiftte uyarlamalı derinlik daha hızlı (oran > 1.2): {gecti(k_kapali / k_acik > 1.2)}")

    print("-- depth_confidence taraması (zor çift, genişlik kapalı)")
    f0, f1 = cikar(cikarici_2048, zor[0]), cikar(cikarici_2048, zor[1])
    for dc in (0.8, 0.9, 0.95, 0.99, -1):
        es = LightGlue(features="superpoint", depth_confidence=dc, width_confidence=-1).eval().to(CIHAZ)
        out = esle(es, f0, f1)
        ms = olc(lambda: esle(es, f0, f1))
        print(f"   depth_confidence = {dc:>5}: {ms:6.2f} ms, katman {out['stop']}, eşleşme {len(out['matches'][0])}")

    print("-- nokta sayısı taraması (zor çift; SuperPoint max_num_keypoints)")
    nokta_sonuc = []
    for nk in (512, 1024, 2048, 4096):
        cik = SuperPoint(max_num_keypoints=nk).eval().to(CIHAZ)
        f0, f1 = cikar(cik, zor[0]), cikar(cik, zor[1])
        satir = [nk, f0["keypoints"].shape[1]]
        for dc, wc in ((-1, -1), (0.95, 0.99)):
            es = LightGlue(features="superpoint", depth_confidence=dc, width_confidence=wc).eval().to(CIHAZ)
            out = esle(es, f0, f1)
            ms = olc(lambda: esle(es, f0, f1), isinma=5, tekrar=30)
            satir += [ms, len(out["matches"][0])]
        sp_ms = olc(lambda: cikar(cik, zor[0]), isinma=5, tekrar=30)
        satir.append(sp_ms)
        nokta_sonuc.append(satir)
        print(f"   max {nk:4d} (gerçek {satir[1]:4d}): tam {satir[2]:6.2f} ms / {satir[3]} eşleşme | "
              f"uyarlamalı {satir[4]:6.2f} ms / {satir[5]} eşleşme | SuperPoint çıkarma {sp_ms:5.2f} ms")

    print("-- CPU (aynı ortam, torch.set_num_threads varsayılan), 1024 nokta, zor çift, tekrar 10")
    cik_cpu = SuperPoint(max_num_keypoints=1024).eval()
    with torch.inference_mode():
        g0 = numpy_image_to_torch(cv2.cvtColor(zor[0], cv2.COLOR_BGR2RGB))
        g1 = numpy_image_to_torch(cv2.cvtColor(zor[1], cv2.COLOR_BGR2RGB))
        f0 = cik_cpu.extract(g0, resize=None)
        f1 = cik_cpu.extract(g1, resize=None)
    cpu_sonuc = []
    for ad, dc, wc in ((ayarlar[0][0], -1, -1), (ayarlar[1][0], 0.95, -1)):
        es = LightGlue(features="superpoint", depth_confidence=dc, width_confidence=wc).eval()
        out = esle(es, f0, f1)
        ms = olc(lambda: esle(es, f0, f1), isinma=2, tekrar=10, cuda=False)
        cpu_sonuc.append(ms)
        print(f"   {ad:<40}: {ms:7.1f} ms, katman {out['stop']}")
    with torch.inference_mode():
        sp_cpu = olc(lambda: cik_cpu.extract(g0, resize=None), isinma=2, tekrar=10, cuda=False)
    print(f"   SuperPoint çıkarma (CPU): {sp_cpu:.1f} ms")
    ciz_sure(tablo, ayarlar, nokta_sonuc)


def ciz_sure(tablo, ayarlar, nokta_sonuc):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ciftler = ("kolay: TUM kare 0-1", "zor: graf1-graf3")
    renk = ["#888888", "#2f6db5", "#2e9d4f"]
    x = np.arange(len(ciftler))
    for k, (ad, _, _) in enumerate(ayarlar):
        ms = [tablo[(c, ad)][0] for c in ciftler]
        st = [tablo[(c, ad)][1] for c in ciftler]
        cubuk = a1.bar(x + (k - 1) * 0.27, ms, 0.27, color=renk[k], label=ad)
        for r, s in zip(cubuk, st):
            a1.text(r.get_x() + r.get_width() / 2, r.get_height(), f"{s}", ha="center", va="bottom", fontsize=8)
    a1.set_xticks(x, ciftler)
    a1.set_ylabel("eşleyici süresi (ms, medyan)")
    a1.set_title("Uyarlamalı derinlik ve genişlik (çubuk üstü: durduğu katman)", fontsize=9)
    a1.set_ylim(0, max(v[0] for v in tablo.values()) * 1.45)   # açıklamaya yer aç
    a1.legend(fontsize=7, loc="upper left")
    ns = np.array([r[1] for r in nokta_sonuc])
    a2.plot(ns, [r[2] for r in nokta_sonuc], "o-", color=renk[0], label="tam (9 katman)")
    a2.plot(ns, [r[4] for r in nokta_sonuc], "o-", color=renk[2], label="uyarlamalı (0.95 / 0.99)")
    a2.plot(ns, [r[6] for r in nokta_sonuc], "s--", color="#b5832f", label="SuperPoint çıkarma (1 görüntü)")
    a2.set_xscale("log", base=2)
    a2.set_xlabel("görüntü başına nokta (graf1)")
    a2.set_ylabel("ms (medyan)")
    a2.set_title("Nokta sayısına göre süre (GPU)", fontsize=9)
    a2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(CIKTI / "0027_sure.png", dpi=110)
    plt.close(fig)


def ciz_sinkhorn(gecmis_el, hr):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    h_el = [h for h, _ in gecmis_el]
    a1.semilogy(np.arange(1, len(h_el) + 1), np.maximum(h_el, 1e-17), "o-", ms=3, label="elle örnek (3 x 2)")
    a1.semilogy(np.arange(1, len(hr) + 1), np.maximum(hr, 1e-17), "-", label="rastgele (512 x 400)")
    a1.set_xlabel("yineleme T")
    a1.set_ylabel("satır kenarı hatası max |P 1 - a|")
    a1.set_title("Sinkhorn yakınsaması", fontsize=9)
    a1.legend(fontsize=8)
    D = np.array([d for _, d in gecmis_el])
    a2.plot(np.arange(1, len(D) + 1)[:15], D[:15], "o-", ms=3)
    a2.set_xlabel("yineleme T")
    a2.set_ylabel("ikili amaç D(f, g)")
    a2.set_title("İkili amaç her yinelemede artar (elle örnek)", fontsize=9)
    fig.tight_layout()
    fig.savefig(CIKTI / "0027_sinkhorn.png", dpi=110)
    plt.close(fig)


def main():
    dosya_var_mi()
    print(f"torch {torch.__version__}, cihaz {CIHAZ}"
          + (f" ({torch.cuda.get_device_name(0)})" if CIHAZ == "cuda" else "")
          + f", OpenCV {cv2.__version__}, NumPy {np.__version__}")
    S, z, gecmis, hr = bolum_1_2()
    bolum_3(S)
    ciz_sinkhorn(gecmis, hr)
    bolum_4()
    cikarici = SuperPoint(max_num_keypoints=2048).eval().to(CIHAZ)
    eslestirici = LightGlue(features="superpoint").eval().to(CIHAZ)
    bolum_5(eslestirici)
    bolum_6(eslestirici)
    bolum_7(cikarici, eslestirici)
    bolum_8(cikarici, eslestirici)
    bolum_9(cikarici)
    if CIHAZ == "cuda":
        print(f"\nGPU tepe bellek: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"toplam süre: {time.perf_counter() - t0:.1f} s")
```

**Çıktı** (son çalıştırma, birebir):

```
torch 2.15.0+cu132, cihaz cuda (NVIDIA GeForce RTX 5070 Ti), OpenCV 5.1.0, NumPy 2.5.4
=== 1. Elle örnek: dustbin ve Sinkhorn (M = 3, N = 2, z = 1) ===
S_bar =
 [[3. 0. 1.]
 [0. 2. 1.]
 [1. 1. 1.]
 [1. 1. 1.]]
a = [1. 1. 1. 2.]  b = [1. 1. 3.]  toplam kütle: 5.0 5.0
K = exp(S_bar) =
 [[20.085537  1.        2.718282]
 [ 1.        7.389056  2.718282]
 [ 2.718282  2.718282  2.718282]
 [ 2.718282  2.718282  2.718282]]
-- yineleme 1: K v = [23.803819 11.107338  8.154845  8.154845]
   u = a / (K v) = [0.04201  0.090031 0.122626 0.245253]
   K^T u = [1.933825 1.707251 1.358924]
   v = b / (K^T u) = [0.51711  0.585737 2.20763 ]
   satır toplamı = [0.713042 0.976482 1.103492 2.206984]  sütun toplamı = [1. 1. 3.]
-- yineleme 2: K v = [16.973124 10.846112  8.998807  8.998807]
   u = a / (K v) = [0.058917 0.092199 0.111126 0.222252]
   K^T u = [2.181786 1.646394 1.316989]
   v = b / (K^T u) = [0.45834  0.607388 2.277924]
   satır toplamı = [0.942987 1.026949 1.010021 2.020043]  sütun toplamı = [1. 1. 3.]
-- T = 100 (log uzayı) P_bar =
 [[0.564788 0.039344 0.395868]
 [0.039344 0.406763 0.553893]
 [0.131956 0.184631 0.683413]
 [0.263912 0.369262 1.366826]]
   satır toplamı = [1. 1. 1. 2.]  sütun toplamı = [1. 1. 3.]
   kenar hatası: satır 2.22e-16, sütun 0.00e+00  (eşik 1e-9): GEÇTİ
   P (dustbin atılmış, P = P_bar[:M,:N]) =
 [[0.564788 0.039344]
 [0.039344 0.406763]
 [0.131956 0.184631]]
   eşleşmeme olasılığı P_bar[i, N+1] = [0.395868 0.553893 0.683413]
   karşılıklı en büyük (resmî kod) ve P > 0.2 (SG §4) eşleşmeler (A, B; 0'dan sayılır): [(0, 0), (1, 1)]

=== 2. Sinkhorn denetimleri ===
(a) log P - S_bar = f_i + g_j biçimi, en büyük sapma 4.44e-16 (eşik 1e-12): GEÇTİ
(b) ikili amaç D: 1. yineleme -14.305621, 2. -14.229358, 100. -14.226502; en küçük artış -3.55e-15 (>= -1e-12): GEÇTİ
(c) kaba kuvvet en iyi kısmi atama: [(0, 0), (1, 1)], puan 8.0
    eps = 1.0 : T = 20, satır kenar hatası 2.6e-13, tam atamaya uzaklık 5.93e-01
               P[:M,:N] = [[0.56479, 0.03934], [0.03934, 0.40676], [0.13196, 0.18463]]  eşleşme: [(0, 0), (1, 1)]
    eps = 0.1 : T = 99750, satır kenar hatası 1.0e-12, tam atamaya uzaklık 1.16e-02
               P[:M,:N] = [[0.99992, 0.0], [0.0, 0.98842], [3e-05, 0.00386]]  eşleşme: [(0, 0), (1, 1)]
    eps = 0.02: T = 200000, satır kenar hatası 4.0e-06, tam atamaya uzaklık 3.00e-06
               P[:M,:N] = [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]  eşleşme: [(0, 0), (1, 1)]
    eps = 0.02 ile tam atamaya en büyük uzaklık 3.00e-06 (eşik 1e-3): GEÇTİ
(d) M = 512, N = 400, 300 gerçek eşleşme: satır kenar hatası T=1: 1.54e+02, T=10: 4.61e-02, T=100: 9.33e-15

=== 3. LightGlue ataması: eşleşebilirlik ve çift softmax ===
satır softmax =
 [[0.952574 0.047426]
 [0.119203 0.880797]
 [0.5      0.5     ]]
sütun softmax =
 [[0.843795 0.090031]
 [0.04201  0.665241]
 [0.114195 0.244728]]
P = sigma_A sigma_B x satır x sütun =
 [[0.725409 0.003651]
 [0.004282 0.474613]
 [0.010849 0.022026]]
resmî sigmoid_log_double_softmax, exp(log P) =
 [[0.725409 0.003651 0.05    ]
 [0.004282 0.474613 0.1     ]
 [0.010849 0.022026 0.8     ]
 [0.05     0.1      1.      ]]
NumPy ile fark 1.11e-16 (eşik 1e-12): GEÇTİ
son sütun = 1 - sigma_A: [0.05 0.1  0.8 ]  son satır = 1 - sigma_B: [0.05 0.1 ]
tau = 0.1: karşılıklı en büyük ve P > tau olan eşleşmeler: [(0, 0), (1, 1)]

=== 4. Hız: Sinkhorn (T = 100) ve çift softmax, M = N = 2048, GPU float32 ===
Sinkhorn T=100: 34.049 ms | T=1: 0.371 ms | çift softmax: 0.351 ms | oran 97.0x
Sinkhorn, çift softmaxtan yavaş mı (oran > 10): GEÇTİ
NumPy CPU, M = N = 512: Sinkhorn T=100 641.7 ms, çift softmax 7.76 ms (ortalama)

=== 5. Dönen (rotary) konum kodlaması ===
(a) (R(0.3) q)^T (R(1.1) k) = 0.389652; q^T R(0.8) k = 0.389652
(b) eğitilmiş Wr ((32, 2)), öteleme t = (0.25, -0.4): dönen kodlamada en büyük puan farkı 5.72e-06 (puan ölçeği 24.2; eşik 1e-3): GEÇTİ
    aynı frekanslarla toplamsal mutlak kodlamada fark 23.33  (göreli değil)

=== 6. Uyarlamalı derinlik ve genişlik eşikleri ===
lambda_l = 0.8 + 0.1 exp(-4 l / L), l = 0..8: [0.9, 0.8641, 0.8411, 0.8264, 0.8169, 0.8108, 0.8069, 0.8045, 0.8029]
paketteki confidence_thresholds:      [0.8999999761581421, 0.8640999794006348, 0.8410999774932861, 0.8263999819755554, 0.8169000148773193, 0.8108000159263611, 0.8069000244140625, 0.8044999837875366, 0.8029000163078308]
alpha = depth_confidence = 0.95; beta = 1 - width_confidence = 0.01
katman sayısı L = 9, baş sayısı = 4, d = 256
LightGlue parametre sayısı: 11,851,601 (11.85 M)
budama alt sınırı (nokta sayısı): {'cpu': -1, 'mps': -1, 'cuda': 1024, 'flash': 1536} -> bu makinede 1536

=== 7. SuperPoint + LightGlue: building.jpg ve bilinen homografi ===
gerçek H =
 [[  0.727102  -0.182588  87.423523]
 [ -0.032786   0.587072 104.107849]
 [ -0.000225  -0.000184   1.      ]]
SuperPoint nokta sayısı: 1685, 1320 (max_num_keypoints = 2048)
NN+karşılıklı :  806 eşleşme,  676 doğru (< 3 px), kesinlik 0.839, geri çağırma 0.749 (eşleşebilir 902)
LightGlue     :  893 eşleşme,  843 doğru (< 3 px), kesinlik 0.944, geri çağırma 0.935 (eşleşebilir 902)
LightGlue kesinliği > NN+karşılıklı ve >= 0.90: GEÇTİ
NN+karşılıklı : ortalama köşe hatası, DLT (RANSAC'sız)     20.13 px | MAGSAC   0.30 px
LightGlue     : ortalama köşe hatası, DLT (RANSAC'sız)      0.23 px | MAGSAC   0.27 px

=== 8. Poz hattı: TUM fr1_xyz, kare 0 ve kare 30 ===
zaman farkı (kare - yer gerçeği): 0.5 ms, 0.3 ms
yer gerçeği: dönme açısı 6.180°, öteleme 35.39 cm
NN+karşılıklı :  577 eşleşme, RANSAC iç  316 (0.548), dönme hatası 1.468°, öteleme yönü hatası 1.00°, poz hatası (büyüğü) 1.47°
LightGlue     :  608 eşleşme, RANSAC iç  404 (0.664), dönme hatası 1.332°, öteleme yönü hatası 3.30°, poz hatası (büyüğü) 3.30°
LightGlue poz hatası < 5° (LG §5.2'deki en sıkı AUC eşiği): GEÇTİ

=== 9. ms ölçümü (yalnız eşleyici; ısınma 10, tekrar 50, medyan) ===
-- kolay: TUM kare 0-1: 1294 ve 1317 nokta
   derinlik kapalı, genişlik kapalı        :   23.00 ms, durduğu katman 9, eşleşme 910, A'da budanan nokta oranı 0.000
   derinlik açık (0.95), genişlik kapalı   :   11.88 ms, durduğu katman 3, eşleşme 1009, A'da budanan nokta oranı 0.000
   derinlik açık, genişlik açık (0.99)     :    8.65 ms, durduğu katman 3, eşleşme 1009, A'da budanan nokta oranı 0.000
-- zor: graf1-graf3: 2048 ve 2048 nokta
   derinlik kapalı, genişlik kapalı        :   17.32 ms, durduğu katman 9, eşleşme 960, A'da budanan nokta oranı 0.000
   derinlik açık (0.95), genişlik kapalı   :   11.55 ms, durduğu katman 5, eşleşme 975, A'da budanan nokta oranı 0.000
   derinlik açık, genişlik açık (0.99)     :   14.47 ms, durduğu katman 5, eşleşme 974, A'da budanan nokta oranı 0.229
kolay: TUM kare 0-1: derinlik açıkken hızlanma 1.94x
zor: graf1-graf3: derinlik açıkken hızlanma 1.50x
kolay çiftte uyarlamalı derinlik daha hızlı (oran > 1.2): GEÇTİ
-- depth_confidence taraması (zor çift, genişlik kapalı)
   depth_confidence =   0.8:   9.73 ms, katman 4, eşleşme 983
   depth_confidence =   0.9:   9.86 ms, katman 4, eşleşme 983
   depth_confidence =  0.95:  11.68 ms, katman 5, eşleşme 975
   depth_confidence =  0.99:  15.66 ms, katman 7, eşleşme 957
   depth_confidence =    -1:  16.08 ms, katman 9, eşleşme 960
-- nokta sayısı taraması (zor çift; SuperPoint max_num_keypoints)
   max  512 (gerçek  512): tam  19.28 ms / 235 eşleşme | uyarlamalı  11.17 ms / 233 eşleşme | SuperPoint çıkarma 28.72 ms
   max 1024 (gerçek 1024): tam  17.97 ms / 500 eşleşme | uyarlamalı  10.67 ms / 517 eşleşme | SuperPoint çıkarma 27.48 ms
   max 2048 (gerçek 2048): tam  15.41 ms / 960 eşleşme | uyarlamalı  13.78 ms / 974 eşleşme | SuperPoint çıkarma 18.26 ms
   max 4096 (gerçek 2145): tam  16.29 ms / 1075 eşleşme | uyarlamalı  13.79 ms / 1095 eşleşme | SuperPoint çıkarma 19.30 ms
-- CPU (aynı ortam, torch.set_num_threads varsayılan), 1024 nokta, zor çift, tekrar 10
   derinlik kapalı, genişlik kapalı        : 13482.9 ms, katman 9
   derinlik açık (0.95), genişlik kapalı   :  8024.1 ms, katman 4
   SuperPoint çıkarma (CPU): 2855.9 ms

GPU tepe bellek: 0.60 GB
toplam süre: 367.2 s
```

**Çıktının okunuşu.**

- **1. bölüm:** elle örneğin bütün ara sonuçları. Birinci yinelemeden sonra sütun toplamları tam (1, 1, 3), satırlar bozuk; ikinci yinelemede satır hatası 0,287'den 0,057'ye iniyor. *T* = 100'de kenar hatası 2,2×10⁻¹⁶ (eşik 10⁻⁹: GEÇTİ). SuperGlue seçim kuralıyla eşleşmeler (0, 0), (1, 1): A1-B1 ve A2-B2. A2'nin eşleşmeme olasılığı 0,554.
- **2. bölüm:** (a) ln *P̄* − *S̄* gerçekten *f*ᵢ + *g*ⱼ biçiminde (sapma 4,4×10⁻¹⁶): 5. bölümün KKT sonucu. (b) İkili amaç −14,305621 → −14,229358 → … → −14,226502; en küçük "artış" −3,55×10⁻¹⁵, yani yakınsamadan sonra yuvarlama düzeyinde: azalma yok (GEÇTİ). (c) *ε* küçüldükçe *P* kaba kuvvet çözümüne yaklaşıyor: uzaklık *ε* = 1'de 0,593, *ε* = 0,1'de 0,0116 (ikisi de kenar hatası 10⁻¹² altında, yakınsamış), *ε* = 0,02'de 3×10⁻⁶ (eşik 10⁻³: GEÇTİ). Yakınsama için gereken yineleme 20, 99 750 ve 200 000'den fazla: *ε* = 0,02'de 200 000 yinelemede kenar hatası hâlâ 4×10⁻⁶, yani 3×10⁻⁶ entropi bulanıklığı değil yineleme kalıntısıdır. (d) 512 × 400 rastgele örnekte hata *T* = 1'de 154, *T* = 10'da 0,046, *T* = 100'de 9,3×10⁻¹⁵: Şekil 3'teki doğrusal (üstel) iniş.
- **3. bölüm:** NumPy formülü resmî `sigmoid_log_double_softmax` ile 1,1×10⁻¹⁶ farkla aynı (GEÇTİ). Son sütun ve satır 1 − *σ*.
- **4. bölüm:** 2048 × 2048'de Sinkhorn (*T* = 100) 34,0 ms, çift softmax 0,35 ms: 97,0 kat (eşik 10: GEÇTİ). Sayım oranı ~100; ölçülen oran ona yakın. Küçük çekirdeklerde başlatma süresi baskındır (*T* = 1 Sinkhorn bile 0,37 ms). NumPy CPU'da 512 × 512'de 642 ms ile 7,8 ms. SuperGlue bu maliyeti her çiftte öder.
- **5. bölüm:** (a) elle örneğin 7. adımı: iki taraf 0,389652. (b) Eğitilmiş *W*ᵣ (32 frekans × 2 koordinat) ile bütün noktaları (0,25; − 0,4) kaydırınca puan matrisi en çok 5,7×10⁻⁶ değişti (puanlar ~24 büyüklüğünde; fark float32 yuvarlamasıdır; eşik 10⁻³: GEÇTİ). Aynı frekanslarla toplamsal mutlak kodlamada fark 23,3: göreli değil.
- **6. bölüm:** LG (12) ile paketin tamponu aynı (0,9; 0,8641; …; 0,8029). *α* = 0,95, *β* = 0,01: LG Ek C.1 ile aynı. Parametre sayısı 11,85 milyon (SuperGlue 12 milyon, SG §4). Budama bu makinede 1536 noktanın üstünde açılır (FlashAttention yolu).
- **7. bölüm:** building.jpg'den rastgele homografi + ışık değişimi (gama 1,4, kazanç 0,8, gürültü *σ* = 4). 902 nokta "eşleşebilir" (izdüşümünün 3 piksel içinde bir nokta var). NN+karşılıklı: 806 eşleşme, kesinlik 0,839. LightGlue: 893 eşleşme, kesinlik 0,944, geri çağırma 0,935 (eşik: NN'den büyük ve ≥ 0,90: GEÇTİ). Asıl fark RANSAC'sız DLT'de: NN eşleşmeleriyle köşe hatası 20,13 piksel, LightGlue ile 0,23 piksel. MAGSAC ile ikisi de ~0,3 piksel. Yani LightGlue, sağlam kestiricinin işini büyük ölçüde önceden yapıyor; SG Tablo 1 ve LG Tablo 1'deki "DLT bile yeter" bulgusu burada da görülüyor. NN'in yanlışları pencere sıralarında yoğun (Şekil 4): tekrarlı yapı.
- **8. bölüm:** TUM fr1\_xyz kare 0 ve 30 (≈1 s). Yer gerçeğinde dönme 6,18°, öteleme 35,4 cm. LightGlue iç değer oranı 0,664 (NN: 0,548). Dönme hatası 1,33° (NN 1,47°), öteleme yönü 3,30° (NN 1,00°); poz hatası (büyüğü) 3,30° (eşik 5°, LG §5.2'nin en sıkı AUC eşiği: GEÇTİ). İlk denemede eşiği 1° dönme seçmiştim; iki yöntem de 1,3-1,5° verdi ve ölçüt KALDI. Kalan hatanın kaynağı (kalibrasyon, yer gerçeği eş zamanlaması, tek çift) bu derste ayrıştırılmadı. Tek bir çift yöntem sıralaması için yeterli değildir; NN burada öteleme yönünde daha iyi çıktı. Konu 3 çok çiftli değerlendirme yapar.
- **9. bölüm:** Kolay çift (ardışık TUM kareleri) 3. katmanda, zor çift (graf1-graf3, büyük bakış açısı farkı) 5. katmanda durdu; LG Tablo 5'teki eğilim. Hızlanma 1,94 ve 1,50 kat. `depth_confidence` 0,8 → 0,99 → −1 taramasında durma katmanı 4 → 7 → 9. Genişlik: kolay çiftte nokta 1536'dan az, budama hiç çalışmadı (oran 0,000); zor çiftte %22,9 nokta budandı ama süre 11,55'ten 14,47 ms'ye çıktı: 2048 noktada toplama/dağıtma bedeli kazancı aştı. CPU'da da 4 katman daha hızlı: 9 katman 13 483 ms, 4 katman 8 024 ms. Bu çalıştırmada CPU başka işlerle yüklüydü; önceki çalıştırmada 704 ve 268 ms idi.

**Süre ölçümü uyarısı.** Bu makinenin GPU'su canlı bir video sistemiyle paylaşılır. GPU'da bu boyutlarda süre çekirdek başlatma süresiyle sınırlıdır: nokta sayısı 512'den 2048'e çıkınca tam model süresi nokta sayısıyla düzenli büyümedi; dalgalandı (19,3 / 18,0 / 15,4 / 16,3 ms). Aynı ayar iki çalıştırmada birkaç ms farklı çıkabilir (önceki çalıştırmada kolay çift 25,99 / 15,62 / 11,14 ms, bu çalıştırmada 23,00 / 11,88 / 8,65 ms). Okunacak eğilim: katman sayısı azaldıkça süre azalır. 5 ms'den küçük farklara anlam yükleme; Konu 3'te daha çok tekrar ve CPU/GPU ayrı ölçülür.

![Sinkhorn satır kenarı hatasının yinelemeyle üstel düşüşü ve ikili amacın artışı](gorsel/k2-sek-03.png)

*Şekil 3. Kodun 1-2. bölümü. Solda: satır kenarı hatası, log ölçek. Elle örnek 25 yinelemede makine duyarlığına iner; 512 × 400 rastgele örnek *T* = 100'de 10⁻¹⁴ düzeyindedir. Sağda: elle örnekte ikili amaç *D*(*f*, *g*) her yinelemede artar ve hızla doyar.*

![building.jpg ile homografi uygulanmış eşi arasında NN-karşılıklı ve LightGlue eşleşmeleri; yeşil doğru, kırmızı yanlış](gorsel/k2-sek-04.png)

*Şekil 4. Kodun 7. bölümü. Üstte SuperPoint + NN-karşılıklı: 806 eşleşme, 130 yanlış (kırmızı); yanlışların çoğu birbirine benzeyen pencere sıralarında. Altta SuperPoint + LightGlue: 893 eşleşme, 50 yanlış. Doğru: gerçek homografiyle izdüşüm hatası 3 pikselden küçük.*

![Uyarlamalı derinlik ve genişlikle eşleyici süreleri ve nokta sayısına göre süre](gorsel/k2-sek-05.png)

*Şekil 5. Kodun 9. bölümü. Solda: üç ayarın medyan süresi; çubuk üstündeki sayı durulan katman. Kolay çift 3., zor çift 5. katmanda durur. Zor çiftte budama (yeşil) 2048 noktada süreyi artırdı. Sağda: graf1'de nokta sayısına göre süre; GPU'da bu aralıkta süre nokta sayısıyla düzenli büyümez (başlatma sınırlı).*

**`lightglue` kullanım notları.** `SuperPoint(max_num_keypoints=2048)`; `extract(img)` girdisi [3, *H*, *W*] ya da [1, *H*, *W*], 0-1 aralığında float tensör (`numpy_image_to_torch`); çıktı sözlüğü `keypoints` [1, *n*, 2], `descriptors` [1, *n*, 256], `image_size`. `LightGlue(features="superpoint", depth_confidence=…, width_confidence=…, filter_threshold=…)`; çağrı `matcher({"image0": f0, "image1": f1})`. Çıktı: `matches` (liste, her öğe [*k*, 2] dizin çifti), `scores`, `stop` (durulan katman), `prune0/1`. Ağırlık her öznitelik türü için ayrıdır: `features` adı yanlışsa (ör. SIFT tanımlayıcısına `superpoint` ağırlığı) boyut hatası alırsın ya da anlamsız eşleşme.

### Sık yapılan hatalar

**Hata 1: Sinkhorn'u olasılık uzayında yazmak.** Belirti: `nan` ya da `inf`; ya da bütün atama bir satıra yığılır. Neden: `e^(S̄)` puan 88'i geçince float32'de taşar, küçük puanlarda sıfıra iner. Düzeltme: log uzayı ve logsumexp (5. bölüm). Kod: log uzayıyla 512 × 400'de hata 9,3×10⁻¹⁵.

**Hata 2: eşleşmeyi dustbin'li satırın en büyüğüyle seçmek.** Belirti: doğru eşleşmeler "eşsiz" sayılır, eşleşme sayısı beklenenden az. Neden: kutu sütununun kapasitesi *N*'dir; entropi kütleyi kutuya yayar. Elle örnekte A2'nin kutu olasılığı 0,554, doğru eşinin 0,407. Düzeltme: SuperGlue seçim kuralı: kutuları at, karşılıklı en büyük, *P* > 0,2.

**Hata 3: GPU'da width\_confidence'tan her zaman hız beklemek.** Belirti: budama açılınca süre değişmez ya da artar. Neden: paket GPU'da 1536 (FlashAttention) / 1024 noktanın altında budamayı hiç çalıştırmaz; üstünde toplama/dağıtma bedeli vardır. Kod: kolay çiftte budanan oran 0,000; zor çiftte %22,9 budandı ama süre 11,55'ten 14,47 ms'ye çıktı. Düzeltme: kendi nokta sayında ölç; hız için önce `depth_confidence` ve nokta sayısını ayarla.

**Hata 4: GPU süresini senkronizasyonsuz ve tek çalıştırmayla ölçmek.** Belirti: eşleyici "0,3 ms" çıkar ya da iki çalıştırma çok farklıdır. Neden: CUDA çağrıları zaman uyumsuzdur; ilk çağrı ağırlık yükleme ve çekirdek derlemesi içerir; GPU paylaşılır. Düzeltme: ısınma, `torch.cuda.synchronize()`, çok tekrar, medyan; eşleyici ve çıkarıcıyı ayrı ölç. Kod: aynı ayar iki çalıştırmada 11,88 ve 15,62 ms.

**Hata 5: extract'ın yeniden boyutlamasını unutmak.** Belirti: nokta konumları beklenen çözünürlükle uyuşmaz ya da küçük görüntü büyütülüp gereksiz yavaşlar. Neden: SuperPoint'in `preprocess_conf`'u `resize=1024`'tür; büyük kenar 1024'e getirilir (800 piksellik graf1 büyür). Noktalar sonra özgün ölçeğe geri ölçeklenir, ama tespit başka çözünürlükte yapılmıştır. Düzeltme: `extract(img, resize=None)` ya da bilinçli bir boyut seç ve yaz.

**Hata 6: öznitelik ile ağırlığı karıştırmak.** Belirti: boyut hatası (128 ≠ 256) ya da çok az eşleşme. Neden: LightGlue her öznitelik için ayrı eğitilir (`superpoint`, `disk`, `aliked`, `sift`). Düzeltme: `LightGlue(features=…)` adını çıkarıcıyla aynı seç.

**Hata 7: bozulmayı gidermeden esas matris kestirmek.** Belirti: poz hatası ve aykırı oranı büyür (bu derste ayrıca ölçülmedi). Neden: TUM fr1 karelerinde radyal bozulma büyüktür (*k*₁ = 0,2624); `findEssentialMat` iğne deliği modelini varsayar. Düzeltme: eşleşmeleri `undistortPoints(…, P=K)` ile düzelt (Ders 4.1, 4.4).

**Hata 8: lisansı atlamak.** SuperPoint ağırlıkları ve çıkarım dosyası ticari olmayan lisanslıdır; LightGlue Apache-2.0'dır. Ticari üründe SuperPoint + LightGlue doğrudan kullanılamaz.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** SuperGlue'da *M* = 3, *N* = 2. Dustbin'li *P̄*'nin kenar toplamları nedir?

a) *a* = (1, 1, 1, 1), *b* = (1, 1, 1)

b) *a* = (1, 1, 1, 2), *b* = (1, 1, 3)

c) *a* = (1, 1, 1, 3), *b* = (1, 1, 2)

d) *a* = (1, 1, 1, 0), *b* = (1, 1, 0)

**Soru 2.** Sinkhorn'un bir satır güncellemesi *f*ᵢ ← ln *a*ᵢ − logsumexpⱼ(*S̄*ᵢⱼ + *g*ⱼ) neyi garanti eder?

a) Satır ve sütun kenarlarını birlikte tam tutturur

b) Atamayı 0-1 değerli yapar

c) Birincil amacı her adımda azaltır

d) *g* sabitken ikili amacı *f*'ye göre tam en büyükler; ikili amaç azalmaz

**Soru 3.** LightGlue öz-dikkatinde bütün noktalar aynı *t* vektörü kadar kaydırılırsa puan matrisi *a*ᵢⱼ ne olur?

a) Değişmez, çünkü *R*(*p*ᵢ)ᵀ*R*(*p*ⱼ) = *R*(*p*ⱼ − *p*ᵢ)

b) Her puan *b*ᵀ*t* kadar artar

c) Değişir, çünkü konum tanımlayıcıya toplanmıştır

d) Yalnız çapraz dikkat puanları değişir

**Soru 4.** 1000 noktalı bir çiftte GPU'da `width_confidence`'ı 0,99'dan 0,9'a indirdin; süre değişmedi. En olası neden?

a) FlashAttention budamayı her zaman kapatır

b) Budama yalnız eğitimde çalışır

c) Paket, GPU'da nokta sayısı 1024 (FlashAttention ile 1536) eşiğini aşmadıkça budamayı hiç çalıştırmaz

d) `width_confidence` erken çıkış eşiğidir

**Soru 5.** LightGlue neden her katmanda denetlenebilir, SuperGlue neden yalnız son katmanda?

a) LightGlue'nun katmanları paylaşımlı parametre kullanır

b) LightGlue'nun atama başlığı tek geçişlik ucuz bir çift softmax'tır; SuperGlue'nunki 100 yinelemelik pahalı Sinkhorn'dur

c) SuperGlue'da ara katmanlarda çapraz dikkat yoktur

d) LightGlue dustbin kullandığı için

### Kendin yap

1. **Dustbin eşiği.** `S = [[4, 1], [2, 2,5]]`, *z* = 2. En iyi tam sayı kısmi atamayı ve puanını bul. *z* = 3 olunca ne değişir? Kodun `en_iyi_kismi_atama` işleviyle doğrula. **Cevap:**  Puan = Σ *S* + *z*(4 − *k*). *z* = 2: *k* = 0: 8. *k* = 1: A1-B1 4 + 6 = 10; A2-B2 2,5 + 6 = 8,5. *k* = 2: A1-B1, A2-B2 4 + 2,5 + 4 = 10,5; A1-B2, A2-B1 1 + 2 + 4 = 7. En iyi: iki eşleşme, 10,5 (A2-B2 eklemek 2,5 − 2 = 0,5 kazandırır). *z* = 3: *k* = 1 A1-B1 4 + 9 = 13; *k* = 2: 6,5 + 6 = 12,5. En iyi yalnız A1-B1: *S*₂₂ = 2,5 < *z*, A2 kutuya gider.
2. **Güven eşikleri.** *L* = 9 için `λ_ℓ`'yi ℓ = 0, 1, 4, 8 için hesapla. 3000 noktalı bir çiftte ℓ = 4'te 2880 nokta *c* > *λ*₄ ise ağ durur mu (*α* = 0,95)? **Cevap:**  *λ*₀ = 0,8 + 0,1 = 0,9; `λ_1 = 0,8 + 0,1e^(−4/9) = 0,8 + 0,1·0,641180 = 0,864118`; `λ_4 = 0,8 + 0,1e^(−16/9) = 0,8 + 0,1·0,169013 = 0,816901`; `λ_8 = 0,8 + 0,1e^(−32/9) = 0,8 + 0,1·0,028566 = 0,802857`. Oran 2880/3000 = 0,96 > 0,95: durur. Kodun 6. bölümü paketin `confidence_thresholds` tamponunu yazdırır.
3. **Sinkhorn maliyeti.** *M* = *N* = 2048. *T* = 100 Sinkhorn kaç üstel işlem ister? Çift softmax kaç? Oranı kodun 4. bölümündeki ölçülen süre oranıyla karşılaştır; fark neden olabilir? **Cevap:**  Her yinelemede iki logsumexp, her biri 2049·2049 ≈ 4,20 milyon üstel: 100·2·4,20×10⁶ = 8,40×10⁸. Çift softmax: iki softmax, 2·2048² = 8,39×10⁶. Oran ≈ 100. Ölçülen oran farklıdır: küçük işlemlerde GPU çekirdek başlatma süresi baskındır (200 ayrı logsumexp çağrısı), büyük işlemlerde bellek bant genişliği. Sayı sayımı yalnız büyüklük fikri verir; süre ölçülür.

**Yazı fikri.** Başlık: "En yakın komşudan LightGlue'ya: eşlemeyi öğrenmek". Üç şekil: (1) SuperGlue ve LightGlue mimarileri (Şekil 1), (2) dustbin'li atama matrisi (Şekil 2), (3) uyarlamalı derinliğin kolay ve zor çiftte ms etkisi (kodun süre grafiği).

## Konu 3: Proje: öznitelik eşleme karşılaştırması

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0012).** Homografinin kaç serbestliği var? Kaç nokta çifti onu tam belirler? Hangi iki durumda iki görüntü arasında homografi geçerlidir?

**Soru 2 (Ders 0009).** Lowe oran testi neyi neye böler? Eşik neden 0,8'dir?

**Soru 3 (Ders 0011).** İç değer oranı *w*, örnek boyu *s* ve istenen başarı olasılığı *P* ise RANSAC kaç yineleme ister?

### Neden gerekli

Modül 2 ve Modül 6'da dört eşleme hattı gördün: SIFT (Ders 0009), ORB (Ders 0010), SuperPoint (Ders 0026) ve LightGlue (Ders 0027). Her makale kendi tablosunda kazanır. Senin kameran, senin ışığın ve senin işlemcin için hangisinin daha iyi olduğunu makale söylemez. Bunu yalnız kendi ölçümün söyler.

Karşılaştırma üç yerde kolayca bozulur:

- **Doğruluk tanımı.** "Eşleşme doğru" demek için yer gerçeği (ground truth) gerekir. Göz kararı yetmez. Bu derste yer gerçeği bilinen bir homografidir; doğru eşleşme bir piksel eşiğiyle tanımlanır.
- **Adalet.** Bir yöntem 4000 nokta, öteki 500 nokta kullanırsa sonuç yöntemi değil bütçeyi ölçer. Görüntü boyu, nokta bütçesi, RANSAC eşiği ve çift kümesi her yöntemde aynı olmalıdır.
- **Süre.** GPU çağrısı eşzamansızdır (asynchronous); senkronsuz ölçüm yalnız kuyruğa koyma süresini verir. İlk çağrı ısınma içerir. Tek ölçüm gürültülüdür. Bu derste ısınma, tekrar ve medyan kullanıyoruz; CPU ile GPU'yu, çıkarma ile eşlemeyi ayrı yazıyoruz.

Ölçülecek üç çıktı: (1) eşleşme doğruluğu, MMA@1/3/5; (2) RANSAC sonrası homografi köşe hatası ve doğru homografi oranı; (3) kare başına milisaniye ve bellek.

**Bu makinede kamera yok.** Bu derste kamera karesi yerine OpenCV örnek görüntüsü kullanılır. `vtest.avi` sabit bir güvenlik kamerasının videosudur; IP kamera karesinin en yakın karşılığıdır. Ek olarak TUM RGB-D veri kümesinden el kamerası kareleri (`fr1/xyz`) alınır. Gerçek gündüz/gece çifti bu makinede yok. Gece koşulu bir benzetimle (karartma, gama, bulanıklık, gürültü) üretilir ve her yerde "gece benzetimi" diye anılır. Gerçek farklı açı çifti olarak `graf1`-`graf3` ve veri kümesinin yer gerçeği homografisi `H1to3p.xml` kullanılır. Kendi kameran olduğunda aynı betik kendi karelerinle çalışır (Bölüm 1, "Gerçek çiftin yer gerçeği").

### Sezgi

Bir sınav düşün. Öğrencinin cevabını puanlamak için cevap anahtarı gerekir. Homografi cevap anahtarıdır: birinci görüntüdeki her noktanın ikinci görüntüde nereye düşmesi gerektiğini söyler. Eşleyicinin verdiği her çift anahtarla karşılaştırılır. Fark *ε* pikselden küçükse eşleşme doğrudur.

Anahtarı iki yoldan elde ederiz. **Sentetik yol:** bir kareyi kendimiz bükeriz; büktüğümüz homografiyi biliriz. **Gerçek yol:** homografinin geçerli olduğu bir sahne seçeriz: düz bir duvar (graf) ya da yerinden oynamayan bir kamera (sabit kamera, *H* = *I*).

![Değerlendirme hattı: taban kare, rastgele homografi ve ışık değişimi, dört yöntem, yer gerçeğiyle denetim, üç çıktı](gorsel/k3-sek-01.png)

*Şekil 1. Değerlendirme hattı. Sentetik çiftte homografiyi biz seçeriz; gerçek çiftte homografi sahnenin geometrisinden gelir (düz yüzey ya da sabit kamera). Dört yöntem aynı çiftleri aynı nokta bütçesiyle işler. Her eşleşme yer gerçeğiyle denetlenir (çıktı 1); eşleşmelerden kestirilen homografi köşelerle denetlenir (çıktı 2); süre ve bellek ayrı ölçülür (çıktı 3).*

İki çıktı farklı soruları cevaplar. MMA "verilen eşleşmelerin yüzde kaçı doğru?" sorusunu cevaplar. Köşe hatası "bu eşleşmelerle işimi görebilir miyim?" sorusunu cevaplar. Az ama çok doğru eşleşme veren bir yöntem yüksek MMA alır; ama dört noktadan az doğru eşleşme varsa homografi bulunamaz. Bu yüzden ikisi birlikte raporlanır, yanına doğru eşleşme sayısı da yazılır.

![Köşe hatası: birinci görüntünün dört köşesi gerçek ve kestirilen homografiyle aktarılır, karşılık gelen köşeler arasındaki uzaklıkların ortalaması alınır](gorsel/k3-sek-02.png)

*Şekil 2. Köşe hatası. Birinci görüntünün dört köşesi gerçek homografi *H* ile (yeşil) ve kestirilen *Ĥ* ile (turuncu, kesikli) ikinci görüntüye aktarılır. Karşılık gelen köşelerin uzaklıklarının ortalaması köşe hatasıdır (SP Ek A, (15)). Matris elemanlarını doğrudan karşılaştırmak anlamsızdır: elemanların ölçeği farklıdır (öteleme yüzlerce, perspektif terimi binde bir). Köşeler bütün görüntüdeki etkiyi piksel cinsinden özetler.*

![Akış hâlinde kare başına süre: her yeni kare için bir çıkarma ve bir eşleme; GPU'da senkronizasyon olmadan ölçülen süre yalnız kuyruğa koymadır](gorsel/k3-sek-03.png)

*Şekil 3. Üstte akış hâlinde süre: her yeni karenin özniteliği bir kez çıkarılır ve önceki karenin saklanan özniteliğiyle eşlenir. Kare başına süre `t_çık + t_eşl`'dir, `2t_çık + t_eşl` değil. Altta GPU'nun eşzamansızlığı: Python çağrısı çekirdekleri kuyruğa koyup döner. `torch.cuda.synchronize()` olmadan durdurulan saat gerçek süreyi değil kuyruğa koyma süresini ölçer.*

### Matematik: adım adım

**Gösterim.** **x** = (*x*, *y*): birinci görüntüde nokta (piksel); **x**′: ikinci görüntüde nokta. **x̃** = (*x*, *y*, 1)ᵀ: homojen koordinat. *π*(*u*, *v*, *w*) = (*u*/*w*, *v*/*w*): homojenden kartezyene geçiş. *H*: yer gerçeği homografisi; *Ĥ*: eşleşmelerden kestirilen homografi. *ε*: piksel eşiği. *P*: çift sayısı; *p*: çift indisi. *M*ₚ: *p*. çiftteki eşleşme sayısı; `e_(p,i)`: *i*. eşleşmenin hatası. *N*: görüntü başına nokta bütçesi (burada 1024). *D*: tanımlayıcı boyu. *w*: iç değer oranı; *s*: RANSAC örnek boyu (homografide 4); *S*: yineleme sayısı. 𝟙[·]: koşul doğruysa 1, değilse 0. Metinde ondalık ayırıcı virgüldür; kod çıktısında noktadır.

#### 1. Yer gerçeği: homografi ile nokta aktarımı

Varsayım: iki görüntü arasında tek bir homografi geçerlidir. Bu, sahne düzlemse ya da kamera merkezi sabitse doğrudur (Ders 0012).

![Türetme kartı: 1. Yer gerçeği: homografi ile nokta aktarımı](gorsel/k3-tur-01.png)

*Türetme kartı: Yer gerçeği: homografi ile nokta aktarımı (adımlar numaralı).*

**Sentetik çiftin yer gerçeği.** Görüntünün dört köşesini **c**ⱼ seç. Hedef köşeyi şöyle üret: merkez etrafında ±15° döndür, [0,85; 1,15] aralığında ölçekle, her köşeyi genişliğin ve yüksekliğin ±%15'i kadar rastgele kaydır. Dört köşe çifti *H*'yi tam belirler (8 denklem, 8 bilinmeyen; Ders 0012, DLT). `cv2.getPerspectiveTransform` bu sistemi çözer. Sonra `warpPerspective` birinci kareyi *H* ile büker: ikinci görüntü *I*₂(**x**′) = *I*₁(*π*(*H*⁻¹**x̃**′)). Böylece *H* tanım gereği doğrudur. LightGlue'nun homografi ön eğitimi de dört köşeyi rastgele örnekleyerek homografi üretir (LG Ek C.3).

**Gerçek çiftin yer gerçeği.** Üç yol var:

- **Düz yüzey.** graf çifti bir duvar resmidir. Veri kümesi *H*₁₃'ü verir (`H1to3p.xml`).
- **Sabit kamera.** Kamera kıpırdamıyorsa aynı pikseldeki arka plan noktası aynı sahne noktasıdır: *H* = *I*. Gündüz ve gece karesi, sabah ve akşam karesi bu yolla ücretsiz yer gerçeği taşır. Sınır: hareket eden nesne (insan, araç) *H* = *I*'ye uymaz; o bölgedeki doğru eşleşme "yanlış" sayılır. Bu yüzden bu kategorinin MMA'sı bir alt sınırdır.
- **Yalnız dönen kamera (PTZ).** Merkez sabitse *H* = *KRK*⁻¹ (Ders 0012, *t* = 0 durumu). *K* kalibrasyondan (Ders 0013), *R* kameranın bildirdiği pan/tilt açısından gelir (Alıştırma 2).

#### 2. Yeniden boyutlamada homografinin dönüşümü

graf görüntüleri 800×640'tır. Bütün çiftleri 640 genişliğe indiriyoruz: *s* = 640/800 = 0,8. Veri kümesinin *H*₁₃'ü özgün piksellerde tanımlıdır. Küçültülmüş görüntüde hangi homografi geçerlidir?

![Türetme kartı: 2. Yeniden boyutlamada homografinin dönüşümü](gorsel/k3-tur-02.png)

*Türetme kartı: Yeniden boyutlamada homografinin dönüşümü (adımlar numaralı).*

Öteleme terimini atlayıp *S* = diag(*s*, *s*, 1) kullanırsan iki yer gerçeği arasındaki fark birinci mertebede ‖(*J* − *I*) **t**‖ pikseldir; **t** = (−0,1; −0,1) atlanan öteleme, *J* homografinin o noktadaki Jacobian'ı. graf çiftinde bu fark en çok 0,08 px, ortalama 0,07 px'tir (4 px aralıklı ızgarada ölçüldü). 1 px eşiğinde bile küçüktür; yine de yanlıştır ve kural olarak doğru *S* kullanılır. *S*'yi tamamen unutmak ise yer gerçeğini bozar. Kod bunu NCC ile denetler: graf3 *H*ₛ ile graf1'e geri bükülür ve ortak bölgede normalleştirilmiş çapraz ilinti (NCC) hesaplanır.

#### 3. Doğru eşleşme ve ortalama eşleşme doğruluğu (MMA)

![Türetme kartı: 3. Doğru eşleşme ve ortalama eşleşme doğruluğu (MMA)](gorsel/k3-tur-03.png)

*Türetme kartı: Doğru eşleşme ve ortalama eşleşme doğruluğu (MMA) (adımlar numaralı).*

**Çift başına mı, havuzlanmış mı?** Havuzlanmış oran Σₚ Σᵢ Corr/Σₚ *M*ₚ'dir. Çok eşleşme veren çift onu domine eder. Çift başına ortalama her çifte eşit ağırlık verir; zor çift (az eşleşme) sesini duyurur. Bu derste çift başına ortalama kullanılır; Elle örnek Adım 2 farkı sayıyla gösterir. "MMA" adı ve 1-10 px eğrisi D2-Net (2019) ile yaygınlaşan HPatches değerlendirmesinden gelir; o makale bu dersin kaynak listesinde yoktur, bu yüzden tanım burada açıkça yazıldı.

**MMA tek başına yetmez.** MMA kesinliktir, geri çağırma (recall) değildir. Bir yöntem yalnız en emin 10 eşleşmesini verirse MMA'sı yüksek olur. Bu yüzden çift başına doğru eşleşme sayısı Σᵢ Corr₃(*i*) da raporlanır.

#### 4. Eşleme kuralları

- **SIFT + oran testi.** Her **d**ᵢ için L2 uzaklıkla en yakın iki komşu *d*₁ ≤ *d*₂. Kabul: *d*₁/*d*₂ < 0,8 (LOWE §7.1; SZ (4.18)). Ders 0009.
- **ORB + Hamming.** 256 bitlik tanımlayıcı; uzaklık popcount(**b**ᵢ ⊕ **b**ⱼ). Karşılıklı denetim (cross-check): *j*, *i*'nin en yakını ve *i*, *j*'nin en yakını olmalı (Ders 0010; `BFMatcher(NORM_HAMMING, crossCheck=True)`).
- **SuperPoint + LightGlue.** LightGlue her nokta için bir atama skoru üretir. Paketteki `filter_matches` iki koşul arar: karşılıklı en büyük skor ve exp(skor) > 0,1 (`filter_threshold`). Uyarlamalı derinlik ve genişlik açık: `depth_confidence=0.95`, `width_confidence=0.99` (paketin varsayılanı; Ders 0027).
- **XFeat + karşılıklı NN.** 64 boyutlu, L2 normalleştirilmiş tanımlayıcı. Benzerlik kosinüstür: **d**ᵢᵀ**d**ⱼ. Karşılıklı en yakın komşu kabul edilir; kosinüs eşiği yoktur (resmî depodaki `match_xfeat`'in varsayılanı `min_cossim=-1`). XFeat makalesi kaynak listesinde yok; yöntem kara kutu olarak, resmî kodun davranışıyla kullanılır.

Birim normlu vektörlerde ‖**a** − **b**‖² = 2 − 2**a**ᵀ**b**. Kanıt: ‖**a** − **b**‖² = **a**ᵀ**a** − 2**a**ᵀ**b** + **b**ᵀ**b** = 1 − 2**a**ᵀ**b** + 1. En büyük kosinüs en küçük L2 uzaklıktır; iki kural aynı komşuyu seçer. ∎

#### 5. Adil karşılaştırma: aynı nokta bütçesi

![Türetme kartı: 5. Adil karşılaştırma: aynı nokta bütçesi](gorsel/k3-tur-04.png)

*Türetme kartı: Adil karşılaştırma: aynı nokta bütçesi (adımlar numaralı).*

#### 6. Köşe hatası ve doğru homografi oranı

![Türetme kartı: 6. Köşe hatası ve doğru homografi oranı](gorsel/k3-tur-05.png)

*Türetme kartı: Köşe hatası ve doğru homografi oranı (adımlar numaralı).*

LightGlue aynı köşe hatasının birikimli dağılımının altındaki alanı (AUC) 1 ve 5 px'e kadar raporlar (LG §5.1). AUC bütün eşikleri tek sayıda özetler. Bu derste birikimli eğrinin kendisini çiziyoruz (Şekil 6); AUC Alıştırma olarak bırakılabilir.

#### 7. Doğruluğun hıza etkisi: RANSAC yineleme sayısı

![Türetme kartı: 7. Doğruluğun hıza etkisi: RANSAC yineleme sayısı](gorsel/k3-tur-06.png)

*Türetme kartı: Doğruluğun hıza etkisi: RANSAC yineleme sayısı (adımlar numaralı).*

Sonuç: *w* MMA'ya yakın bir niceliktir. MMA 0,5'ten 0,9'a çıkınca gereken yineleme 72'den 5'e iner (Elle örnek Adım 5). Doğru eşleyici RANSAC süresini de kısaltır. MAGSAC uyarlamalı olduğu için gerçek yineleme sayısı bu formülün verdiğine yakın ama aynı değildir.

#### 8. Süre ölçümü

![Türetme kartı: 8. Süre ölçümü](gorsel/k3-tur-07.png)

*Türetme kartı: Süre ölçümü (adımlar numaralı).*

#### 9. Bellek

"Bellek kullanımı" dört farklı niceliktir; raporda ayrı yazılır:

- **Tanımlayıcı belleği** (görüntü başına, saklama ve ağ için): *N*·*D*·*b* bayt, *b* eleman başına bayt. SIFT 1024·128·4 = 512 KiB; ORB 1024·32·1 = 32 KiB; SuperPoint 1024·256·4 = 1024 KiB; XFeat 1024·64·4 = 256 KiB. Bir harita binlerce kare saklıyorsa bu sütun belirleyicidir.
- **Model ağırlığı**: parametre sayısı × 4 bayt (float32).
- **GPU tepe belleği** (bir çift için ek): `reset_peak_memory_stats` → çıkar, eşle → `max_memory_allocated` − başlangıç. Ara etkinlikleri (SuperPoint'in 1/8 çözünürlüklü öznitelik haritası, LightGlue'nun *N*×*N* dikkat matrisleri) içerir.
- **Süreç tepe belleği** (CPU): Windows `PeakWorkingSetSize`. Bütün betik için tek sayıdır; yöntem başına ayrılamaz. Yalnız üst sınır olarak raporlanır.

#### 10. Belirsizlik: çiftler üzerinde bootstrap

![Türetme kartı: 10. Belirsizlik: çiftler üzerinde bootstrap](gorsel/k3-tur-08.png)

*Türetme kartı: Belirsizlik: çiftler üzerinde bootstrap (adımlar numaralı).*

#### 11. Sonuçların README'ye ve Medium yazısına aktarılması

Ölçüm koşulu yazılmayan sayı başkası için anlamsızdır. README'de şu sırayı izle:

1. **Küme.** Taban kareler, çift sayısı ve kategoriler; homografi örnekleme aralığı; ışık ve gece benzetiminin parametreleri; gerçek çiftler ve yer gerçeğinin kaynağı.
2. **Adalet koşulları.** Görüntü boyu, *N*, eşleme kuralları ve eşikleri, RANSAC yöntemi ve eşiği.
3. **Çıktı 1-2.** MMA@1/3/5, doğru eşleşme sayısı, köşe hatası medyanı ve doğru homografi oranı; kategori kırılımı; bootstrap aralığı.
4. **Çıktı 3.** CPU ve GPU ayrı; çıkarma ve eşleme ayrı; ısınma, tekrar, medyan; donanım ve sürümler; bellek dört satırda.
5. **Sınırlar.** Gece benzetimdir; gerçek farklı açı kategorisi tek çifttir; sabit kamera kategorisi hareketli nesne yüzünden alt sınırdır; bootstrap çiftleri bağımsız sayar; tek RANSAC eşiği; tek makine.

Kod tabloyu Markdown olarak `cikti/0028_sonuc_tablosu.md`'ye yazar; README'ye kopyalanır. Medium yazısı README'nin hikâyeleştirilmiş hâlidir: bir soru, bir şekil, bir sayı (Kendin yap sonu).

### Elle örnek

Her ara sonucu yaz. Kodun 1. bölümü aynı sayıları basar.

#### Adım 1: aktarım ve hata

`H = [[1, 0,1, 5], [0, 1, −3], [0,001, 0, 1]]`, **x** = (100, 50).

1. **x̃** = (100, 50, 1).
2. Birinci satır: 1·100 + 0,1·50 + 5 = 100 + 5 + 5 = 110.
3. İkinci satır: 0 + 50 − 3 = 47.
4. Üçüncü satır: 0,001·100 + 0 + 1 = 0,1 + 1 = 1,1. Kod: `[110. 47. 1.1]`.
5. Böl: 110/1,1 = 100; 47/1,1 = 42,7273. `x′_gt = (100; 42,7273)`.
6. Eşleyici **x**′ = (101, 44) verdi. Fark (1; 1,2727). *e* = √(1 + 1,6198) = √(2,6198) = 1,6186 px. Kod: `1.6186`.
7. *ε* = 1: yanlış. *ε* = 3: doğru. *ε* = 5: doğru. Kod: `[False, True, True]`.

#### Adım 2: MMA, çift başına ve havuzlanmış

İki çift. A çiftinde 5 eşleşme, hatalar {0,4; 1,6186; 2,5; 4,0; 12,0}. B çiftinde 2 eşleşme, hatalar {0,8; 7,0}.

1. *ε* = 1: A'da 1/5 = 0,2; B'de 1/2 = 0,5. MMA = (0,2 + 0,5)/2 = 0,35. Havuzlanmış: 2/7 = 0,2857.
2. *ε* = 3: A'da 3/5 = 0,6; B'de 0,5. MMA = 0,55. Havuzlanmış: 4/7 = 0,5714.
3. *ε* = 5: A'da 4/5 = 0,8; B'de 0,5. MMA = 0,65. Havuzlanmış: 5/7 = 0,7143.

Kod: `0.3500; 0.2857`, `0.5500; 0.5714`, `0.6500; 0.7143`. Sıra *ε* ile korunur (0,35 ≤ 0,55 ≤ 0,65). İki tanım farklı sayı verir; raporda hangisi olduğu yazılmalıdır.

#### Adım 3: oran testi ve Hamming uzaklığı

1. *d*₁ = 0,30, *d*₂ = 0,45: 0,30/0,45 = 0,6667 < 0,8: kabul.
2. *d*₁ = 0,30, *d*₂ = 0,33: 0,9091 ≥ 0,8: ret. İkinci komşu neredeyse aynı uzaklıkta; eşleşme belirsiz.
3. İki bayt: 10110010 ⊕ 10011011 = 00101001. Birler: 3. Hamming uzaklığı 3. Kod: `popcount = 3`.

#### Adım 4: köşe hatası

*H* = *I*, *Ĥ* = diag(1,002; 1,002; 1), *W* = 640, `H_img = 480`. *Ĥ* her köşeyi orijinden 1,002 kat uzaklaştırır; fark 0,002‖**c**‖.

1. (0, 0): 0.
2. (639, 0): 0,002·639 = 1,278.
3. (639, 479): √(639² + 479²) = √(408 321 + 229 441) = √(637 762) = 798,60; 0,002·798,60 = 1,5972.
4. (0, 479): 0,958.
5. Ortalama: (0 + 1,278 + 1,5972 + 0,958)/4 = 3,8332/4 = 0,9583 px. *ε* = 1'de doğru homografi. Kod: `0.9583`.

Ders: %0,2'lik ölçek hatası bile köşede 1,6 px eder. 1 px eşiği sıkıdır.

#### Adım 5: RANSAC yineleme sayısı

*s* = 4, *P* = 0,99, ln(0,01) = −4,6052.

1. *w* = 0,5: *w*⁴ = 0,0625; ln(0,9375) = −0,064539; *S* = 4,6052/0,064539 = 71,36 → 72.
2. *w* = 0,9: *w*⁴ = 0,6561; ln(0,3439) = −1,0674; *S* = 4,31 → 5.
3. *w* = 0,2: *w*⁴ = 0,0016; ln(0,9984) = −0,0016013; *S* = 2875,9 → 2876.

Kod: `71.36 -> 72`, `4.31 -> 5`, `2875.93 -> 2876`. Gece benzetiminde doğruluk 0,9'dan 0,4'e düşerse RANSAC'ın işi yaklaşık 36 kat artar: *w* = 0,4 için *w*⁴ = 0,0256; ln(0,9744) = −0,025933; *S* = 4,6052/0,025933 = 177,58 → 178. Oran 178/5 = 35,6.

#### Adım 6: maliyet, bellek ve ölçek matrisi

1. L2 kaba kuvvet: 1024·1024·128 = 134 217 728. Hamming: 1024·1024·4 = 4 194 304. Oran 32: ORB eşlemesinin ucuz olmasının kaynağı.
2. Tanımlayıcı: SIFT 1024·128·4 = 524 288 B = 512 KiB; ORB 32 768 B = 32 KiB; SuperPoint 1 048 576 B = 1024 KiB; XFeat 262 144 B = 256 KiB.
3. *s* = 0,8: 0,5*s* − 0,5 = 0,4 − 0,5 = −0,1. *x* = 100 ↦ 0,8·100 − 0,1 = 79,9. Kod: `79.9`.

### Kod: değerlendirme betiği ve tablo üretimi

Dosya: `asama-4/kod/0028_eslesme_karsilastirma.py`. GPU betiğidir; tek GPU süreci kuralı için kilitli çalıştırıcıyla başlatılır: `asama-4\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-4\.venv-gpu\Scripts\python.exe asama-4\kod\0028_eslesme_karsilastirma.py`. Sürenin çoğu CPU'daki SuperPoint + LightGlue ölçümüdür. Tohum sabit (`default_rng(0)`, `torch.manual_seed(0)`, `cv2.setRNGSeed(0)`); iki çalıştırmada süreler ve süreç belleği dışındaki bütün sayılar aynı çıktı. Ortam: Python 3.12.10, NumPy 2.5.4, OpenCV contrib 5.1.0, torch 2.15.0+cu132, kornia 0.9.2, `lightglue` (resmî depo, `asama-4/veri/repolar/LightGlue`), Windows 11, AMD Ryzen 7 9700X, RTX 5070 Ti. CPU ölçümü de bu ortamda, `device="cpu"` ile yapıldı (aynı torch sürümü; torch 8, OpenCV 16 iş parçacığı). Ölçüm sırasında makinede başka işler çalışıyordu.

**Ağırlıklar ve lisans.** SuperPoint ve LightGlue ağırlıkları ilk çalıştırmada paketin GitHub sürümlerinden iner (`superpoint_v1.pth`, 4,96 MiB; `superpoint_lightglue_v0-1_arxiv.pth`, 45,3 MiB). XFeat resmî depodan `torch.hub.load("verlab/accelerated_features", "XFeat")` ile yüklendi ve çalıştırıldı (ağırlık `xfeat.pt`, 5,96 MiB); ağ yoksa betik XFeat'i atlar ve "çalıştırılmadı" yazar. SuperPoint ağırlıkları ticari olmayan lisanslıdır; ticari üründe kullanmadan önce lisansı oku. graf çiftinin yer gerçeği `H1to3p.xml` OpenCV örnek verisinden indirildi (`samples/data/H1to3p.xml`).

**Yardımcı fonksiyonlar.**

- `aktar(Hm, p)`: Bölüm 1'in üç adımı; homojen yap, çarp, son bileşene böl. Bütün betikte tek aktarım fonksiyonu budur.
- `kose_hatasi(H_gt, H_est, w, h)`: SP (15)'in içi; *Ĥ* yoksa `inf`. graf çifti 640×512 olduğundan boyut parametredir.
- `olcek_matrisi(s)`: Bölüm 2'deki *S*. `ransac_yineleme(w)`: SZ (6.30).
- `rastgele_homografi()`: dört köşeyi ±15° döndürür, [0,85; 1,15] ölçekler, ±%15 kaydırır; `getPerspectiveTransform` ile *H*. `isik_degisimi`: `a·255(g/255)^γ + b` + *σ* = 3 gürültü, *a* ∈ [0,6; 1,4], *γ* ∈ [0,6; 1,6], *b* ∈ [−30; 30]. `gece_benzetimi`: `0,25·255(g/255)^(2,2)`, *σ* = 1 Gauss bulanıklığı, *σ* = 4 gürültü.
- `kume_kur()`: 4 vtest + 4 TUM taban kare × 3 kategori × 2 homografi = 48 sentetik çift; graf1-graf3 (*SH*₁₃*S*⁻¹); sabit kamera vtest çiftleri (50-350, 150-650 düz; 250-550, 450-750 ikinci karede gece benzetimi). NCC ile yer gerçeği denetimi.
- Dört sınıf aynı arayüzü paylaşır: `cikar(g)` bir gri görüntüden öznitelik, `esle(f1, f2)` (*M*, 2) indeks dizisi. `SiftOran` bütçe aşımını yanıta göre keser. `SpLg.cikar` `resize=None` verir (Hata 1). `XFeatMNN` hub'ın cihaz seçimini elle değiştirir; sınıf cihazı kurulumda sabitler.
- `degerlendir`: her çift için çıkar, eşle, *e*ᵢ'yi hesapla, en az 4 eşleşme varsa MAGSAC (3 px, 0,999, en çok 10 000 yineleme), köşe hatası. `mma`: Bölüm 3, eşleşmesiz çift 0. `bootstrap_mma`: Bölüm 10, ayrı tohumla (1); çiftleri bağımsız sayar.
- `olc(f, isinma, tekrar, senk)`: 5 ısınma, 30 tekrar, `perf_counter_ns`; `senk=True` ise her ölçümün sonunda `torch.cuda.synchronize()`. `sure_olc`: öznitelikleri bir kez çıkarır; sonra çıkarmayı ve eşlemeyi ayrı ölçer. Kare p95'i iki ayrı dizinin toplamından gelir; yaklaşıktır (Bölüm 8, adım 4).
- `surec_bellegi_mib`: psutil kurulu olmadığı için Windows `GetProcessMemoryInfo` ctypes ile çağrılır. `gpu_tepe_mib`: Bölüm 9'daki GPU tepe tanımı.

```
"""Ders 0028 — Proje: öznitelik eşleme karşılaştırması.

Bölümler:
  1. Elle örnek: homografi ile aktarım, doğru eşleşme, MMA, oran testi, Hamming,
     köşe hatası, RANSAC yineleme sayısı, tanımlayıcı belleği, yeniden boyutlama
  2. Değerlendirme kümesi: sentetik çiftler (rastgele homografi + ışık / gece benzetimi),
     gerçek çiftler (graf1-graf3, sabit kamera vtest.avi), yer gerçeği denetimi
  3. Yöntemler: SIFT + oran testi, ORB + Hamming, SuperPoint + LightGlue, XFeat (isteğe bağlı);
     aynı nokta bütçesi (N = 1024)
  4. Çıktı 1: eşleşme doğruluğu, MMA@1/3/5 ve eğri; kategori kırılımı; bootstrap aralığı
  5. Çıktı 2: MAGSAC sonrası köşe hatası ve doğru homografi oranı
  6. Çıktı 3: kare başına ms (CPU ve GPU ayrı; çıkarma ve eşleme ayrı; ısınma ve medyan)
  7. Bellek: tanımlayıcı, model ağırlığı, GPU tepe belleği, süreç tepe belleği
  8. Sonuç tablosu (Markdown, README için) ve şekiller

Bu makinede kamera yok. Kamera karesi yerine OpenCV örnekleri (vtest.avi: sabit güvenlik
kamerası videosu, graf1/graf3 + H1to3p.xml) ve TUM RGB-D kareleri (el kamerası) kullanılır.
GPU betiğidir: araclar/gpu_calistir.py ile çalıştır. Süreler bu makineye özgüdür.
"""
import ctypes
import ctypes.wintypes as wt
import platform
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "opencv"
TUM = KOK.parent / "veri" / "tum" / "rgbd_dataset_freiburg1_xyz" / "rgb"
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
W, H = 640, 480                            # bütün çiftlerin boyutu
N_BUTCE = 1024                             # görüntü başına nokta bütçesi (LG §5.1)
ESIKLER = (1, 3, 5)                        # piksel eşikleri
RANSAC_ESIK = 3.0                          # bütün yöntemlerde aynı MAGSAC eşiği
sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf
np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)             # tohum sabit
torch.manual_seed(0)
cv2.setRNGSeed(0)


def baslik(s):
    print()
    print(f"== {s} ==")


# ---------------------------------------------------------------- ortak geometri
def aktar(Hm, p):
    """(n,2) noktaları homografiyle aktar: homojen koordinat, sonra w'ye böl (SZ (2.21))."""
    ph = np.hstack([p, np.ones((len(p), 1))]) @ Hm.T
    return ph[:, :2] / ph[:, 2:3]


def kose_hatasi(H_gt, H_est, w=W, h=H):
    """Dört köşenin ortalama aktarım farkı (SP Ek A, (15)). H_est yoksa sonsuz."""
    if H_est is None:
        return np.inf
    c = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)
    return float(np.mean(np.linalg.norm(aktar(H_gt, c) - aktar(H_est, c), axis=1)))


def ransac_yineleme(w, s=4, p=0.99):
    """SZ (6.30): S = ln(1-P) / ln(1-w^s)."""
    return int(np.ceil(np.log(1 - p) / np.log(1 - w ** s)))


def olcek_matrisi(s):
    """cv2.resize piksel merkezi kuralı: x' = s(x + 0.5) - 0.5."""
    return np.array([[s, 0, 0.5 * s - 0.5], [0, s, 0.5 * s - 0.5], [0, 0, 1.0]])


# ---------------------------------------------------------------- 1. elle örnek
def elle_ornek():
    baslik("1. Elle örnek")
    Hm = np.array([[1, 0.1, 5], [0, 1, -3], [0.001, 0, 1]])
    x1 = np.array([[100.0, 50.0]])
    ph = np.array([100, 50, 1.0]) @ Hm.T
    x2_gt = aktar(Hm, x1)[0]
    e = float(np.linalg.norm(x2_gt - np.array([101.0, 44.0])))
    print("H x1 (homojen):", ph, "-> aktarılan nokta:", x2_gt)
    print(f"eşleşen nokta (101, 44); hata e = {e:.4f} px; doğru mu @1/3/5:",
          [e <= t for t in ESIKLER])
    assert abs(x2_gt[1] - 47 / 1.1) < 1e-12

    hatalar = [np.array([0.4, e, 2.5, 4.0, 12.0]), np.array([0.8, 7.0])]
    for t in ESIKLER:
        makro = np.mean([np.mean(h <= t) for h in hatalar])
        mikro = np.mean(np.concatenate(hatalar) <= t)
        print(f"MMA@{t}: çift başına ortalama = {makro:.4f}; havuzlanmış = {mikro:.4f}")

    for d1, d2 in [(0.30, 0.45), (0.30, 0.33)]:
        print(f"oran testi d1={d1}, d2={d2}: d1/d2 = {d1 / d2:.4f} -> "
              f"{'kabul' if d1 / d2 < 0.8 else 'ret'}")
    a, b = 0b10110010, 0b10011011
    print(f"Hamming: {a:08b} XOR {b:08b} = {a ^ b:08b}; popcount = {bin(a ^ b).count('1')}")

    H_hat = np.diag([1.002, 1.002, 1.0])
    c = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], float)
    tek = np.linalg.norm(aktar(np.eye(3), c) - aktar(H_hat, c), axis=1)
    print("köşe farkları:", tek, "ortalama:", f"{tek.mean():.4f}",
          "| kose_hatasi():", f"{kose_hatasi(np.eye(3), H_hat):.4f}")

    for w in (0.2, 0.5, 0.9):
        print(f"RANSAC yineleme (s=4, P=0.99), w = {w}: "
              f"{np.log(0.01) / np.log(1 - w ** 4):.2f} -> {ransac_yineleme(w)}")

    for ad, d, bayt in [("SIFT", 128, 4), ("ORB", 32, 1), ("SuperPoint", 256, 4), ("XFeat", 64, 4)]:
        print(f"{ad:10s} tanımlayıcı belleği: {N_BUTCE} x {d} x {bayt} B = "
              f"{N_BUTCE * d * bayt} B = {N_BUTCE * d * bayt / 1024:.0f} KiB")
    print(f"kaba kuvvet L2 eşleme (1024 x 1024 x 128): {1024 * 1024 * 128:,} çarpma-toplama")
    print(f"kaba kuvvet Hamming (1024 x 1024 x 4 sözcük): {1024 * 1024 * 4:,} XOR + popcount")
    S = olcek_matrisi(0.8)
    print("ölçek matrisi s = 0.8:\n", S, "\n x = 100 ->", aktar(S, np.array([[100.0, 0]]))[0, 0])


# ---------------------------------------------------------------- 2. veri
def dosya_denetle():
    gerek = ["vtest.avi", "graf1.png", "graf3.png", "H1to3p.xml"]
    eksik = [a for a in gerek if not (VERI / a).exists()]
    if eksik or not TUM.exists():
        print("Eksik dosya. İndir ve", VERI, "altına koy:")
        for a in eksik:
            print("  ", ADRES + a)
        if not TUM.exists():
            print("   TUM fr1/xyz: https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download")
        sys.exit(1)


def video_kareleri(indisler):
    cap = cv2.VideoCapture(str(VERI / "vtest.avi"))
    kareler = {}
    for i in indisler:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, k = cap.read()
        assert ok, f"vtest.avi kare {i} okunamadı"
        kareler[i] = cv2.resize(cv2.cvtColor(k, cv2.COLOR_BGR2GRAY), (W, H),
                                interpolation=cv2.INTER_AREA)
    cap.release()
    return kareler


def tum_kareleri(indisler):
    adlar = sorted(TUM.glob("*.png"))
    return {i: cv2.imread(str(adlar[i]), cv2.IMREAD_GRAYSCALE) for i in indisler}


def rastgele_homografi(rho=0.15, aci=15.0):
    """Köşeleri döndür, ölçekle, rastgele kaydır; 4 köşeden H (Ders 0012, DLT)."""
    c = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float64)
    m = c.mean(0)
    t = np.deg2rad(rng.uniform(-aci, aci))
    s = rng.uniform(0.85, 1.15)
    R = s * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    d = (c - m) @ R.T + m + rng.uniform(-rho, rho, (4, 2)) * np.array([W, H])
    return cv2.getPerspectiveTransform(c.astype(np.float32), d.astype(np.float32)).astype(np.float64)


def isik_degisimi(g):
    a, gam, b = rng.uniform(0.6, 1.4), rng.uniform(0.6, 1.6), rng.uniform(-30, 30)
    y = a * 255.0 * (g / 255.0) ** gam + b + rng.normal(0, 3, g.shape)
    return np.clip(y, 0, 255).astype(np.uint8)


def gece_benzetimi(g):
    """Karanlık + gama + bulanıklık + algılayıcı gürültüsü. Gerçek gece karesi değildir."""
    y = 0.25 * 255.0 * (g / 255.0) ** 2.2
    y = cv2.GaussianBlur(y, (0, 0), 1.0) + rng.normal(0, 4, g.shape)
    return np.clip(y, 0, 255).astype(np.uint8)


def ncc(a, b, maske):
    a, b = a[maske].astype(float), b[maske].astype(float)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def kume_kur():
    baslik("2. Değerlendirme kümesi")
    dosya_denetle()
    taban = {}
    for i, k in video_kareleri([0, 200, 400, 600]).items():
        taban[f"vtest{i}"] = k
    for i, k in tum_kareleri([0, 200, 400, 600]).items():
        taban[f"tum{i}"] = k
    ciftler = []                           # (ad, kategori, g1, g2, H_gt)
    for ad, g in taban.items():
        for kat in ("geometri", "isik", "gece"):
            for j in range(2):
                Hm = rastgele_homografi()
                g2 = cv2.warpPerspective(g, Hm, (W, H), flags=cv2.INTER_LINEAR)
                if kat == "isik":
                    g2 = isik_degisimi(g2)
                elif kat == "gece":
                    g2 = gece_benzetimi(g2)
                ciftler.append((f"{ad}-{kat}{j}", kat, g, g2, Hm))
    # gerçek çift 1: graf1 -> graf3, yer gerçeği H1to3p.xml (800x640 -> 640x512)
    g1 = cv2.imread(str(VERI / "graf1.png"), cv2.IMREAD_GRAYSCALE)
    g3 = cv2.imread(str(VERI / "graf3.png"), cv2.IMREAD_GRAYSCALE)
    fs = cv2.FileStorage(str(VERI / "H1to3p.xml"), cv2.FILE_STORAGE_READ)
    H13 = fs.getNode("H13").mat()
    fs.release()
    s = W / g1.shape[1]
    S = olcek_matrisi(s)
    H13s = S @ H13 @ np.linalg.inv(S)
    H13s /= H13s[2, 2]
    hg = int(round(g1.shape[0] * s))
    g1s = cv2.resize(g1, (W, hg), interpolation=cv2.INTER_AREA)
    g3s = cv2.resize(g3, (W, hg), interpolation=cv2.INTER_AREA)
    # yer gerçeği denetimi: graf3'ü H ile graf1'e geri çarpıt, ortak bölgede NCC
    for ad, Hd in [("S H S^-1", H13s), ("ölçeksiz H (yanlış)", H13)]:
        geri = cv2.warpPerspective(g3s, Hd, (W, hg), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        maske = cv2.warpPerspective(np.full_like(g3s, 255), Hd, (W, hg),
                                    flags=cv2.WARP_INVERSE_MAP) > 0
        print(f"graf1 ile geri çarpıtılmış graf3 NCC, {ad}: {ncc(g1s, geri, maske):.4f}")
    # graf çifti 640x512; köşe hatası bu boyutla hesaplanır
    ciftler.append(("graf1-graf3", "graf", g1s, g3s, H13s))
    # gerçek çift 2: sabit kamera, farklı zaman (H = I); ikisinde gece benzetimi
    vk = video_kareleri([50, 350, 150, 650, 250, 550, 450, 750])
    for (a, b), gece in zip([(50, 350), (150, 650), (250, 550), (450, 750)],
                            [False, False, True, True]):
        g2 = gece_benzetimi(vk[b]) if gece else vk[b]
        kat = "sabit-gece" if gece else "sabit"
        ciftler.append((f"vtest{a}-{b}", kat, vk[a], g2, np.eye(3)))
    kat_say = {}
    for c in ciftler:
        kat_say[c[1]] = kat_say.get(c[1], 0) + 1
    print("çift sayısı:", len(ciftler), "| kategoriler:", kat_say)
    ort = {k: float(np.mean([c[3].mean() for c in ciftler if c[1] == k])) for k in kat_say}
    print("ikinci görüntünün ortalama parlaklığı:", {k: round(v, 1) for k, v in ort.items()})
    # sentetik H denetimi: H, dört köşeyi hedefe götürür
    Hm = ciftler[0][4]
    c = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], float)
    hedef = aktar(Hm, c)
    Hm2 = cv2.getPerspectiveTransform(c.astype(np.float32), hedef.astype(np.float32))
    print(f"sentetik H yeniden kestirim farkı (köşe hatası): {kose_hatasi(Hm, Hm2):.2e} px "
          f"(eşik 1e-3: {'geçti' if kose_hatasi(Hm, Hm2) < 1e-3 else 'KALDI'})")
    return taban, ciftler


# ---------------------------------------------------------------- 3. yöntemler
class SiftOran:
    ad = "SIFT + oran"

    def __init__(self):
        self.det = cv2.SIFT_create(nfeatures=N_BUTCE)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

    def cikar(self, g):
        kp, d = self.det.detectAndCompute(g, None)
        if len(kp) > N_BUTCE:              # çoklu yönelim bütçeyi aşabilir: yanıta göre kes
            sira = np.argsort([-k.response for k in kp])[:N_BUTCE]
            kp, d = [kp[i] for i in sira], d[sira]
        return np.array([k.pt for k in kp], np.float64).reshape(-1, 2), d

    def esle(self, f1, f2):
        if f1[1] is None or f2[1] is None or len(f2[1]) < 2:
            return np.zeros((0, 2), int)
        knn = self.bf.knnMatch(f1[1], f2[1], k=2)
        m = [(a.queryIdx, a.trainIdx) for a, b in knn if a.distance < 0.8 * b.distance]
        return np.array(m, int).reshape(-1, 2)


class OrbHamming:
    ad = "ORB + Hamming"

    def __init__(self):
        self.det = cv2.ORB_create(nfeatures=N_BUTCE)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def cikar(self, g):
        kp, d = self.det.detectAndCompute(g, None)
        return np.array([k.pt for k in kp], np.float64).reshape(-1, 2), d

    def esle(self, f1, f2):
        if f1[1] is None or f2[1] is None:
            return np.zeros((0, 2), int)
        m = self.bf.match(f1[1], f2[1])
        return np.array([(a.queryIdx, a.trainIdx) for a in m], int).reshape(-1, 2)


class SpLg:
    ad = "SuperPoint + LightGlue"

    def __init__(self, cihaz):
        from lightglue import LightGlue, SuperPoint
        self.cihaz = torch.device(cihaz)
        self.sp = SuperPoint(max_num_keypoints=N_BUTCE).eval().to(self.cihaz)
        self.lg = LightGlue(features="superpoint").eval().to(self.cihaz)

    @torch.inference_mode()
    def cikar(self, g):
        t = torch.from_numpy(g).to(self.cihaz).float()[None] / 255.0
        return self.sp.extract(t, resize=None)

    @torch.inference_mode()
    def esle(self, f1, f2):
        out = self.lg({"image0": f1, "image1": f2})
        return out["matches"][0].cpu().numpy().astype(int).reshape(-1, 2)

    @staticmethod
    def noktalar(f):
        return f["keypoints"][0].cpu().numpy().astype(np.float64)


class XFeatMNN:
    ad = "XFeat + karşılıklı NN"

    def __init__(self, cihaz):
        self.cihaz = torch.device(cihaz)
        self.xf = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True,
                                 top_k=N_BUTCE, trust_repo=True, verbose=False)
        self.xf.dev = self.cihaz           # sınıf cihazı kurulumda seçer; elle taşı
        self.xf.net.to(self.cihaz)

    @torch.inference_mode()
    def cikar(self, g):
        t = torch.from_numpy(g).to(self.cihaz).float()[None, None] / 255.0
        return self.xf.detectAndCompute(t, top_k=N_BUTCE)[0]

    @torch.inference_mode()
    def esle(self, f1, f2):
        i0, i1 = self.xf.match(f1["descriptors"], f2["descriptors"], min_cossim=-1)
        return np.stack([i0.cpu().numpy(), i1.cpu().numpy()], 1).astype(int).reshape(-1, 2)

    @staticmethod
    def noktalar(f):
        return f["keypoints"].cpu().numpy().astype(np.float64)


def noktalar(yontem, f):
    return yontem.noktalar(f) if hasattr(yontem, "noktalar") else f[0]


# ---------------------------------------------------------------- 4-5. değerlendirme
def degerlendir(yontem, ciftler):
    sonuc = []
    for ad, kat, g1, g2, Hm in ciftler:
        f1, f2 = yontem.cikar(g1), yontem.cikar(g2)
        p1, p2 = noktalar(yontem, f1), noktalar(yontem, f2)
        m = yontem.esle(f1, f2)
        q1, q2 = p1[m[:, 0]], p2[m[:, 1]]
        hata = np.linalg.norm(aktar(Hm, q1) - q2, axis=1) if len(m) else np.zeros(0)
        H_est = None
        if len(m) >= 4:
            H_est, _ = cv2.findHomography(q1, q2, cv2.USAC_MAGSAC, RANSAC_ESIK,
                                          confidence=0.999, maxIters=10000)
        sonuc.append(dict(ad=ad, kat=kat, n1=len(p1), n2=len(p2), m=len(m), hata=hata,
                          ke=kose_hatasi(Hm, H_est, g1.shape[1], g1.shape[0]),
                          q1=q1, q2=q2))
    return sonuc


def mma(sonuc, t):
    """Çift başına doğru oranı, sonra çiftlerin ortalaması; eşleşmesiz çift 0 sayılır."""
    return float(np.mean([np.mean(r["hata"] <= t) if r["m"] else 0.0 for r in sonuc]))


def bootstrap_mma(sonuc, t, tekrar=2000):
    oran = np.array([np.mean(r["hata"] <= t) if r["m"] else 0.0 for r in sonuc])
    r2 = np.random.default_rng(1)
    ort = oran[r2.integers(0, len(oran), (tekrar, len(oran)))].mean(1)
    return np.percentile(ort, [2.5, 97.5])


# ---------------------------------------------------------------- 6-7. süre ve bellek
def olc(f, isinma=5, tekrar=30, senk=False):
    for _ in range(isinma):
        f()
    if senk:
        torch.cuda.synchronize()
    t = np.empty(tekrar)
    for i in range(tekrar):
        b = time.perf_counter_ns()
        f()
        if senk:
            torch.cuda.synchronize()       # CUDA çekirdekleri eşzamansız: bitmesini bekle
        t[i] = (time.perf_counter_ns() - b) / 1e6
    return t


def sure_olc(yontem, g1, g2, senk):
    f1, f2 = yontem.cikar(g1), yontem.cikar(g2)
    tc = olc(lambda: yontem.cikar(g1), senk=senk)
    te = olc(lambda: yontem.esle(f1, f2), senk=senk)
    return float(np.median(tc)), float(np.median(te)), float(np.percentile(tc + te, 95))


class _PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def surec_bellegi_mib():
    """Windows: süreç çalışma kümesi ve tepe değeri (MiB)."""
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    k32 = ctypes.WinDLL("kernel32")
    psapi = ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = wt.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(_PMC), wt.DWORD]
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize / 2 ** 20, pmc.PeakWorkingSetSize / 2 ** 20


def gpu_tepe_mib(yontem, g1, g2):
    torch.cuda.synchronize()
    taban = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    f1, f2 = yontem.cikar(g1), yontem.cikar(g2)
    yontem.esle(f1, f2)
    torch.cuda.synchronize()
    return taban / 2 ** 20, (torch.cuda.max_memory_allocated() - taban) / 2 ** 20


def parametre_mib(*moduller):
    return sum(p.numel() * p.element_size() for m in moduller for p in m.parameters()) / 2 ** 20


# ---------------------------------------------------------------- 8. şekiller
RENK = {"SIFT + oran": "#1f5fbf", "ORB + Hamming": "#c2571a",
        "SuperPoint + LightGlue": "#1a7f37", "XFeat + karşılıklı NN": "#7a3fb5"}


def sekil_eslesmeler(sonuclar, ciftler, ad):
    i = [c[0] for c in ciftler].index(ad)
    g1, g2 = ciftler[i][2], ciftler[i][3]
    n = len(sonuclar)
    fig, eks = plt.subplots(n, 1, figsize=(10, 3.3 * n))
    for ax, (yad, son) in zip(np.atleast_1d(eks), sonuclar.items()):
        r = son[i]
        tuval = np.hstack([g1, g2])
        ax.imshow(tuval, cmap="gray", vmin=0, vmax=255)
        dogru = r["hata"] <= 3
        for (a, b), d in zip(zip(r["q1"], r["q2"]), dogru):
            ax.plot([a[0], b[0] + g1.shape[1]], [a[1], b[1]], lw=0.6,
                    color="#2ca02c" if d else "#d62728", alpha=0.8)
        ax.set_title(f"{yad}: {r['m']} eşleşme, {int(dogru.sum())} doğru (3 px), "
                     f"köşe hatası {r['ke']:.2f} px", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0028_ornek_eslesmeler.png", dpi=90)
    plt.close(fig)


def sekil_mma(sonuclar, kategoriler):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    esik = np.arange(1, 11)
    for yad, son in sonuclar.items():
        a1.plot(esik, [mma(son, t) for t in esik], "o-", color=RENK[yad], label=yad)
    a1.set_xlabel("eşik ε (px)")
    a1.set_ylabel("MMA")
    a1.set_ylim(0, 1)
    a1.grid(alpha=0.3)
    a1.legend(fontsize=8)
    a1.set_title("Ortalama eşleşme doğruluğu (bütün çiftler)")
    gen = 0.8 / len(sonuclar)
    for k, (yad, son) in enumerate(sonuclar.items()):
        deg = [mma([r for r in son if r["kat"] == kat], 3) for kat in kategoriler]
        a2.bar(np.arange(len(kategoriler)) + k * gen, deg, gen, color=RENK[yad], label=yad)
    a2.set_xticks(np.arange(len(kategoriler)) + 0.4 - gen / 2)
    a2.set_xticklabels(kategoriler)
    a2.set_ylabel("MMA@3")
    a2.set_ylim(0, 1)
    a2.set_title("Kategoriye göre MMA@3")
    a2.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(CIKTI / "0028_mma.png", dpi=90)
    plt.close(fig)


def sekil_homografi_sure(sonuclar, sureler):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    e = np.linspace(0, 10, 201)
    for yad, son in sonuclar.items():
        ke = np.array([r["ke"] for r in son])
        a1.plot(e, [(ke <= t).mean() for t in e], color=RENK[yad], label=yad)
    a1.set_xlabel("köşe hatası eşiği ε (px)")
    a1.set_ylabel("doğru homografi oranı")
    a1.set_ylim(0, 1)
    a1.grid(alpha=0.3)
    a1.legend(fontsize=8)
    a1.set_title("Köşe hatasının birikimli dağılımı")
    etiket, cik, esl = [], [], []
    for (yad, cih), (tc, te, _) in sureler.items():
        etiket.append(f"{yad.split(' ')[0]}\n{cih}")
        cik.append(tc)
        esl.append(te)
    x = np.arange(len(etiket))
    a2.bar(x, cik, color="#1f5fbf", label="çıkarma (1 görüntü)")
    a2.bar(x, esl, bottom=cik, color="#c2571a", label="eşleme (1 çift)")
    a2.set_xticks(x)
    a2.set_xticklabels(etiket, fontsize=8)
    a2.set_yscale("log")
    a2.set_ylabel("ms (medyan, log)")
    a2.set_title("Kare başına süre = çıkarma + eşleme")
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(CIKTI / "0028_homografi_sure.png", dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- ana akış
def main():
    import lightglue
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, OpenCV {cv2.__version__}, "
          f"torch {torch.__version__}, CUDA {torch.cuda.is_available()}, "
          f"GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}")
    print(f"torch CPU iş parçacığı {torch.get_num_threads()}, OpenCV iş parçacığı "
          f"{cv2.getNumThreads()}, cv2.cuda aygıt sayısı {cv2.cuda.getCudaEnabledDeviceCount()}")
    elle_ornek()
    taban, ciftler = kume_kur()
    kategoriler = ["geometri", "isik", "gece", "graf", "sabit", "sabit-gece"]

    baslik("3. Yöntemler ve nokta bütçesi")
    yontemler = {"SIFT + oran": SiftOran(), "ORB + Hamming": OrbHamming(),
                 "SuperPoint + LightGlue": SpLg("cuda")}
    try:
        yontemler["XFeat + karşılıklı NN"] = XFeatMNN("cuda")
        xfeat_var = True
    except Exception as hata:              # ağ yoksa ya da depo değiştiyse: XFeat atlanır
        print("XFeat yüklenemedi, çalıştırılmadı:", repr(hata)[:200])
        xfeat_var = False
    sonuclar = {}
    for yad, y in yontemler.items():
        bas = time.perf_counter()
        sonuclar[yad] = degerlendir(y, ciftler)
        son = sonuclar[yad]
        nmax = max(max(r["n1"], r["n2"]) for r in son)
        print(f"{yad:24s} ort. nokta {np.mean([r['n1'] for r in son] + [r['n2'] for r in son]):7.1f}"
              f" | en çok {nmax:4d} (bütçe {N_BUTCE}: {'geçti' if nmax <= N_BUTCE else 'KALDI'})"
              f" | ort. eşleşme {np.mean([r['m'] for r in son]):6.1f}"
              f" | {time.perf_counter() - bas:.1f} s")

    baslik("Akıl denetimi: kimlik çifti (aynı görüntü, H = I)")
    g = taban["tum0"]
    for yad, y in yontemler.items():
        r = degerlendir(y, [("kimlik", "kimlik", g, g.copy(), np.eye(3))])[0]
        print(f"{yad:24s} eşleşme {r['m']:4d}, MMA@1 = {np.mean(r['hata'] <= 1):.4f} "
              f"(eşik 0.95: {'geçti' if np.mean(r['hata'] <= 1) >= 0.95 else 'KALDI'})")

    baslik("4. Çıktı 1: eşleşme doğruluğu (MMA)")
    print(f"{'yöntem':24s} {'MMA@1':>7s} {'MMA@3':>7s} {'MMA@5':>7s}  MMA@3 %95 bootstrap  "
          f"doğru@3/çift  monoton")
    for yad, son in sonuclar.items():
        d = [mma(son, t) for t in range(1, 11)]
        alt, ust = bootstrap_mma(son, 3)
        dogru3 = np.mean([np.sum(r["hata"] <= 3) for r in son])
        mon = all(d[i] <= d[i + 1] for i in range(9))
        print(f"{yad:24s} {d[0]:7.4f} {d[2]:7.4f} {d[4]:7.4f}  [{alt:.4f}, {ust:.4f}]     "
              f"{dogru3:8.1f}     {'evet' if mon else 'HAYIR'}")
    print("kategoriye göre MMA@3:")
    print(f"{'yöntem':24s}" + "".join(f"{k:>11s}" for k in kategoriler))
    for yad, son in sonuclar.items():
        print(f"{yad:24s}" + "".join(
            f"{mma([r for r in son if r['kat'] == k], 3):11.4f}" for k in kategoriler))

    baslik("5. Çıktı 2: MAGSAC sonrası köşe hatası ve doğru homografi oranı")
    print(f"MAGSAC eşiği {RANSAC_ESIK} px (bütün yöntemlerde aynı), güven 0.999")
    print(f"{'yöntem':24s} {'medyan':>8s} {'@1':>7s} {'@3':>7s} {'@5':>7s} {'başarısız':>9s}")
    for yad, son in sonuclar.items():
        ke = np.array([r["ke"] for r in son])
        print(f"{yad:24s} {np.median(ke):8.3f} " + " ".join(f"{np.mean(ke <= t):7.4f}" for t in ESIKLER)
              + f" {int(np.sum(~np.isfinite(ke))):9d}")
    print("gerçek çiftlerde köşe hatası (px):")
    for yad, son in sonuclar.items():
        print(f"  {yad:24s}" + "  ".join(f"{r['ad']}: {r['ke']:.2f}" for r in son
                                         if r["kat"] in ("graf", "sabit", "sabit-gece")))

    baslik("6. Çıktı 3: kare başına ms (ısınma 5, tekrar 30, medyan)")
    i_olc = [c[1] for c in ciftler].index("isik")
    g1, g2 = ciftler[i_olc][2], ciftler[i_olc][3]
    print("ölçüm çifti:", ciftler[i_olc][0], f"{W}x{H}")
    sureler = {}
    sureler[("SIFT + oran", "CPU")] = sure_olc(yontemler["SIFT + oran"], g1, g2, False)
    sureler[("ORB + Hamming", "CPU")] = sure_olc(yontemler["ORB + Hamming"], g1, g2, False)
    splg_cpu = SpLg("cpu")
    sureler[("SuperPoint + LightGlue", "CPU")] = sure_olc(splg_cpu, g1, g2, False)
    sureler[("SuperPoint + LightGlue", "GPU")] = sure_olc(yontemler["SuperPoint + LightGlue"], g1, g2, True)
    if xfeat_var:
        xf_cpu = XFeatMNN("cpu")
        sureler[("XFeat + karşılıklı NN", "CPU")] = sure_olc(xf_cpu, g1, g2, False)
        sureler[("XFeat + karşılıklı NN", "GPU")] = sure_olc(yontemler["XFeat + karşılıklı NN"], g1, g2, True)
    print(f"{'yöntem':24s} {'cihaz':5s} {'çıkarma':>8s} {'eşleme':>8s} {'kare':>8s} {'p95':>8s} {'FPS':>7s}")
    for (yad, cih), (tc, te, p95) in sureler.items():
        print(f"{yad:24s} {cih:5s} {tc:8.2f} {te:8.2f} {tc + te:8.2f} {p95:8.2f} {1000 / (tc + te):7.1f}")
    print("SIFT ve ORB GPU: ölçülmedi (pip OpenCV'de CUDA yok; aygıt sayısı "
          f"{cv2.cuda.getCudaEnabledDeviceCount()})")
    # eşzamansızlık gösterimi: senkronsuz ölçüm yalnız çekirdek kuyruğa koyma süresidir
    a = torch.randn(4096, 4096, device="cuda")
    t_yok = olc(lambda: a @ a, senk=False)
    t_var = olc(lambda: a @ a, senk=True)
    print(f"4096x4096 matris çarpımı: senkronsuz medyan {np.median(t_yok):.3f} ms; "
          f"senkronlu {np.median(t_var):.3f} ms")
    y = yontemler["SuperPoint + LightGlue"]
    t_yok = olc(lambda: y.cikar(g1), senk=False)
    t_var = olc(lambda: y.cikar(g1), senk=True)
    print(f"SuperPoint çıkarma: senkronsuz medyan {np.median(t_yok):.2f} ms; "
          f"senkronlu {np.median(t_var):.2f} ms (içeride CPU'ya dönen adım var)")
    del a

    baslik("7. Bellek")
    for yad, d, bayt in [("SIFT + oran", 128, 4), ("ORB + Hamming", 32, 1),
                         ("SuperPoint + LightGlue", 256, 4), ("XFeat + karşılıklı NN", 64, 4)]:
        if yad in yontemler:
            print(f"{yad:24s} tanımlayıcı: {N_BUTCE * d * bayt / 1024:6.0f} KiB / görüntü")
    print(f"model ağırlığı: SuperPoint {parametre_mib(y.sp):.2f} MiB, "
          f"LightGlue {parametre_mib(y.lg):.2f} MiB"
          + (f", XFeat {parametre_mib(yontemler['XFeat + karşılıklı NN'].xf.net):.2f} MiB"
             if xfeat_var else ""))
    gpu_bellek = {}
    for yad in ("SuperPoint + LightGlue", "XFeat + karşılıklı NN"):
        if yad in yontemler:
            tb, tp = gpu_tepe_mib(yontemler[yad], g1, g2)
            gpu_bellek[yad] = tp
            print(f"{yad:24s} GPU: önceden ayrılmış {tb:.1f} MiB; bir çift için ek tepe {tp:.1f} MiB")
    print(f"toplam GPU tepe (süreç): {torch.cuda.max_memory_reserved() / 2 ** 20:.1f} MiB ayrılmış "
          f"(eşik 6144: {'geçti' if torch.cuda.max_memory_reserved() < 6 * 2 ** 30 else 'KALDI'})")
    ws, pk = surec_bellegi_mib()
    print(f"süreç çalışma kümesi {ws:.0f} MiB, tepe {pk:.0f} MiB (bütün betik; yöntem başına değil)")

    baslik("8. Sonuç tablosu ve şekiller")
    satirlar = ["| Yöntem | MMA@1 | MMA@3 | MMA@5 | Köşe hatası medyan (px) | H doğru @3 px "
                "| CPU ms (çık. + eşl.) | GPU ms (çık. + eşl.) | Tanımlayıcı KiB |",
                "|---|---|---|---|---|---|---|---|---|"]
    kib = {"SIFT + oran": 512, "ORB + Hamming": 32, "SuperPoint + LightGlue": 1024,
           "XFeat + karşılıklı NN": 256}
    for yad, son in sonuclar.items():
        ke = np.array([r["ke"] for r in son])
        cpu = sureler.get((yad, "CPU"))
        gpu = sureler.get((yad, "GPU"))
        fmt = (lambda s: f"{s[0]:.1f} + {s[1]:.1f}" if s else "—")
        satirlar.append(f"| {yad} | {mma(son, 1):.3f} | {mma(son, 3):.3f} | {mma(son, 5):.3f} | "
                        f"{np.median(ke):.2f} | {np.mean(ke <= 3):.3f} | {fmt(cpu)} | {fmt(gpu)} | "
                        f"{kib[yad]} |")
    kosul = (f"\n{len(ciftler)} çift, {W}x{H} (graf 640x512), N = {N_BUTCE} nokta/görüntü, "
             f"MAGSAC eşiği {RANSAC_ESIK} px; süre: ısınma 5, tekrar 30, medyan; "
             f"OpenCV {cv2.__version__}, torch {torch.__version__}, lightglue (resmî depo), "
             f"{torch.cuda.get_device_name(0)}.\n")
    tablo = "\n".join(satirlar) + "\n" + kosul
    (CIKTI / "0028_sonuc_tablosu.md").write_text(tablo, encoding="utf-8")
    print(tablo)
    print("tablo satır sayısı:", len(satirlar), "| dosya:", "cikti/0028_sonuc_tablosu.md")
    sekil_eslesmeler(sonuclar, ciftler, "graf1-graf3")
    sekil_mma(sonuclar, kategoriler)
    sekil_homografi_sure(sonuclar, sureler)
    print("şekiller: 0028_ornek_eslesmeler.png, 0028_mma.png, 0028_homografi_sure.png")
    print("lightglue paket yolu:", Path(lightglue.__file__).parent.name)


if __name__ == "__main__":
    main()
```

Çıktı (bu makinede, son çalıştırma; ağırlıklar önceki çalıştırmada indiği için indirme satırı yok):

```
Python 3.12.10, NumPy 2.5.4, OpenCV 5.1.0, torch 2.15.0+cu132, CUDA True, GPU NVIDIA GeForce RTX 5070 Ti
torch CPU iş parçacığı 8, OpenCV iş parçacığı 16, cv2.cuda aygıt sayısı 0

== 1. Elle örnek ==
H x1 (homojen): [110.   47.    1.1] -> aktarılan nokta: [100.      42.7273]
eşleşen nokta (101, 44); hata e = 1.6186 px; doğru mu @1/3/5: [False, True, True]
MMA@1: çift başına ortalama = 0.3500; havuzlanmış = 0.2857
MMA@3: çift başına ortalama = 0.5500; havuzlanmış = 0.5714
MMA@5: çift başına ortalama = 0.6500; havuzlanmış = 0.7143
oran testi d1=0.3, d2=0.45: d1/d2 = 0.6667 -> kabul
oran testi d1=0.3, d2=0.33: d1/d2 = 0.9091 -> ret
Hamming: 10110010 XOR 10011011 = 00101001; popcount = 3
köşe farkları: [0.     1.278  1.5972 0.958 ] ortalama: 0.9583 | kose_hatasi(): 0.9583
RANSAC yineleme (s=4, P=0.99), w = 0.2: 2875.93 -> 2876
RANSAC yineleme (s=4, P=0.99), w = 0.5: 71.36 -> 72
RANSAC yineleme (s=4, P=0.99), w = 0.9: 4.31 -> 5
SIFT       tanımlayıcı belleği: 1024 x 128 x 4 B = 524288 B = 512 KiB
ORB        tanımlayıcı belleği: 1024 x 32 x 1 B = 32768 B = 32 KiB
SuperPoint tanımlayıcı belleği: 1024 x 256 x 4 B = 1048576 B = 1024 KiB
XFeat      tanımlayıcı belleği: 1024 x 64 x 4 B = 262144 B = 256 KiB
kaba kuvvet L2 eşleme (1024 x 1024 x 128): 134,217,728 çarpma-toplama
kaba kuvvet Hamming (1024 x 1024 x 4 sözcük): 4,194,304 XOR + popcount
ölçek matrisi s = 0.8:
 [[ 0.8  0.  -0.1]
 [ 0.   0.8 -0.1]
 [ 0.   0.   1. ]] 
 x = 100 -> 79.9

== 2. Değerlendirme kümesi ==
graf1 ile geri çarpıtılmış graf3 NCC, S H S^-1: 0.8592
graf1 ile geri çarpıtılmış graf3 NCC, ölçeksiz H (yanlış): 0.0136
çift sayısı: 53 | kategoriler: {'geometri': 16, 'isik': 16, 'gece': 16, 'graf': 1, 'sabit': 2, 'sabit-gece': 2}
ikinci görüntünün ortalama parlaklığı: {'geometri': 111.0, 'isik': 94.2, 'gece': 17.7, 'graf': 108.4, 'sabit': 119.0, 'sabit-gece': 14.7}
sentetik H yeniden kestirim farkı (köşe hatası): 0.00e+00 px (eşik 1e-3: geçti)

== 3. Yöntemler ve nokta bütçesi ==
SIFT + oran              ort. nokta   811.0 | en çok 1024 (bütçe 1024: geçti) | ort. eşleşme  355.8 | 3.5 s
ORB + Hamming            ort. nokta   884.4 | en çok 1024 (bütçe 1024: geçti) | ort. eşleşme  378.6 | 1.0 s
SuperPoint + LightGlue   ort. nokta   898.0 | en çok 1024 (bütçe 1024: geçti) | ort. eşleşme  523.6 | 4.4 s
XFeat + karşılıklı NN    ort. nokta  1024.0 | en çok 1024 (bütçe 1024: geçti) | ort. eşleşme  544.4 | 1.7 s

== Akıl denetimi: kimlik çifti (aynı görüntü, H = I) ==
SIFT + oran              eşleşme 1024, MMA@1 = 1.0000 (eşik 0.95: geçti)
ORB + Hamming            eşleşme 1024, MMA@1 = 1.0000 (eşik 0.95: geçti)
SuperPoint + LightGlue   eşleşme 1024, MMA@1 = 1.0000 (eşik 0.95: geçti)
XFeat + karşılıklı NN    eşleşme 1024, MMA@1 = 1.0000 (eşik 0.95: geçti)

== 4. Çıktı 1: eşleşme doğruluğu (MMA) ==
yöntem                     MMA@1   MMA@3   MMA@5  MMA@3 %95 bootstrap  doğru@3/çift  monoton
SIFT + oran               0.6660  0.7461  0.7642  [0.6726, 0.8142]        312.7     evet
ORB + Hamming             0.4210  0.8010  0.8589  [0.7664, 0.8328]        320.8     evet
SuperPoint + LightGlue    0.4512  0.8998  0.9820  [0.8798, 0.9179]        478.4     evet
XFeat + karşılıklı NN     0.3234  0.6769  0.8282  [0.6389, 0.7132]        379.0     evet
kategoriye göre MMA@3:
yöntem                     geometri       isik       gece       graf      sabit sabit-gece
SIFT + oran                  0.9306     0.9187     0.4096     0.6442     0.9464     0.4323
ORB + Hamming                0.8863     0.8485     0.6940     0.4829     0.7798     0.7742
SuperPoint + LightGlue       0.9464     0.9357     0.8232     0.8302     0.9581     0.8293
XFeat + karşılıklı NN        0.7746     0.7438     0.5259     0.4896     0.8390     0.4992

== 5. Çıktı 2: MAGSAC sonrası köşe hatası ve doğru homografi oranı ==
MAGSAC eşiği 3.0 px (bütün yöntemlerde aynı), güven 0.999
yöntem                     medyan      @1      @3      @5 başarısız
SIFT + oran                 0.398  0.6981  0.8491  0.9434         0
ORB + Hamming               0.896  0.6415  0.8491  0.9434         0
SuperPoint + LightGlue      0.560  0.8113  1.0000  1.0000         0
XFeat + karşılıklı NN       0.909  0.5283  0.9245  1.0000         0
gerçek çiftlerde köşe hatası (px):
  SIFT + oran             graf1-graf3: 2.40  vtest50-350: 0.11  vtest150-650: 0.07  vtest250-550: 0.69  vtest450-750: 1.19
  ORB + Hamming           graf1-graf3: 2.12  vtest50-350: 0.00  vtest150-650: 0.00  vtest250-550: 0.00  vtest450-750: 0.56
  SuperPoint + LightGlue  graf1-graf3: 1.62  vtest50-350: 0.10  vtest150-650: 0.32  vtest250-550: 0.51  vtest450-750: 0.69
  XFeat + karşılıklı NN   graf1-graf3: 1.17  vtest50-350: 0.20  vtest150-650: 0.00  vtest250-550: 0.47  vtest450-750: 0.67

== 6. Çıktı 3: kare başına ms (ısınma 5, tekrar 30, medyan) ==
ölçüm çifti: vtest0-isik0 640x480
yöntem                   cihaz  çıkarma   eşleme     kare      p95     FPS
SIFT + oran              CPU      27.94     2.09    30.03    37.41    33.3
ORB + Hamming            CPU       6.40     2.22     8.63    10.15   115.9
SuperPoint + LightGlue   CPU     622.42   159.60   782.02   930.92     1.3
SuperPoint + LightGlue   GPU       6.26    14.76    21.02    23.92    47.6
XFeat + karşılıklı NN    CPU      62.63     1.05    63.68   119.61    15.7
XFeat + karşılıklı NN    GPU       5.24     0.55     5.79     8.82   172.7
SIFT ve ORB GPU: ölçülmedi (pip OpenCV'de CUDA yok; aygıt sayısı 0)
4096x4096 matris çarpımı: senkronsuz medyan 0.022 ms; senkronlu 5.599 ms
SuperPoint çıkarma: senkronsuz medyan 6.91 ms; senkronlu 6.97 ms (içeride CPU'ya dönen adım var)

== 7. Bellek ==
SIFT + oran              tanımlayıcı:    512 KiB / görüntü
ORB + Hamming            tanımlayıcı:     32 KiB / görüntü
SuperPoint + LightGlue   tanımlayıcı:   1024 KiB / görüntü
XFeat + karşılıklı NN    tanımlayıcı:    256 KiB / görüntü
model ağırlığı: SuperPoint 4.96 MiB, LightGlue 45.21 MiB, XFeat 5.89 MiB
SuperPoint + LightGlue   GPU: önceden ayrılmış 56.1 MiB; bir çift için ek tepe 304.3 MiB
XFeat + karşılıklı NN    GPU: önceden ayrılmış 56.1 MiB; bir çift için ek tepe 40.5 MiB
toplam GPU tepe (süreç): 638.0 MiB ayrılmış (eşik 6144: geçti)
süreç çalışma kümesi 2275 MiB, tepe 2471 MiB (bütün betik; yöntem başına değil)

== 8. Sonuç tablosu ve şekiller ==
| Yöntem | MMA@1 | MMA@3 | MMA@5 | Köşe hatası medyan (px) | H doğru @3 px | CPU ms (çık. + eşl.) | GPU ms (çık. + eşl.) | Tanımlayıcı KiB |
|---|---|---|---|---|---|---|---|---|
| SIFT + oran | 0.666 | 0.746 | 0.764 | 0.40 | 0.849 | 27.9 + 2.1 | — | 512 |
| ORB + Hamming | 0.421 | 0.801 | 0.859 | 0.90 | 0.849 | 6.4 + 2.2 | — | 32 |
| SuperPoint + LightGlue | 0.451 | 0.900 | 0.982 | 0.56 | 1.000 | 622.4 + 159.6 | 6.3 + 14.8 | 1024 |
| XFeat + karşılıklı NN | 0.323 | 0.677 | 0.828 | 0.91 | 0.925 | 62.6 + 1.1 | 5.2 + 0.5 | 256 |

53 çift, 640x480 (graf 640x512), N = 1024 nokta/görüntü, MAGSAC eşiği 3.0 px; süre: ısınma 5, tekrar 30, medyan; OpenCV 5.1.0, torch 2.15.0+cu132, lightglue (resmî depo), NVIDIA GeForce RTX 5070 Ti.

tablo satır sayısı: 6 | dosya: cikti/0028_sonuc_tablosu.md
şekiller: 0028_ornek_eslesmeler.png, 0028_mma.png, 0028_homografi_sure.png
lightglue paket yolu: lightglue
```

#### Doğrulama özeti

- **1. bölüm:** elle örneğin bütün sayıları kodla aynı (1,6186 px; 0,35/0,55/0,65 ve 0,2857/0,5714/0,7143; 0,9583 px; 72, 5, 2876; 79,9).
- **2. bölüm:** yer gerçeği denetimi: *SH*₁₃*S*⁻¹ ile NCC 0,8592, ölçeksiz *H*₁₃ ile 0,0136. Sentetik *H* köşelerden yeniden kestirilince fark 0 (eşik 10⁻³ px: geçti).
- **3. bölüm:** dört yöntemde de en çok nokta 1024 (bütçe: geçti). Kimlik çiftinde dört yöntem de 1024 eşleşme ve MMA@1 = 1 (eşik 0,95: geçti).
- **4. bölüm:** MMA 1-10 px'te dört yöntemde de tekdüze (Bölüm 3'ün kanıtı).
- **7. bölüm:** süreç GPU tepesi 638 MiB (eşik 6144 MiB: geçti).
- **8. bölüm:** tablo 6 satır (başlık, ayraç, 4 yöntem) ve koşul satırı; `cikti/0028_sonuc_tablosu.md`'ye yazıldı.

#### Proje raporu: üç ölçülen çıktı

![Tablo](gorsel/k3-tab-01.png)

Bellek: tanımlayıcı 512 / 32 / 1024 / 256 KiB (görüntü başına); model ağırlığı SuperPoint 4,96 MiB, LightGlue 45,21 MiB, XFeat 5,89 MiB; bir çift için ek GPU tepesi SuperPoint + LightGlue 304,3 MiB, XFeat 40,5 MiB; süreç tepe çalışma kümesi 2471 MiB (bütün betik).

**Okuma.**

- **Doğruluk.** SuperPoint + LightGlue MMA@3'te önde (0,900) ve 53 çiftin hepsinde homografiyi 3 px içinde buldu. Bootstrap aralığı [0,880; 0,918] ORB'nin aralığıyla [0,766; 0,833] örtüşmüyor: fark büyük olasılıkla gerçek. SIFT [0,673; 0,814] ile ORB'nin aralıkları örtüşüyor; bu, sıranın kesin olmadığını göstermez, yalnız bu testin karar veremediğini gösterir. İki uyarı: bu bootstrap 53 çifti bağımsız sayar, ama çiftler 13 kümeden gelir (Bölüm 10); karşılaştırmada eşli farkın aralığı daha doğrudur. Kesin sıra için kümeli bootstrap ile eşli farkı hesapla.
- **Konum duyarlığı.** SIFT 1 px'te açık ara önde (MMA@1 0,666) ve köşe hatası medyanı en küçük (0,40 px). Neden: SIFT ikinci mertebe Taylor ile alt piksel konum kestirir (Ders 0009). ORB, SuperPoint ve XFeat 1 px'te 0,32-0,45'te kalır; 3 px'te sıçrar. 1 px eşiği konum duyarlığını, 3-5 px eşiği eşleşme doğruluğunu ölçer.
- **Gece benzetimi.** SIFT'in MMA@3'ü 0,93'ten 0,41'e düşer; SuperPoint + LightGlue 0,82'de kalır (Şekil 5). ORB bu benzetimde SIFT'ten iyidir (0,69). Bu sonuç benzetime aittir; gerçek gece karesinde gürültü ve far parlaması farklıdır. Kendi gündüz/gece çiftinle yinele.
- **Sabit kamera.** ORB'nin köşe hatası üç sabit çiftte 0,00'dır: ORB noktası tam sayılı piramit konumundadır; arka plan iki karede aynı piksele düşer ve MAGSAC tam *I*'yı bulur. Şekil 6'da ORB eğrisinin *ε* = 0'da 0,06'dan (3/53) başlaması bundandır.
- **Süre.** CPU'da ORB en hızlıdır (8,6 ms, 116 FPS). GPU'da XFeat en hızlıdır (5,8 ms); SuperPoint + LightGlue 21,0 ms'dir ve sürenin %70'i LightGlue'dur (14,8 ms). CPU'da SuperPoint + LightGlue 782 ms ile gerçek zamanlı değildir. Karar donanıma bağlıdır: GPU yoksa ORB ya da SIFT; GPU varsa ve doğruluk gerekiyorsa SuperPoint + LightGlue; GPU varsa ve hız gerekiyorsa XFeat.
- **XFeat.** Karşılıklı NN, eşik ve oran testi olmadan çalışır; bu yüzden MMA@3'ü en düşüktür (0,677) ama eşleşme sayısı yüksektir (544) ve MAGSAC homografiyi 5 px içinde her çiftte bulur. graf çiftinde köşe hatası en küçüktür (1,17 px). Kosinüs eşiği (`min_cossim`) eklemek MMA'yı yükseltir, eşleşme sayısını düşürür.
- **Kapsam sınırı.** Gerçek farklı açı kategorisi tek çifttir (graf1-graf3). Şekil 5'teki "graf" sütunu ve gerçek çiftlerdeki köşe hataları bu tek çiftten gelir; kategori karşılaştırması bu yüzden zayıftır. XFeat'in graf çiftindeki üstünlüğü de tek çiftin sonucudur. Müfredattaki "gerçek gündüz/gece çifti" maddesi bu derste karşılanmadı: gece yalnız benzetimdir. İkisini kapatmak için bilinen homografili gerçek diziler gerekir: HPatches'in "i\_" (ışık) ve "v\_" (açı) dizileri ya da Oxford dizileri (graf, wall: açı; leuven: gerçek ışık azalması). Bu makinede bu veriler yok. Kendi sabit kameranla gündüz ve gece karesi kaydedersen *H* = *I* ile gerçek gündüz/gece çifti elde edersin.

![graf1-graf3 çiftinde dört yöntemin eşleşmeleri; yeşil 3 px içinde doğru, kırmızı yanlış](gorsel/k3-sek-04.png)

*Şekil 4. Gerçek farklı açı çifti graf1 (sol) - graf3 (sağ). Yeşil: yer gerçeğine göre 3 px içinde; kırmızı: dışında. SuperPoint + LightGlue 530 eşleşmenin 440'ını doğru verir; SIFT 312'nin 201'ini, ORB 381'in 184'ünü, XFeat 384'ün 188'ini. SIFT ve SuperPoint + LightGlue'da kırmızılar alt bantta toplanır; ORB ve XFeat'te bütün görüntüye yayılır. Alt bant graf3'te güçlü perspektifle sıkışır ve sağ alt köşe görüntü dışına taşar (*y* = 529 > 511). Az doğru eşleşmeye rağmen XFeat'in köşe hatası en küçüktür (1,17 px): MAGSAC için doğru eşleşmenin yayılımı sayısından önemlidir.*

![Eşiğe göre MMA eğrisi ve kategoriye göre MMA@3 çubukları](gorsel/k3-sek-05.png)

*Şekil 5. Solda MMA'nın 1-10 px eşiğe göre eğrisi: SIFT 1 px'te önde, sonra düzleşir (yanlış eşleşmeleri büyük hatalıdır); öteki üçü 3-5 px'te hızla yükselir. Sağda kategoriye göre MMA@3: geometri ve ışık değişiminde dört yöntem yakın; gece benzetiminde ve sabit kamera + gece çiftlerinde SIFT ve XFeat düşer.*

![Köşe hatasının birikimli dağılımı ve kare başına süre çubukları](gorsel/k3-sek-06.png)

*Şekil 6. Solda köşe hatasının birikimli dağılımı: bir eşikte eğrinin yüksekliği o eşikteki doğru homografi oranıdır (SP (15)). SuperPoint + LightGlue yaklaşık 2,3 px'te 1'e ulaşır; SIFT ve ORB 10 px'te bile 0,96'da kalır (gece çiftlerinden ikisi). Sağda kare başına süre (log eksen; alt sınır yaklaşık 5 ms, bu yüzden XFeat GPU çubuğu kısa görünür): mavi çıkarma, turuncu eşleme. Şekil ve tablo aynı (son) çalıştırmadandır.*

#### README taslağı

Kodun yazdığı tablo README'ye bu iskeletle girer. Köşeli ayraçlı yerleri kendi düzeneğinle doldur.

```
## Öznitelik eşleme karşılaştırması

**Küme.** [n] taban kare ([kamera], [çözünürlük]); her birinden rastgele homografi
(±15°, ölçek 0.85-1.15, köşe ±%15) × {yalnız geometri, ışık, gece} × 2 = [..] sentetik çift.
Gerçek çiftler: [düz yüzey / sabit kamera gündüz-gece / PTZ], yer gerçeği [kaynak].
**Adalet.** 640x480 gri; N = 1024 nokta/görüntü; SIFT oran 0.8; ORB karşılıklı denetim;
LightGlue varsayılan (filter 0.1); XFeat karşılıklı NN; MAGSAC 3 px, güven 0.999.
**Ölçüm.** [işlemci], [GPU], OpenCV [..], torch [..]; ısınma 5, tekrar 30, medyan;
kare başına = çıkarma + eşleme (akış).

| Yöntem | MMA@1 | MMA@3 | MMA@5 | Köşe hatası medyan (px) | H doğru @3 px | CPU ms | GPU ms | Tanımlayıcı KiB |
|---|---|---|---|---|---|---|---|---|
| ... (cikti/0028_sonuc_tablosu.md) |

**Sınırlar.** [gece benzetim mi gerçek mi], [sabit kamerada hareketli nesne], [tek RANSAC eşiği].
```

### Sık yapılan hatalar

**Hata 1: SuperPoint'i paketin varsayılan boyutuyla çalıştırmak.** Belirti: SuperPoint + LightGlue öteki yöntemlerden daha yavaş ve daha çok ince ayrıntı yakalıyor görünür; çözünürlük farkı tabloda yazmaz. Neden: LightGlue paketinde `SuperPoint.extract`'in varsayılanı `resize=1024`'tür; uzun kenarı 1024'e getirir. 640×480 görüntü 1024×768'e büyütülür; noktalar sonra geri ölçeklenir. Düzeltme: `extract(img, resize=None)`; öteki yöntemlere de aynı boyutu ver. Kaynak kodu okumadan varsayılana güvenme.

**Hata 2: Bütçeyi yöntem başına bırakmak.** Belirti: SIFT tabloda daha çok doğru eşleşmeyle önde görünür; süresi de yüksektir. Neden: `SIFT_create(nfeatures=1024)` bir noktaya birden çok yönelim atar ve 1024'ü aşabilir; XFeat'in hub varsayılanı `top_k=4096`'dır. Düzeltme: bütçeyi her yöntemde açıkça ver, fazlayı skora göre kes, en büyük sayıyı denetle (kod 3. bölüm: dört yöntemde de en çok 1024). Alıştırma 1 bütçenin sonucu nasıl değiştirdiğini gösterir.

**Hata 3: Yeniden boyutlamada homografiyi dönüştürmemek.** Belirti: gerçek çiftte bütün yöntemler kötü çıkar; MMA@3 0,1'in altına düşer. Neden: veri kümesinin *H*'si özgün piksellerdedir; görüntüyü küçültünce *SHS*⁻¹ gerekir (Bölüm 2). Bu derste denendi: graf3'ü doğru *H*ₛ ile geri bükünce NCC 0,8592; ölçeksiz *H* ile 0,0136. Düzeltme: *S*'yi piksel merkezi kuralıyla kur; yer gerçeğini NCC gibi bağımsız bir yolla denetle.

**Hata 4: GPU süresini senkronsuz ölçmek.** Belirti: GPU'da süre gerçek olamayacak kadar küçük çıkar; ya da eşleme süresi bir sonraki çağrıya kayar. Neden: CUDA çekirdekleri kuyruğa girer, Python hemen döner (Şekil 3). Bu derste denendi: 4096×4096 matris çarpımı senkronsuz 0,022 ms, senkronlu 5,599 ms (250 kat). SuperPoint çıkarmasında fark küçüktür (6,91 ile 6,97 ms): içindeki `torch.where(scores > eşik)` değişken boyutlu sonuç döndürür ve CPU'yu bekletir. Bu bir rastlantıdır; güvenme. Düzeltme: her ölçümün sonunda `torch.cuda.synchronize()`; ya da `torch.cuda.Event` ile ölç.

**Hata 5: Yalnız MMA raporlamak.** Belirti: "X yöntemi %95 doğru" denir; aynı yöntemle homografi bulunamaz. Neden: MMA kesinliktir; eşleşme sayısını görmez. Üç eşleşme veren yöntemin MMA'sı 1 olabilir; homografi için en az 4 gerekir. Ayrıca çift başına ve havuzlanmış ortalama farklı sayı verir (Elle örnek Adım 2: 0,55 ile 0,5714). Düzeltme: MMA'nın yanına doğru eşleşme sayısını ve köşe hatasını koy; ortalamanın tanımını yaz.

**Hata 6: Sabit kamera çiftinde hareketli nesneyi unutmak.** Belirti: sabit kamera kategorisinde en iyi yöntem bile %96'da kalır; yanlış sayılan eşleşmelerin insanların üstünde olması beklenir (bu derste sabit kamera çiftinin eşleşme şekli çizilmedi). Neden: *H* = *I* yalnız arka plan için doğrudur; yürüyen insan üzerindeki doğru eşleşme "yanlış" sayılır. Düzeltme: sonucu alt sınır diye raporla; ya da hareketli bölgeyi maskele (ör. iki karenin farkı küçük olan pikseller) ve maskeli MMA'yı ayrıca ver.

**Hata 7: Isınmasız ve tek ölçümle süre yazmak.** Belirti: aynı yöntem bir çalıştırmada 40 ms, ötekinde 400 ms çıkar. Neden: ilk çağrı CUDA bağlamını, cuDNN seçimini ve bellek havuzunu içerir; işletim sistemi araya girer; makinede başka işler çalışır. Düzeltme: ısınma, en az 30 tekrar, medyan ve p95; donanımı, iş parçacığı sayısını ve makinenin yükünü yaz. Bu derste CPU ölçümü sırasında makinede başka süreçler çalışıyordu; p95 ile medyan arasındaki fark bunu gösterir.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** A çiftinde 4 eşleşme var; hatalar 0,5, 2, 4 ve 9 px. B çiftinde hiç eşleşme yok. Bu dersin tanımıyla MMA@3 kaçtır?

a) 0,25

b) 0,5

c) 0,333

d) Tanımsız; B çifti atılır

**Soru 2.** Bir video hattında çıkarma 6 ms, eşleme 20 ms sürüyor. Her yeni kare önceki kareyle eşleniyor. Kare başına süre kaçtır?

a) 32 ms

b) 26 ms

c) 20 ms

d) 12 ms

**Soru 3.** İki görüntü arasında *H* geçerli. İkisini de *S* matrisiyle küçültürsen küçük görüntülerde hangi homografi geçerlidir?

a) *H*

b) *SH*

c) *SHS*⁻¹

d) *S*⁻¹*HS*

**Soru 4.** Eşleşmelerin %80'i doğru (*w* = 0,8). Homografi için (*s* = 4) %99 başarı olasılığıyla en az kaç RANSAC yinelemesi gerekir?

a) 5

b) 9

c) 17

d) 72

**Soru 5.** Bir yöntem bir çiftte yalnız 3 eşleşme veriyor; üçü de 1 px içinde doğru. Bu çiftin MMA@3 değeri ve köşe hatası nedir?

a) MMA 1; köşe hatası 0

b) MMA 1; köşe hatası 1 px'ten küçük

c) MMA 0; köşe hatası sonsuz

d) MMA 1; köşe hatası sonsuz (homografi kestirilemez)

### Kendin yap

1. **Bütçeyi değiştir.** SIFT ve ORB için *N* = 512, 1024, 2048 ile bütün kümeyi değerlendir. MMA@3, çift başına doğru eşleşme sayısı, doğru homografi oranı (@3 px) ve CPU süresi nasıl değişir? MMA ile doğru eşleşme sayısı neden ters yönde gider?

**Cevap:**

Bu makinede (aynı 53 çift; süre `isik` çiftinde, medyan):

![Tablo](gorsel/k3-tab-02.png)

Bütçe artınca daha zayıf noktalar eklenir: doğru eşleşme sayısı artar, kesinlik (MMA) azalır. Eşleme süresi *N* ile hızlı büyür: ORB 512 → 2048'de 1,67 → 7,10 ms (4,3 kat); SIFT 512 → 1024'te 0,86 → 2,86 ms (3,3 kat; *N*² modeli 4 kat der). SIFT'te 1024 → 2048 artışı küçüktür (2,86 → 3,53 ms): bütçe tavandır, taban değil; görüntü 2048 güçlü nokta vermiyorsa nokta sayısı bütçenin altında kalır. Bunu nokta sayısını yazdırarak denetle. SIFT çıkarması *N*'ye pek bağlı değildir: sürenin çoğu ölçek uzayını kurmaktır (Ders 0009). 512'deki daha yüksek değer (40,46 ms) büyük olasılıkla makinenin o anki yüküdür; tek ölçüm turu bunu ayıramaz. Doğru homografi oranının tekdüze olmaması (SIFT 0,92 → 0,85 → 0,91) 53 çiftle bir iki çiftin sınırda gidip geldiğini gösterir: 1/53 = 0,019. Sonuç: bütçe tabloyu değiştirir; tabloya yazılmalıdır.

1. **PTZ kameranın yer gerçeği.** `K = [[500, 0, 320], [0, 500, 240], [0, 0, 1]]`. Kamera düşey eksen etrafında 10° döner (merkez sabit). *H* = *KRK*⁻¹'i hesapla. Ana nokta (320, 240) nereye gider? Sol üst köşe (0, 0) nereye gider? Neden ana nokta yalnız yatayda kayar?

**Cevap:**

`R = [[cos θ, 0, sin θ], [0, 1, 0], [−sin θ, 0, cos θ]]`, *θ* = 10°. NumPy ile, *h*₂₂ = 1 normalleştirmesiyle:

`H ≈ [[0,7972, 0, 111,673], [−0,0761, 0,9125, 21,0104], [−0,0003, 0, 1]]`.

Ana nokta (408,16; 240)'a gider. Kayma *f* tan *θ* = 500·0,17633 = 88,16 px. Ana noktanın ışını optik eksendir; düşey eksen etrafındaki dönme onu yatay düzlemde tutar, *y* değişmez. Sol üst köşe (111,67; 21,01)'e gider: köşede hem yatay hem düşey kayma var; perspektif terimi *h*₂₀ ≠ 0 görüntüyü yamuk yapar. Bu *H* ile PTZ kameranın iki pozisyonundaki kareler yer gerçekli çift olur; *R*'yi kameranın bildirdiği pan açısından al, *K*'yı Ders 0013'teki kalibrasyondan.

```
K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1.0]])
t = np.deg2rad(10)
R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
Hp = K @ R @ np.linalg.inv(K)
Hp /= Hp[2, 2]
print(aktar(Hp, np.array([[320., 240.], [0., 0.]])))   # [[408.1635 240.] [111.673 21.0104]]
```

1. **ORB'ye oran testi ekle.** ORB'de karşılıklı denetim yerine `knnMatch(k=2)` ve 0,8 oran testi kullan. Bütün kümede ve gece kategorisinde MMA@3, doğru eşleşme sayısı ve doğru homografi oranı nasıl değişir? İkili tanımlayıcıda oran testi neden zayıftır? **Cevap:**  Bu makinede: karşılıklı denetim MMA@3 0,8010, ort. eşleşme 378,6, doğru@3 320,8, H doğru @3 0,8491, gece MMA@3 0,6940. Oran testi MMA@3 0,7867, ort. eşleşme 324,2, doğru@3 282,2, H doğru @3 0,8302, gece MMA@3 0,5489. Oran testi ORB'de her ölçütte kötüleşti; en çok gece çiftlerinde. Neden: Hamming uzaklığı 0-256 arası tam sayıdır ve gürültülü karanlık görüntüde birçok aday benzer uzaklıktadır; *d*₁/*d*₂ kaba adımlarla değişir. Lowe'un 0,8 eşiği SIFT'in sürekli L2 uzaklık dağılımında ölçülmüştür (LOWE §7.1, Şekil 11); başka tanımlayıcıya aynen taşınmaz. Eşik her tanımlayıcı için kendi verisinde ayarlanmalıdır.

**Medium yazısı fikri.** Başlık: "Dört eşleyici, bir cevap anahtarı: geceyi kim görüyor?". Üç şekil: (1) Şekil 1'in hattı ve "sabit kamerada *H* = *I* bedava yer gerçeğidir" fikri; (2) Şekil 5'in kategori çubukları: gece benzetiminde SIFT'in düşüşü ve SuperPoint + LightGlue'nun direnci; (3) proje raporu tablosu ve Şekil 6: GPU'da 21 ms'lik öğrenilmiş hat, GPU'da 5,8 ms'lik XFeat ve CPU'da 8,6 ms'lik ORB arasında seçim, kendi bütçene göre.

## Cevaplar

### Konu 1: SuperPoint: öz-denetimli öznitelik noktası

#### Önce hatırla

**Soru 1.** *H*(3,5; 3,5; 1)ᵀ = (9,5; 1,5; 1)ᵀ: nokta (9,5; 1,5)'e gider. Geri dönüş matrisi *H*⁻¹'dir: öteleme (−6, 2). `warpPerspective` ters eşleme yapar: dst(**x**) = src(*M*⁻¹**x**). Bu derste bir ısı haritasını "geri çarpıtırken" bu kuralı kullanacağız.

**Soru 2.** *p*₀ = *e*²/(*e*² + 1 + 1) = 7,389056/9,389056 = 0,786986. Kayıp −ln *p*₀ = 0,239550. SuperPoint'in dedektör kaybı bu formülün 65 sınıflı hâlidir; her 8×8 hücre bir sınıflama örneğidir.

**Soru 3.** NMS, bir tepenin çevresindeki yüksek ama tepe olmayan pikselleri siler; her köşe tek noktayla temsil edilir. 3×3 pencerede piksel, değeri pencerenin en büyüğüne eşitse kalır. SuperPoint de çıktı ısı haritasına aynı işlemi uygular; pencere (2*r* + 1)×(2*r* + 1), genellikle *r* = 4.

#### Kendini sına

**Soru 1: c)** Doğru: üç 2×2 havuzlama boyutu 8'e böler: 480/8 = 60, 640/8 = 80. Kanal sayısı 64 konum + 1 "nokta yok" = 65. 64 kanal, "yok" atıldıktan sonraki olasılıklardır; 120×160 iki havuzlamaya karşılık gelir.

**Soru 2: a)** Doğru: softmax payda 64·*e*⁰ + *e*⁵ = 64 + 148,41 = 212,41; her konum 1/212,41 = 0,0047. 1/64, "yok" kanalını softmax'tan önce atmanın yanlış sonucudur. 0,70 "yok" kanalının olasılığıdır ve atılır. Skor tam 0 olmaz, ama 0,0047 genellikle NMS ve bütçeyle elenir.

**Soru 3: b)** Doğru: istenen *m̃*ᵢ(**x**) = *m*ᵢ(*H*ᵢ**x**). `warpPerspective(src, M)` src(*M*⁻¹**x**) hesaplar; *M*⁻¹ = *H*ᵢ için *M* = *H*ᵢ⁻¹. Bu, (9)'daki `H^(−1) f_θ (H(I))` teriminin ısı haritası karşılığıdır.

**Soru 4: d)** Doğru: pozitif 250·max(0, 1 − 0,9) = 25. Negatif max(0, 0,5 − 0,2) = 0,3. `λ_d` yalnız pozitif terimi çarpar; negatif terim sınırın altında (0,2) sıfırdır.

**Soru 5: c)** Doğru: SP §7.3 ve Şekil 8: ORB noktaları seyrek kümeler oluşturur. Tekrarlanabilirlik yalnız dedektörü ölçer; homografi doğruluğu dedektör, tanımlayıcı ve nokta dağılımının bileşkesidir. RANSAC piksel koordinatlarıyla çalışır; Hamming yalnız eşlemede kullanılır.

### Konu 2: Öğrenilmiş eşleme: SuperGlue ve LightGlue

#### Önce hatırla

**Soru 1.** Oran testi: en yakın komşu uzaklığı *d*₁, ikinci en yakın *d*₂; *d*₁/*d*₂ < *r* (ör. 0,8) değilse eşleşme atılır. Belirsiz, ayırt edici olmayan eşleşmeyi süzer. Karşılıklı denetim (mutual): *i*'nin en yakını *j* ve *j*'nin en yakını *i* olmalıdır. İkisi de her noktaya *yalnız tanımlayıcısına* bakarak karar verir. Tekrarlı yapıda (bina pencereleri) iki pencere birbirine çok benzer: ya ikisi de oran testinde atılır ya da yanlış pencere karşılıklı en yakın çıkar. Komşu noktaların nereye gittiği hiç kullanılmaz. Bu ders bu boşluğu doldurur.

**Soru 2.** 256 boyut, L2 normu 1. ‖*d* − *d*′‖² = ‖*d*‖² + ‖*d*′‖² − 2*d*ᵀ*d*′ = 2 − 2*d*ᵀ*d*′. En küçük uzaklık en büyük iç çarpım demektir. Bu yüzden en yakın komşu eşleme arg maxⱼ *d*ᵢᵀ*d*ⱼ diye de yazılır. SuperGlue ve LightGlue bu 256 boyutlu tanımlayıcıyı girdi olarak alır.

**Soru 3.** `findEssentialMat` RANSAC ile esas matris *E*'yi kestirir (en küçük örnek 5 nokta). `E = [t]_(×) R` ayrışımı dört (*R*, *t*) adayı verir. `recoverPose` her adayla iç değerleri üçgenler ve noktaların iki kameranın da önünde olduğu (pozitif derinlik, cheirality) adayı seçer. *t* yalnız yöne kadar bilinir; ölçek yoktur. Bu dersin son bölümü aynı hattı LightGlue eşleşmeleriyle kurar.

#### Kendini sına

**Soru 1: b)** Doğru: A'nın kutusu B'nin bütün noktalarını alabilir, kapasitesi *N* = 2; B'nin kutusu *M* = 3. Toplam kütle iki yanda da *M* + *N* = 5 olmalıdır (SG (9)).

**Soru 2: d)** Doğru: ∂*D*/∂*f*ᵢ = 0 koşulu tam bu güncellemedir; *D* içbükey olduğundan bu en büyük noktadır. Satır kenarı tam tutar ama sütun kenarı bozulur; 0-1 atama ancak *ε* → 0'da gelir.

**Soru 3: a)** Doğru: döner kodlama yalnız göreli konuma bağlıdır; *p*ⱼ + *t* − (*p*ᵢ + *t*) = *p*ⱼ − *p*ᵢ. Konumu toplayan, SuperGlue'nun mutlak kodlamasıdır. Çapraz dikkatte konum kodlaması hiç yoktur.

**Soru 4: c)** Doğru: toplama/dağıtma maliyeti az noktada kazancı aşar; `pruning_keypoint_thresholds` bu yüzden vardır. Erken çıkışı `depth_confidence` denetler.

**Soru 5: b)** Doğru: LG §3.5. Ucuz başlık her katmanda atama kurmayı ve kayıp koymayı mümkün kılar; bu da erken çıkışın temelidir. LightGlue'nun katmanları ayrı parametrelidir; dustbin'i SuperGlue kullanır.

### Konu 3: Proje: öznitelik eşleme karşılaştırması

#### Önce hatırla

**Soru 1.** 3×3 matris ölçek dışında tanımlıdır: 9 − 1 = 8 serbestlik (SZ (2.20)). Her nokta çifti iki denklem verir; genel konumdaki 4 çift (hiçbir üçü aynı doğru üzerinde olmayan) *H*'yi tam belirler. Geçerli olduğu iki durum: sahne bir düzlemdir ya da kamera yalnız döner (merkez sabit). Bu derste yer gerçeğini bu iki durumdan alıyoruz.

**Soru 2.** En yakın komşu uzaklığını ikinci en yakın komşu uzaklığına böler: *d*₁/*d*₂ (SZ (4.18), NNDR). Doğru eşleşmede en yakın komşu belirgin biçimde yakındır; yanlış eşleşmede iki komşu benzer uzaklıktadır. Lowe'un ölçümünde 0,8 eşiği yanlış eşleşmelerin %90'ını atar, doğruların %5'ten azını kaybeder (LOWE §7.1, Şekil 11). Bu derste SIFT için 0,8 kullanıyoruz.

**Soru 3.** Bir örneğin tamamen iç değer olma olasılığı *w*ˢ. *S* denemenin hepsinin başarısız olma olasılığı `(1 − w^s)^S`. Bunu 1 − *P*'ye eşitle ve ln al: *S* = ln(1 − *P*)/ln(1 − *w*ˢ) (SZ (6.29)-(6.30)). Homografide *s* = 4. Bu derste eşleşme doğruluğunun RANSAC süresine etkisini bu formülle bağlıyoruz.

#### Kendini sına

**Soru 1: a)** Doğru: A'da 2/4 = 0,5; B'de eşleşme yok, kural gereği 0. Ortalama (0,5 + 0)/2 = 0,25 (Bölüm 3). 0,5 B'yi atar ya da havuzlanmış orandır (2/4); bu, eşleşme veremeyen yöntemi ödüllendirir.

**Soru 2: b)** Doğru: önceki karenin özniteliği saklıdır; yeni karede bir çıkarma ve bir eşleme yapılır: 6 + 20 = 26 ms (Bölüm 8, Şekil 3). 32 ms iki çıkarmayı sayar; bu, iki bağımsız görüntünün süresidir.

**Soru 3: c)** Doğru: **x̃**′ₛ = *S***x̃**′ ∼ *SH***x̃** = *SHS*⁻¹**x̃**ₛ (Bölüm 2). *S*⁻¹*HS* büyütmenin (küçük görüntüden özgüne geçişin) formülüdür. *H*'yi olduğu gibi kullanmak graf çiftinde NCC'yi 0,86'dan 0,01'e düşürdü.

**Soru 4: b)** Doğru: *w*⁴ = 0,4096; ln(0,5904) = −0,52695; *S* = 4,6052/0,52695 = 8,74 → 9 (SZ (6.30), Bölüm 7). 5, *w* = 0,9'un; 72, *w* = 0,5'in değeridir.

**Soru 5: d)** Doğru: üç eşleşmenin üçü de doğru: *a*ₚ = 1. Ama homografi 4 nokta ister; *Ĥ* yok, köşe hatası ∞, her eşikte yanlış homografi (Bölüm 6). İki çıktının birlikte raporlanma nedeni budur (Hata 5).

## Ders özeti

- SuperPoint ortak kodlayıcı ve iki başlıktır. Dedektör 65 kanallı hücre sınıflaması yapar (64 konum ve "nokta yok"); derinlikten uzaya dönüşüm tam çözünürlüğü verir. Tanımlayıcı 256 boyutludur ve L2 normludur.
- Homografik uyarlama sözde etiket üretir: rastgele homografilerle çarpıtılmış kareler üzerinde ısı haritaları ortalanır. Nokta seçimi NMS ile yapılır; SIFT ve ORB karşısında tekrarlanabilirlik ve homografi doğruluğu ölçülür.
- SuperGlue öz ve çapraz dikkat katmanlarıyla her noktaya bağlam verir. "Eşleşme yok" kutusu kısmi atamayı sağlar; Sinkhorn yinelemesi entropili optimal taşımayı çözer.
- LightGlue dönen konum kodlamasıyla göreli konumu kullanır; atama matrisi eşleşebilirlikten ve çift softmax'tan kurulur. Erken çıkış ve budama hızı artırır; Sinkhorn kalkar.
- Karşılaştırmada doğruluk (MMA, köşe hatası) ve süre (çıkarma ve eşleme ayrı, ısınma sonrası medyan) birlikte raporlanır; koşul tablonun parçasıdır.

## Gezinme

- Önceki ders: Derin Öğrenme 4.5 — Hareket ve çok görüntülü yeniden yapılandırma (yakında)
- Sonraki ders: Derin Öğrenme 4.7 — Öğrenilmiş akış ve kalibrasyonsuz 3B (yakında)
- Aşama dizini: [Derin Öğrenme 4 — Görüntü işleme ve geometrik görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-4/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [DeTone, Malisiewicz, Rabinovich — SuperPoint: Self-Supervised Interest Point Detection and Description](https://arxiv.org/abs/1712.07629) — Konu 1: (arXiv 1712.07629, v4, 2018). §1 soru ve öz-eğitim; §3 mimari, Şekil 3; §3.1 ortak kodlayıcı; §3.2 dedektör başlığı, 65 kanal, dipnot 1 (depth to space); §3.3 tanımlayıcı başlığı (iki kübik, L2); §3.4 kayıp (1)-(6), dipnot 2; §4 Synthetic Shapes ve MagicPoint, Tablo 2, Şekil 4; §5 homografik uyarlama (7)-(10), dipnot 3, Şekil 5-6; §5.2 homografi seçimi ve *N*ₕ; §5.3 yinelemeli uyarlama; §6 uygulama ayrıntıları (katmanlar, *D* = 256, `λ_d = 250`, *m*ₚ = 1, *m*ₙ = 0,2, *λ* = 0,0001, Adam); §7.1 süre; §7.2 tekrarlanabilirlik, Tablo 3; §7.3 homografi kestirimi, Tablo 4, Şekil 8; Ek A ölçütler (11)-(15); Ek B Tablo 5, Şekil 9-13; Ek C ölçek içi ve ölçekler arası birleştirme, Şekil 14. Konu 3: (2017). §7.3 HPatches homografi kestirimi: *ε* = 3 px, en çok 1000 nokta, 480×640, en yakın komşu eşleme ve `findHomography` RANSAC (s. 7); Tablo 4 (*ε* = 1, 3, 5); Ek A: doğruluk (11), yerelleştirme hatası (12), tekrarlanabilirlik (13)-(14), köşe hatasıyla doğru homografi (15) (s. 10).

Kaynak 2: [Szeliski — Computer Vision: Algorithms and Applications](https://szeliski.org/Book/) — Konu 1: (1. baskı taslağı, 3 Eylül 2010). §3.5.1 ara değerleme: iki kübik çekirdek (3.79), *a* = −1 ve *a* = −0,5 tartışması (s. 146); §4.1.1 uyarlamalı NMS ve tekrarlanabilirlik ölçümü (s. 215). Konu 3: (1. baskı taslağı, 3 Eylül 2010). §2.1.2 izdüşümsel dönüşüm (2.20)-(2.21) (s. 37); §4.1.3 eşleme stratejileri, NNDR (4.18) (s. 230); §6.1.4 RANSAC, (6.29)-(6.30) (s. 319).

Kaynak 3: [cvg/LightGlue](https://github.com/cvg/LightGlue) — Konu 1: resmî deposu — `lightglue/superpoint.py` (`simple_nms`, `sample_descriptors`, `SuperPoint.forward`), `disk.py`, `aliked.py`; SuperPoint ağırlıkları `superpoint_v1.pth` (v0.1\_arxiv sürümü). Konu 2: `lightglue/lightglue.py` (`LearnableFourierPositionalEncoding`, `apply_cached_rotary_emb`, `CrossBlock`, `sigmoid_log_double_softmax`, `filter_matches`, `confidence_threshold`, `get_pruning_mask`, `check_if_stop`, `pruning_keypoint_thresholds`), `lightglue/superpoint.py`, README (ayarlar ve lisans). Bu derste yerel kopya kullanıldı.

Kaynak 4: [OpenCV belgesi](https://docs.opencv.org/4.x/) — Konu 1: imgproc: `warpPerspective`, `getPerspectiveTransform`, `cornerHarris`; calib3d: `findHomography`; features2d: `SIFT_create`, `ORB_create`, `BFMatcher`. Bu derste OpenCV 5.1.0 ile denendi. Konu 2: calib3d: `findEssentialMat`, `recoverPose`, `undistortPoints`, `findHomography` (`USAC_MAGSAC`); imgproc: `warpPerspective`, `getPerspectiveTransform`. OpenCV 5.1.0 ile denendi. Konu 3: features2d: `SIFT_create`, `ORB_create`, `BFMatcher` (`knnMatch`, `crossCheck`); calib3d: `findHomography` (`USAC_MAGSAC`), `getPerspectiveTransform`; imgproc: `warpPerspective` (`WARP_INVERSE_MAP`), `resize`. Bütün adlar OpenCV 5.1.0 ile denendi.

Kaynak 5: [Sarlin, DeTone, Malisiewicz, Rabinovich — SuperGlue: Learning Feature Matching with Graph Neural Networks](https://arxiv.org/abs/1911.11763) — Konu 2: (CVPR 2020; arXiv v2). §1 ve Şekil 1 ara katman fikri; §3 kısmi atama (1); §3.1 nokta kodlayıcı (2), çok katmanlı çizge ve artık ileti (3), dikkatle toplama (4)-(5), eşleme tanımlayıcısı (6); §3.2 puan (7), dustbin (8), kenarlar (9), Sinkhorn; §3.3 kayıp (10); §3.4 permütasyon eşdeğişkenliği; §4 mimari ayrıntılar (*D* = 256, *L* = 9, 4 baş, *T* = 100, 12M parametre, eşik 0,2); §5.1 Tablo 1 homografi; Ek E eğitim ayrıntıları, etiket eşikleri, normalleştirme.

Kaynak 6: [Lindenberger, Sarlin, Pollefeys — LightGlue: Local Feature Matching at Light Speed](https://arxiv.org/abs/2306.13643) — Konu 2: (ICCV 2023). §3 problem; §3.1 dikkat birimi (1)-(2), döner kodlama (3)-(4), çift yönlü çapraz dikkat (5); §3.2 puan (6), eşleşebilirlik (7), atama (8); §3.3 güven (9), çıkış ölçütü (10), budama; §3.4 kayıp (11); §3.5 SuperGlue ile karşılaştırma; §4 eğitim reçetesi; Tablo 1, 2, 3, 5, 8, 11; Şekil 5, 7, 11; Ek C.1 eşik (12) ve budama ölçütü (13), C.3 homografi ön eğitimi, C.4 MegaDepth ince ayarı. Konu 3: (2023). §5.1 homografi kestirimi: 3 px'te kesinlik ve geri çağırma, dört köşenin ortalama hatası, AUC @1/5 px, her yöntem için ayrı ayarlanan RANSAC eşiği, 1024 SuperPoint noktası (s. 6); Ek C.3 rastgele dört köşeyle homografi örnekleme ve fotometrik bozma (s. 14); Ek C.5 HPatches ayrıntıları, OpenCV `USAC_MAGSAC` (s. 15).

Kaynak 7: [Lowe — Distinctive Image Features from Scale-Invariant Keypoints](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf) — Konu 3: (IJCV 2004). §7.1 anahtar nokta eşleme: en yakın / ikinci en yakın uzaklık oranı, 0,8 eşiği, Şekil 11 (s. 20).

Kaynak 8:  — Konu 3: LightGlue resmî deposu (cvg/LightGlue): `SuperPoint.extract`, `LightGlue` varsayılanları ve `filter_matches` kaynak kodundan okundu. XFeat (verlab/accelerated\_features, 2024) makalesi kaynak listesinde yok; yalnız resmî kodun `detectAndCompute` ve `match` davranışı kullanıldı.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
