# Derin Öğrenme 5.6 — Açık sözlüklü tanıma: CLIP, SigLIP ve açık sözlüklü tespit

Derin Öğrenme Türkçe · Aşama 5 · Ders 5.6 · Okuma süresi: yaklaşık 110 dk

**Bu dersin sonunda:**

- CLIP'in ikili kodlayıcısını ve simetrik InfoNCE kaybını yazar, sıfır atışlı sınıflandırmayı istem şablonları ve topluluğuyla kurar, SigLIP'in sigmoid kaybını softmax ile karşılaştırırsın.
- Kapalı küme ile açık sözlüklü tespit farkını açıklar, OWLv2, Grounding DINO ve YOLO-World'ün bölge-metin hizalamasını karşılaştırır, istem duyarlılığı ve eşik kalibrasyonunu ölçersin.
- CLIP ve SigLIP 2 ile sıfır atışlı sınıflandırıcı kurar, üç açık sözlüklü dedektörü kendi karelerinde mAP ve gecikmeyle karşılaştırırsın.

## Bu derste

- Konu 1: CLIP ve SigLIP: metin-görüntü hizalama
- Konu 2: Açık sözlüklü tespit: Grounding DINO, OWLv2, YOLO-World

## Konu 1: CLIP ve SigLIP: metin-görüntü hizalama

### Önce hatırla

Ön koşul: [Ders 0011](0011-kontrastif-ogrenme-simclr.html) (InfoNCE). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0011](0011-kontrastif-ogrenme-simclr.html)): Batch'te *n* eşleşmiş çift var ve bütün logitler birbirine eşit. *n* yönlü softmax çapraz entropisi kaç olur?

**Soru 2.** Soru 2 ([Aşama 3, Ders 0007](../../asama-3/lessons/0007-softmax-capraz-entropi-gradyani.html)): Logit vektörü *z*, hedef sınıf *j*. *L* = −ln softmax(*z*)ⱼ için ∂*L*/∂*z*ₖ nedir? Bütün *k* üzerinden toplamı kaçtır?

**Soru 3.** Soru 3 (ikili sınıflandırma): *σ*(*l*) = 1/(1 + *e*⁻ˡ), etiket *z* ∈ {+1, −1}. *L* = −ln *σ*(*z* *l*) için ∂*L*/∂*l* nedir?

### Neden gerekli

Şimdiye kadarki sınıflandırıcıların çıktı katmanı sabitti: ImageNet için 1000 satırlık bir ağırlık matrisi. Yeni bir sınıf eklemek, yeniden etiketleme ve yeniden eğitim demekti. CLIP bu bağı koparır. Görüntü ile bir cümleyi aynı vektör uzayına koyar. Sınıf, bir cümle olur: "a photo of a zebra". Sınıflandırıcının ağırlığı, bu cümlenin gömmesidir. Etiketsiz yeni sınıf için tek gereken bir ad.

Bu dersin çıktıları sonraki işlerin temeli:

- **Açık sözlüklü tespit** ([Ders 0023](0023-acik-sozluk-tespit.html)): tespit başlığının sınıf ağırlığı yerine metin gömmesi kullanılır. Bölge-metin hizalamasının ilk hali bu dersteki görüntü-metin hizalamasıdır.
- **Otomatik etiketleme** (Ders 0039): metin istemiyle "bu kareyi etiketle" demek için hizalı bir uzay gerekir.
- **Çok kipli modeller** (Aşama 7 ve sonrası): birçok görüntü-dil modelinin görüntü kodlayıcısı bu ailedendir.

İki sorunun cevabı bu derste: (1) Hizalama kaybı nedir ve neden bu biçimdedir? (2) CLIP'in softmax kaybı yerine SigLIP'in sigmoid kaybı ne kazandırır? Her iki kaybı sıfırdan yazıp önceden eğitilmiş ağırlıkların kaybıyla birebir eşleştireceğiz. Sonra kendi görüntülerimizde sıfır atışlı sınıflandırıcıyı, istem şablonunu ve doğrusal yoklamayı ölçeceğiz.

**Kapsam sınırı.** Metin kodlayıcı bu derste kara kutudur: bir cümleyi bir vektöre çevirir. Transformer kodlayıcının yapısı Aşama 7, Ders 0007'de. SigLIP kaybının dağıtık (chunked) hesabı ve ayrıntılı gradyan analizi Aşama 7, Ders 0028'de. Burada kayıp formülünü, iki kaybın türetmesini ve ilklendirmenin neden gerektiğini görürsün.

### Sezgi

Eğitim verisi (görüntü, metin) çiftleridir. CLIP için 400 milyon çift (WIT; makale §2.2). Mini-batch'te *n* çift var. Görüntüler bir kuleden (*f*), metinler başka bir kuleden (*g*) geçer. Her kule birim uzunlukta bir vektör verir. Bütün görüntü-metin çiftleri için kosinüs benzerliği hesaplanır: *n*×*n* bir matris. Köşegen, gerçek çiftleri taşır. Köşegen dışı *n*² − *n* hücre yanlış çifttir. Hedef: köşegeni yükselt, geri kalanı düşür.

![CLIP ikili kodlayıcı: görüntü kulesi, metin kulesi ve n çarpı n benzerlik matrisi](gorsel/k1-sek-01.png)

*Şekil 1. İkili kodlayıcı. İki kule birbirini görmez; yalnız uçta birim vektörlerin kosinüsü karşılaşır. *n* görüntü ve *n* metin için 2*n* kule çağrısı yapılır, *n*² benzerlik ise ucuz bir matris çarpımıdır. Köşegen (yeşil) *n* pozitifi, geri kalan *n*² − *n* hücre negatifi taşır.*

Kayıp iki yoldan kurulabilir:

- **Softmax (CLIP).** Her görüntü için "hangi metin benim?" sorusu: *n* yönlü sınıflandırma. Her metin için de ters soru. Hücreler birbirine yarışır; bir satırın olasılıkları toplamı 1'dir.
- **Sigmoid (SigLIP).** Her hücre için ayrı soru: "bu görüntü ve bu metin eşleşiyor mu?" Hücreler bağımsız ikili sınıflandırmadır. Satır ya da sütun normalleştirmesi yoktur.

![Softmax kaybında satır ve sütun normalleştirmesi, sigmoid kaybında bağımsız hücreler](gorsel/k1-sek-02.png)

*Şekil 2. Softmax kaybında iki hücre aynı satırda ya da sütunda ise birbirini etkiler; sigmoid kaybında hiçbir hücre bir diğerine bağlı değildir. İkinci fark: softmax bütün logitlere eklenen bir sabiti görmez, sigmoid görür. Bu yüzden yalnız sigmoid kaybı bir sapma (bias) terimi *b* taşır.*

İkinci sezgi, sıfır atışlı sınıflandırma üzerine. Sıradan bir sınıflandırıcıda son katman `W ∈ ℝ^(C×d)` örneklerden öğrenilir. CLIP'te *W*'nin satırı sınıf adının cümle gömmesidir. Metin kulesi, ağırlık üreten bir hiper-ağ gibi çalışır. Bu yüzden yeni sınıf, yeni bir cümle demektir.

### Matematik: adım adım

**Gösterim.** *n*: batch'teki çift sayısı. *I*ᵢ: *i*. görüntü, *T*ⱼ: *j*. metin. *f*, *g*: görüntü ve metin kuleleri. *W*ᵢ, *W*ₜ: kulenin çıktısını ortak uzaya taşıyan doğrusal izdüşümler. *u*ᵢ = *f*(*I*ᵢ)*W*ᵢ/‖*f*(*I*ᵢ)*W*ᵢ‖, *v*ⱼ = *g*(*T*ⱼ)*W*ₜ/‖*g*(*T*ⱼ)*W*ₜ‖. *s*ᵢⱼ = *u*ᵢᵀ*v*ⱼ ∈ [−1, 1] kosinüs benzerliği. *t*: öğrenilen sıcaklık parametresi; ölçek *e*ᵗ. *z*ᵢⱼ = *e*ᵗ*s*ᵢⱼ CLIP logiti. *σ*(*l*) = 1/(1 + *e*⁻ˡ). *δ*ᵢⱼ: Kronecker deltası.

#### 1. İkili kodlayıcı ve ortak uzay (CLIP §2.3, §2.4)

Makale iki tasarım kararı bildirir (§2.3). Birincisi: kulenin çıktısı ile ortak uzay arasında yalnız doğrusal izdüşüm vardır; doğrusal olmayan izdüşüm yoktur. İkincisi: yalnız rastgele kare kırpma artırması kullanılır. Görüntü kulesi ResNet ya da ViT olabilir; metin kulesi, 12 katmanlı 512 genişlikli bir transformer'dır ve [EOS] belirtecindeki etkinlik metnin temsili olur (§2.4). İki kule eğitimde ortak yönelmiş bir uzay kurar. Ayrı kuleler olduğu için iki avantaj çıkar:

- Metin gömmeleri bir kez hesaplanır ve saklanır. Sınıflandırma sırasında görüntüler yalnız görüntü kulesinden geçer.
- Kule çağrısı sayısı 2*n*, çift karşılaştırması sayısı *n*²'dir. İkincisi küçük bir matris çarpımıdır: *S* = *UV*ᵀ, *U*, *V* ∈ ℝⁿˣᵈ.

Bedel: iki kip yalnız en sonda karşılaşır. Görüntünün hangi bölgesinin hangi sözcükle eşleştiğini kule içinde dikkatle çözmez. Çapraz dikkatli modeller (Grounding DINO, Ders 0023) bu bedeli ödemez ama her çift için kuleyi yeniden çalıştırır.

#### 2. Simetrik InfoNCE kaybı (CLIP §2.3, Şekil 3)

*z*ᵢⱼ logit matrisi için iki ayrı çapraz entropi tanımlarız. Görüntü *i* için doğru metin *i*'dir; *n* metin arasında softmax:

![Formül: P^{\mathrm{sat}}_{ij} = \frac{e^{z_{ij}}}{\sum_{k=1}^{n} e^{z_{ik}}}, \qquad L_{g\to m} = -\frac{1}{n}\sum_{i=1}^{n}\ln P^{\mathrm{sat}}_{ii}.](gorsel/k1-form-01.png)

Metin *j* için doğru görüntü *j*'dir; *n* görüntü arasında softmax:

![Formül: P^{\mathrm{süt}}_{ij} = \frac{e^{z_{ij}}}{\sum_{k=1}^{n} e^{z_{kj}}}, \qquad L_{m\to g} = -\frac{1}{n}\sum_{j=1}^{n}\ln P^{\mathrm{süt}}_{jj}.](gorsel/k1-form-02.png)

CLIP kaybı ikisinin ortalamasıdır (Şekil 3'teki sözde kod: `loss = (loss_i + loss_t)/2`):

![Formül: L_{\mathrm{CLIP}} = \tfrac{1}{2}\left(L_{g\to m} + L_{m\to g}\right).](gorsel/k1-form-03.png)

Ders 0011'deki NT-Xent ile ilişki: orada iki görünüm aynı görüntüdendi ve aynı ağdan geçiyordu; negatifler batch'teki başka görüntülerin görünümleriydi. Burada iki kip (görüntü, metin) ayrı kulelerden geçer. Negatifler diğer kipten gelir: görüntü *i* için negatifler *T*ⱼ, *j* ≠ *i*. Matris dikdörtgen değil kare; çift sayısı *n*, negatif sayısı *n* − 1. Kayıp ln *n* ile başlar (Soru 1) ve 0'a iner. Makale, bu batch kurulumunun Sohn (2016) çok sınıflı N-çift kaybından geldiğini ve Oord ve ark. (2018) tarafından InfoNCE olarak yaygınlaştığını söyler. Eğitimde *n* = 32 768 kullanılır (§2.5).

Makalenin bir yorumu da buradan okunur (§3.1.2): her eğitim adımı, bir örneği olan ve 32 768 sınıfı doğal dille tanımlanan rastgele bir görü veri kümesini optimize etmektir.

#### 3. Gradyan: kayıp logite, logitten gömmeye

`L_(g→m)`'de *i*. terim yalnız `z_(i·)` satırına bağlıdır. Soru 2'deki sonucu uygularız: ∂(−ln *P*ᵢᵢˢᵃᵗ)/∂*z*ᵢₖ = *P*ᵢₖˢᵃᵗ − *δ*ᵢₖ. Önündeki 1/*n* ile:

![Formül: \frac{\partial L_{g\to m}}{\partial z_{ij}} = \frac{P^{\mathrm{sat}}_{ij} - \delta_{ij}}{n}, \qquad \frac{\partial L_{m\to g}}{\partial z_{ij}} = \frac{P^{\mathrm{süt}}_{ij} - \delta_{ij}}{n}.](gorsel/k1-form-04.png)

İkinciyi aynı yoldan türettik: *j*. terim yalnız `z_(·j)` sütununa bağlıdır. Ortalamayı alınca:

![Formül: \boxed{\;\frac{\partial L_{\mathrm{CLIP}}}{\partial z_{ij}} = \frac{P^{\mathrm{sat}}_{ij} + P^{\mathrm{süt}}_{ij} - 2\delta_{ij}}{2n}\;}](gorsel/k1-form-05.png)

Okuma: köşegen hücrenin logiti, iki olasılık 1'den ne kadar uzaksa o kadar yukarı itilir. Köşegen dışı hücre, iki yönde de aldığı olasılık kadar aşağı itilir. Büyük olasılıklı yanlış çiftler (sert negatifler) en büyük gradyanı alır.

Gömmeye geçmek için *z*ᵢⱼ = *e*ᵗ *u*ᵢᵀ*v*ⱼ ve *G*ᵢⱼ = ∂*L*/∂*z*ᵢⱼ yazarız:

![Formül: \frac{\partial L}{\partial u_i} = e^t\sum_j G_{ij}\,v_j,\qquad \frac{\partial L}{\partial v_j} = e^t\sum_i G_{ij}\,u_i,\qquad \frac{\partial L}{\partial t} = \sum_{ij} G_{ij}\,z_{ij}.](gorsel/k1-form-06.png)

Sonuncusu ∂*z*ᵢⱼ/∂*t* = *z*ᵢⱼ'den gelir. *u*ᵢ birim vektör olduğundan gerçek parametreye (normalleştirme öncesi *a*ᵢ) geçerken gradyanın *u*ᵢ yönündeki bileşeni atılır: ∂*L*/∂*a*ᵢ = (1/‖*a*ᵢ‖)(*I* − *u*ᵢ*u*ᵢᵀ)∂*L*/∂*u*ᵢ. Normalleştirmeden dolayı vektörün uzunluğu öğrenilmez, yalnız yönü öğrenilir.

**Sıfır toplam.** Σᵢⱼ *G*ᵢⱼ = (*n* + *n* − 2*n*)/2*n* = 0. Çünkü her satırda Σⱼ *P*ᵢⱼˢᵃᵗ = 1 ve her sütunda `Σ_i P_ij^süt = 1`. Bütün logitlere *c* eklemek kaybı değiştirmez; gradyan bunu sıfır toplamla söyler. Bölüm 9'da sigmoid için bu özelliğin geçerli olmadığını göreceğiz.

#### 4. Öğrenilen sıcaklık (CLIP §2.5)

Ölçek *e*ᵗ, logitlerin aralığını belirler. Makale *t*'yi log-parametre olarak doğrudan optimize eder: hiperparametre ayarı gerekmez, ölçek pozitif kalır. İlk değer 1/0,07'ye karşılık gelir. Logitleri 100'den fazla ölçeklememek için *e*ᵗ ≤ 100 ile kırpılır; makale bunu eğitim kararlılığı için gerekli bulduğunu söyler.

Etkisi (Ders 0011'deki *τ* tartışmasının aynısı, *τ* = *e*⁻ᵗ): ölçek büyüdükçe softmax keskinleşir, olasılık kütlesi en benzer negatife yığılır; ölçek küçükken tüm negatifler benzer ağırlık alır. Önceden eğitilmiş CLIP ViT-B/32 ağırlığında *e*ᵗ = 100,000 okuruz (Bölüm Kod, çıktı 3): ölçek üst sınıra dayanmıştır.

#### 5. Sıfır atışlı sınıflandırıcı: metin kulesi bir hiper-ağdır (§3.1.2)

*C* sınıf adı `a_1, …, a_C` ve bir istem şablonu *π* (örneğin *π*(*a*) = "a photo of a *a*."). Sınıf ağırlığı `W_c = g(π(a_c))` çıktısının izdüşümü ve L2 normudur: `W_c = v(π(a_c))`. Görüntü *x* için:

![Formül: p(c\mid x) = \frac{\exp\!\big(e^t\,u(x)^\top W_c\big)}{\sum_{c'}\exp\!\big(e^t\,u(x)^\top W_{c'}\big)}.](gorsel/k1-form-07.png)

Makale bu katmanı şöyle okur: girdisi L2 normlu, ağırlıkları L2 normlu, sapması olmayan, sıcaklıklı çok sınıflı bir lojistik regresyon. Metin kulesi bu ağırlıkları üretir. Maliyet: *C* sınıf için bir kez *C* (ya da *C*·*S*, *S* şablon) metin çağrısı yapılır, `W ∈ ℝ^(C×d)` saklanır. Her görüntü için bir görüntü kulesi çağrısı ve *C* iç çarpım gerekir. Makale önbelleğe almayı ve bu maliyetin bütün tahminlere yayılmasını açıkça söyler.

#### 6. İstem şablonu ve istem topluluğu (§3.1.4)

Makale iki sorun bildirir. Birincisi, eğitimdeki metin çoğunlukla tam bir cümledir; tek sözcük (sınıf adı) nadirdir. Şablon bu dağılım farkını kapatır: "A photo of a {label}." yalnız ImageNet'te %1,3 kazandırır. İkincisi, tek sözcüğün anlamı belirsizdir: "crane" (vinç ya da turna), "boxer" (köpek ya da sporcu). Bağlam eklemek ya da adı değiştirmek gerekir. Veri kümesine özel şablonlar da yardım eder ("a type of pet", "a satellite photo of").

**Topluluk.** *S* şablon için `m_c = (1/S) Σ_(s=1)^S v(π_s (a_c))`. Sınıf ağırlığı `W_c = m_c/‖m_c‖` olur. Topluluk, makalede olasılık uzayında değil gömme uzayında kurulur. İki sonucu var:

- **Maliyet tek şablonla aynıdır.** *W* bir kez hesaplanır; sonraki her tahmin aynı *C* iç çarpımdır.
- **Mantık, logit ortalamasıdır.** `u^T m_c = (1/S) Σ_s u^T v_s`. Normalleştirmeden önce topluluk logitlerin ortalamasıdır; softmax'ın doğrusal olmaması yüzünden olasılıkların ortalamasından farklıdır.

Yeniden normalleştirme: üçgen eşitsizliğine göre `‖m_c‖ ≤ 1`; eşitlik yalnız bütün *v*ₛ aynıysa. `W_c = m_c/‖m_c‖` yaparak "L2 normlu ağırlık" tanımını korur ve `1/‖m_c‖ ≥ 1` katsayısı ile şablonları birbirinden çok farklı olan sınıfın logitini hafifçe büyütürüz. Bu derste yeniden normalleştirmeyi uyguluyoruz. Makale ImageNet'te 80 şablonla, tek varsayılan şablona göre ek %3,5 kazanç bildirir; şablon ve topluluk birlikte yaklaşık %5 (§3.1.4). Kendi sayılarımız Bölüm Kod'da.

#### 7. Dağılım kayması, doğrusal yoklama ve sıfır atışlı (CLIP §3.1.5, §3.3)

**Dayanıklılık.** Taori ve ark. etkin dayanıklılığı (effective robustness) şöyle tanımlar: dağılım kaymasında ölçülen doğruluğun, dağılım içi doğruluğa dayanan doğrusal ilişkinin (logit ölçeğinde) tahmininin üstündeki kısmı. Göreli dayanıklılık (relative robustness) ise dağılım dışı doğruluktaki herhangi bir iyileşmedir. Makale (§3.3): bir ResNet-101, ImageNet doğrulama kümesine göre doğal kaymalarda 5 kat daha çok hata yapar. Sıfır atışlı CLIP modelleri bu boşluğu %75'e kadar daraltır. Yorum (makale): model, ImageNet eğitim dağılımına özel veri görmediği için dağılıma özgü sahte ilişkileri öğrenmemiş olur. Kanıt: ImageNet'e denetimli uyarlama doğruluğu %9,2 artırır ama ortalama dayanıklılığı biraz azaltır (Şekil 14).

**Doğrusal yoklama ile karşılaştırma.** Doğrusal yoklama, dondurulmuş öznitelikler üzerine etiketli örneklerle bir lojistik regresyon eğitir. Sıfır atışlı sınıflandırıcı aynı öznitelik uzayında, örneksiz kurulmuş bir lojistik regresyondur. Makale: sıfır atışlı CLIP, aynı uzayda 4 örnekli lojistik regresyonun ortalama doğruluğuna eşit (Şekil 6; en az 16 örneği olan 20 veri kümesinin ortalaması). Neden: sıfır atışlı sınıflandırıcıda kavram doğrudan dille belirtilir; örnekten öğrenmede kavram dolaylı çıkarılır ve tek örnek birçok hipotezle uyumludur. Doğrusal yoklamadan sıfır atışlıya fark veri kümesine göre büyük değişir; yalnız 5 veri kümesinde fark 3 puan ve altındadır (Şekil 8). Sıfır atışlıyı doğrusal yoklamanın önsel ağırlığı yapmayı da denemişlerdir; ayar, öyle büyük bir düzenlileştirme katsayısı seçmiştir ki sonuç sıfır atışlıdan ayırt edilemez.

**Dikkat: ölçtüğümüz şey makaledeki şey değil.** Makalenin dayanıklılık bulgusu doğal kaymalar (ImageNet-V2, Sketch, ObjectNet, ...) ve ImageNet'e eğitilmiş modellerle yapılır. Bu derste yalnız sentetik bir kayma uygularız (gri tonlama, düşük çözünürlük). Makale, Taori ve ark.'na atıfla, sentetik kaymalara yarayan tekniklerin doğal kaymalarda tutarlı kazanç vermediğini aktarır. Sonuçlarımız yön gösterir, makale bulgusunu doğrulamaz ya da çürütmez.

#### 8. SigLIP: çift bazlı sigmoid kaybı (SigLIP §3.1, §3.2, Algorithm 1)

SigLIP makalesi önce softmax kaybını yazar (§3.1): *x*ᵢ = *f*(*I*ᵢ)/‖*f*(*I*ᵢ)‖, *y*ⱼ = *g*(*T*ⱼ)/‖*g*(*T*ⱼ)‖ ve

![Formül: L_{\mathrm{softmax}} = -\frac{1}{2n}\sum_{i=1}^{n}\Big(\underbrace{\ln\frac{e^{t x_i\cdot y_i}}{\sum_{j} e^{t x_i\cdot y_j}}}_{\text{görüntü}\to\text{metin}} + \underbrace{\ln\frac{e^{t x_i\cdot y_i}}{\sum_{j} e^{t x_j\cdot y_i}}}_{\text{metin}\to\text{görüntü}}\Big).](gorsel/k1-form-08.png)

Bu, Bölüm 2'deki `L_(CLIP)`'tir. Normalleştirme iki kez ve bağımsız yapılır: görüntüler üzerinde ve metinler üzerinde. Sayısal kararlılık için paydadan en büyük girdi çıkarılır; bu, bütün batch üzerinde bir tur daha demektir.

Sigmoid kaybı (§3.2) her çifti bağımsız bir ikili sınıflandırma sayar: eşleşen çift pozitif, öteki *n*² − *n* çift negatif.

![Formül: L_{\mathrm{SigLIP}} = -\frac{1}{n}\sum_{i=1}^{n}\sum_{j=1}^{n}\ln\sigma\!\big(z_{ij}\,(t\,x_i\!\cdot\! y_j + b)\big),\qquad z_{ij} = \begin{cases}+1 & i=j\\ -1 & i\ne j\end{cases}](gorsel/k1-form-09.png)

Makalenin §3.2 denklemi kaybı `ln1/(1+e^(z_(ij)(−t x_i· y_j + b)))` biçiminde yazar; bu yazımda *b*'nin işareti, Algorithm 1'deki `logits = dot(zimg, ztxt.T) * t + b` ve `-sum(log_sigmoid(labels * logits)) / n` satırlarından farklıdır. Biz Algorithm 1'i ve HF ağırlığının kullandığı *t* *s* + *b* biçimini uygularız; aşağıdaki kod bunu önceden eğitilmiş ağırlığın kaybıyla birebir eşleştirir (*b* = −16,77 ile bile). Toplam *n*'e bölünür, *n*²'ye değil.

Hesap için kararlı biçim: −ln *σ*(*l*) = ln(1 + *e*⁻ˡ) = softplus(−*l*); `log_sigmoid` bu biçimi taşma olmadan hesaplar.

**Gradyan.** *l*ᵢⱼ = *t* *s*ᵢⱼ + *b* olsun. Soru 3'ün sonucu hücre başına uygulanır: ∂*L*ᵢⱼ/∂*l*ᵢⱼ = *σ*(*l*ᵢⱼ) − *y*ᵢⱼ, *y*ᵢⱼ = *δ*ᵢⱼ. Önündeki 1/*n* ile:

![Formül: \boxed{\;G_{ij} = \frac{\partial L_{\mathrm{SigLIP}}}{\partial l_{ij}} = \frac{\sigma(l_{ij}) - \delta_{ij}}{n}\;},\qquad \frac{\partial L}{\partial b} = \sum_{ij}G_{ij},\quad \frac{\partial L}{\partial t} = \sum_{ij}G_{ij}\,s_{ij}.](gorsel/k1-form-10.png)

(Eğer `t = e^(t′)` parametrelenirse ∂*L*/∂*t*′ = *t*∂*L*/∂*t*.) Karşılaştırma: softmax gradyanı *P*ᵢⱼ üzerinden satırdaki ve sütundaki bütün öteki logitlere bağlıdır. Sigmoid gradyanı yalnız hücrenin kendi logitine bağlıdır.

#### 9. Sapma ilklendirmesi (SigLIP §3.2, §4.9)

İlk adımda iki kule rastgeledir; *d* boyutlu rastgele birim vektörlerde *s*ᵢⱼ ≈ 0 olur, standart sapma 1/√*d*. Logit ≈ *b*'dir. İki durum:

- *b* = 0: her hücrede *σ* = 1/2. Her çift ln 2 kayıp getirir; toplam ≈ *n*² ln 2/*n* = *n* ln 2. Gradyan: ∂*L*/∂*b* = Σ *G*ᵢⱼ ≈ (*n*²/2 − *n*)/*n* = *n*/2 − 1. Çok büyük bir gradyan ve hepsi aynı yönde: "bütün logitleri aşağı çek". Yani ilk optimizasyon adımları, *n*² − *n* negatifin baskısını telafi etmeye harcanır.
- *b* = −10, *t* = 10 (*t*′ = ln 10, makalenin varsayılanı): logit ≈ −10, negatif hücre kaybı ln(1 + *e*⁻¹⁰) ≈ 4,5·10⁻⁵; pozitif hücre kaybı ln(1 + *e*¹⁰) ≈ 10. Toplam ≈ 10 + *n*·4,5·10⁻⁵. ∂*L*/∂*b* ≈ −1 + *n*·4,5·10⁻⁵ ≈ −0,95 (*n* = 1024).

Makale (§3.2) bu durumu "büyük başlangıç adımları" olarak anlatır ve *t*′ ile *b*'yi ln 10 ve −10 ile ilklendirir; §4.9: sapma terimi −10 ilkleniyorsa sonuçlar tutarlı biçimde iyileşir; 0 ilklenirse özellikle küçük *t*′ ilkinde kötüleşir. Yorumumuz (makalede değil): *n* çift içinde pozitif oranı 1/*n*'dir; logit(1/*n*) = −ln(*n* − 1); *n* = 32 768 için −10,4. *b* = −10, modelin başlangıçta "negatif" önseline uymasını sağlar.

Softmax'ta bu terim anlamsızdır: bütün logitlere *b* eklemek olasılıkları değiştirmez (Bölüm 3, sıfır toplam). Sigmoid'de Σ *G*ᵢⱼ ≠ 0; *b* gerçekten öğrenilir.

#### 10. Softmax ve sigmoid: ne değişir

- **Küresel normalleştirme yok.** Sigmoid kaybı batch üzerinde tek tek çift terimlerinin toplamıdır. Batch boyutu "görevin tanımından" ayrışır (SigLIP §1): kaybın tanımı *n*'ye bağlı bir olasılık dağılımı değil, *n*² bağımsız ikili problemdir. Dağıtık eğitimde bütün gömmeleri toplayıp tam *n*×*n* matrisi kurmak yerine parçalı (chunked) hesap yapılabilir (§3.3; türetmesi Aşama 7, Ders 0028).
- **Küçük batch'te üstünlük.** Makale: batch 16 bin altındayken sigmoid kaybı softmax'tan belirgin daha iyi; batch büyüdükçe fark kapanır; başarım 32 bin civarında doyar (§1, §4.1, §4.2). SigLIP: ImageNet sıfır atışlı %73,4, 32 TPUv4 çipiyle 5 günde; SigLiT (kilitli görüntü kulesi, LiT): 4 TPUv4 ile 2 günde %84,5 (özet).
- **Mutlak skor.** Softmax'ta olasılık göreceli. Bir görüntü hiçbir sınıfa benzemese de olasılıklar toplamı 1'dir; en az uymayan sınıf bile yüksek olasılık alabilir. Sigmoid'de her sınıfın skoru mutlak: *σ*(*t* *s* + *b*). Hepsi düşük olabilir. Bölüm Kod'un 8. bölümünde bunu bilinmeyen sınıf testiyle ölçeceğiz.
- **Negatif oranı.** *n* − 1 negatife 1 pozitif dengesizlik gibi görünür. Makale (§4.8) negatif/pozitif oranının büyük bir sorun olmadığını bildirir; *b* ilklendirmesi bu yüzden önem taşır.

#### 11. SigLIP 2 ve yoğun öznitelik zayıflığı

**Kaynak sınırı.** SigLIP 2 makalesi (Tschannen ve ark. 2025) bu dersin kaynak setinde yok. Ağırlık, Hugging Face `google/siglip2-base-patch16-224`; aşağıdakiler yalnız bu ağırlıkta ölçtüğümüz ya da müfredatta adı geçen özelliklerdir.

- Müfredat konuları: çok dillilik, NaFlex ile değişken en-boy oranı, yerelleştirme ve yoğun öznitelik iyileşmesi. Bunları ölçmedik; makaleyi indirmediğimiz için ayrıntı vermiyoruz.
- Ölçtüklerimiz: sigmoid hizalama kısmı (sıcaklık, sapma, kayıp) HF ağırlığında çalışıyor ve kendi sigmoid kaybımızla birebir örtüşüyor (Bölüm Kod, çıktı 3). Metin kulesi 282,3 M parametre; bunun 196,6 M'i 256 000×768 sözcük gömme tablosu. CLIP'in tablosu 49 408×512 (25,3 M). Çok dilli bir sözlük kuleyi büyütüyor, görüntü kulesi ise 92,9 M parametrelik ViT-B/16 boyutunda. Kullandığımız ağırlık sabit 224×224 girdi alır; NaFlex değişkenini yüklemedik.

**CLIP özniteliklerinin yoğun görevlerdeki zayıflığı.** Hizalama kaybı görüntüden yalnız bir vektör (havuzlanmış temsil) kullanır. Kayıp, yama (patch) belirteçlerinin yerel doğruluğuna doğrudan baskı yapmaz. Yoğun görevler (bölütleme, tespit, derinlik) ise yama düzeyinde yerel ve tutarlı öznitelik ister. Bu yüzden CLIP öznitelikleri sınıflandırmada güçlü, yoğun görevlerde (ek bir uyarlama olmadan) zayıf kalır. Bu açıklama literatürdeki gözleme ve kaybın yapısına dayanır; bu derste yoğun bir ölçüm yapmadık. Yoğun öznitelikleri öz-denetimli yöntemler (DINOv2, DINOv3; [Ders 0013](0013-dino-dinov2-dinov3.html)) iyi öğrenir; SigLIP 2'nin yerelleştirme ve yoğun öznitelik eklemeleri bu boşluğu hedefler. Bölge-metin hizalaması gerektiğinde [Ders 0023](0023-acik-sozluk-tespit.html)'teki tespit tabanlı modeller kullanılır.

### Elle örnek

Kodun 1. bölümü aynı sayıları üretir. *n* = 3 çift; kosinüs matrisi (satır: görüntü, sütun: metin):

![Formül: S = \begin{pmatrix}0{,}8 & 0{,}2 & 0{,}1\\ 0{,}3 & 0{,}6 & 0{,}2\\ 0{,}0 & 0{,}1 & 0{,}5\end{pmatrix},\qquad e^t = 5\ (\tau=0{,}2).](gorsel/k1-form-11.png)

#### Adım 1: CLIP logitleri ve üsleri

`z = 5S = [4 1 0,5; 1,5 3 1; 0 0,5 2,5]`. Üsler: *e*⁴ = 54,598, *e*¹ = 2,718, `e^(0,5) = 1,649`, `e^(1,5) = 4,482`, *e*³ = 20,086, *e*⁰ = 1, `e^(2,5) = 12,182`.

#### Adım 2: satır ve sütun toplamları

Satır toplamları: 54,598 + 2,718 + 1,649 = 58,965; 4,482 + 20,086 + 2,718 = 27,286; 1 + 1,649 + 12,182 = 14,831. Sütun toplamları: 54,598 + 4,482 + 1 = 60,080; 2,718 + 20,086 + 1,649 = 24,453; 1,649 + 2,718 + 12,182 = 16,549.

#### Adım 3: köşegen olasılıkları ve kayıp

Satır: *P*₁₁ˢᵃᵗ = 54,598/58,965 = 0,9259; *P*₂₂ˢᵃᵗ = 20,086/27,286 = 0,7361; *P*₃₃ˢᵃᵗ = 12,182/14,831 = 0,8214. −ln: 0,0769; 0,3064; 0,1967. `L_(g→m) = 0,5800/3 = 0,1933`.

Sütun: `P_11^süt = 54,598/60,080 = 0,9088`; `P_22^süt = 20,086/24,453 = 0,8214`; `P_33^süt = 12,182/16,549 = 0,7361`. −ln: 0,0957; 0,1967; 0,3064. `L_(m→g) = 0,5988/3 = 0,1996`.

`L_(CLIP) = (0,1933 + 0,1996)/2 = 0,1965`. Not: Satır 3 ile sütun 2 aynı değeri (0,8214) verir. Rastlantı değil: ikisinde de doğru logitin öteki iki logitten farkları 2 ve 2,5'tir ve `1/(1 + e^(−2) + e^(−2,5))` iki yerde de çıkar.

#### Adım 4: gradyan, iki hücre

`G_11 = (P_11^sat + P_11^süt − 2)/(2·3) = (0,9259 + 0,9088 − 2)/6 = −0,0276`. Köşegen hücre yukarı itilir. *G*₁₂: *P*₁₂ˢᵃᵗ = 2,718/58,965 = 0,0461, `P_12^süt = 2,718/24,453 = 0,1112`; *G*₁₂ = (0,0461 + 0,1112)/6 = +0,0262. Yanlış çift aşağı itilir. Dokuz değerin toplamı 0'dır (yuvarlama payıyla 0,0001); kod bunu autograd ile 1,7·10⁻¹⁷ farkla doğrular.

#### Adım 5: SigLIP logitleri

Aynı *S*, *t* = 5, *b* = −2: `l = 5S−2 = [2 −1 −1,5; −0,5 1 −1; −2 −1,5 0,5]`.

#### Adım 6: çift başına kayıp

Köşegen (*z* = +1): −ln *σ*(*l*) = ln(1 + *e*⁻ˡ): ln(1 + *e*⁻²) = 0,1269; ln(1 + *e*⁻¹) = 0,3133; `ln(1 + e^(−0,5)) = 0,4741`. Toplam 0,9143. Köşegen dışı (*z* = −1): ln(1 + *e*ˡ): satır 1: ln(1 + *e*⁻¹) = 0,3133, `ln(1 + e^(−1,5)) = 0,2014`; satır 2: `ln(1 + e^(−0,5)) = 0,4741`, ln(1 + *e*⁻¹) = 0,3133; satır 3: ln(1 + *e*⁻²) = 0,1269, `ln(1 + e^(−1,5)) = 0,2014`. Toplam 1,6304. `L_(SigLIP) = (0,9143 + 1,6304)/3 = 0,8482`.

#### Adım 7: gradyan ve *b*'nin gradyanı

*G*₁₁ = (*σ*(2) − 1)/3 = (0,8808 − 1)/3 = −0,0397. *G*₁₂ = *σ*(−1)/3 = 0,2689/3 = 0,0896. *G*₃₃ = (*σ*(0,5) − 1)/3 = (0,6225 − 1)/3 = −0,1258. Toplam ∂*L*/∂*b* = Σ *G* = 0,2113. Softmax'ta bu toplam 0 idi. Burada pozitif: *b* yukarı çıktıkça kayıp artar; gradyan inişi *b*'yi azaltır. Logitler bu örnekte hâlâ fazla yukarıda: negatiflerin kaybı pozitiflerinkinden fazla. ∂*L*/∂*t* = Σ *G*ᵢⱼ*s*ᵢⱼ = −0,0627; *t* büyüyecek, yani benzerlik farkı açılacak.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0022_clip_siglip.py`. Çalıştırma (zorunlu GPU sarmalayıcısıyla):

```
asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-5/kod/0022_clip_siglip.py
```

Süre yaklaşık 4 dakika (tek GPU süreci; kilit başka işte ise bekler). Tepe GPU belleği 3,90 GB. Tohum sabit. Ortam: torch 2.15.0+cu132, transformers 5.24.1. Ağırlıklar: `openai/clip-vit-base-patch32` ve `google/siglip2-base-patch16-224` (ilk çalıştırmada Hugging Face'ten indirilir). Veri: CIFAR-10 (`asama-5/veri/cifar-10-batches-py`, Ders 0011'deki veri) ve COCO val2017'nin 500 görüntüsü (`asama-5/veri/coco`).

**Neden iki veri.** COCO val2017 altkümesi yalnız 500 görüntü içerir; bu, sınıf başına yeterli örnek vermediğinden doğrusal yoklama için küçük kalır. Doğrusal yoklama, kayma ve açık küme testleri CIFAR-10'da (10 000 test, 5 000 yoklama eğitimi, 1 000 doğrulama) yapılır. COCO'da yalnız nesne kırpıkları ile sıfır atışlı sınıflandırma ölçülür (Bölüm 5).

**Önceki dersin kodu.** Ders 0011'in kodu bir betiktir; içe aktarılırsa eğitimi çalıştırır. Bu yüzden InfoNCE'nin çift yönlü ve sigmoid sürümlerini burada küçük işlevler olarak yazdık (`clip_kaybi`, `siglip_kaybi`) ve HF'nin kaybına karşı denetledik.

**İşlevler.**

- `clip_kaybi_dongu(cos, olcek)`: Bölüm 2'yi döngüyle yazar; `L_(g→m)`, `L_(m→g)` ve ortalamayı verir. `clip_kaybi`: aynısı `cross_entropy` ile (Şekil 3'ün sözde kodu).
- `siglip_kaybi_dongu(cos, t, b)`: Bölüm 8'in çift döngüsü; `siglip_kaybi`: Algorithm 1 (`logsigmoid`).
- `metin_oz`, `goruntu_oz`: kulelerden L2 normlu gömme. `metin_oz`, SigLIP 2 için 64 belirtece doldurma (`max_length`) uygular.
- `sinif_tablosu(k, adlar, sablonlar)`: `W_c = normalize((1/S) Σ_s v(π_s (a_c)))`; şekil (*C*, *d*).
- `on_isle`: CIFAR görüntülerini GPU'da 224'e büyütür ve modelin ortalama/sapmasıyla normalleştirir. HF işlemcisiyle gömme kosinüsü denetlenir (CLIP en az 0,9721; SigLIP 2 en az 0,9969). CLIP'teki fark, olası olarak HF'nin PIL bikübik çekirdeği ve uint8 yuvarlamasından gelir; SigLIP 2'de fark çok daha küçük.
- `yokla`: *C*'yi doğrulama kümesinde {1, 10, 100, 1000} arasından seçen lojistik regresyon.

**Bölümler.**

1. Elle örnek (3×3): iki kayıp, gradyanlar (autograd ile formül), ∂*L*/∂*b* ve ∂*L*/∂*t*.
2. Sapma ilklendirmesi: *n* = 1024, *d* = 512 rastgele birim vektör; *b* = 0 ve *b* = −10 için kayıp ve ∂*L*/∂*b*.
3. Önceden eğitilmiş ağırlıklar: parametre sayısı, *e*ᵗ, *b*, HF kaybı ile kendi kaybımızın eşleşmesi.
4. CIFAR-10 sıfır atışlı: yalnız ad, tek şablon, 8 şablon, topluluk; eşli bootstrap; SigLIP 2 metin ön işleme hatası; sigmoid olasılıkları.
5. COCO kırpıkları: sınıf adı yeniden adlandırma.
6. Doğrusal yoklama ve az örnekli eğri.
7. Sentetik dağılım kayması.
8. Açık küme: bilinmeyen sınıf.

```
"""Ders 0022 — CLIP ve SigLIP: metin-görüntü hizalama.

Bölümler:
  1. Kayıplar sıfırdan: 3x3 elle örnek; CLIP simetrik softmax kaybı (makale Şekil 3) ve
     SigLIP sigmoid kaybı (Algorithm 1); döngü, matris, autograd gradyanı
  2. SigLIP sapma ilklendirmesi: N=1024 rastgele birim vektörde b=0 ve b=-10
  3. Önceden eğitilmiş CLIP ViT-B/32 ve SigLIP 2 ViT-B/16: ağırlık yükleme, sıcaklık ve sapma,
     kendi kaybımızın HF kaybıyla denetimi, GPU ön işleme denetimi
  4. Sıfır atışlı sınıflandırıcı: sınıf adlarından metin gömmesi tablosu (CIFAR-10 test, 10 000 görüntü)
     istem şablonu, tek tek şablonlar, istem topluluğu (gömme uzayında ortalama)
  5. COCO nesne kırpıkları: sınıf adı eş anlamlılığı (tv / television, couch / sofa)
  6. Doğrusal yoklama (aynı gömmeler) ve sıfır atışlı ile az örnekli karşılaştırma
  7. Dağılım kayması (gri, 16x16 çözünürlük, ikisi): sıfır atışlı ve doğrusal yoklama düşüşü
  8. Açık küme: softmax ve sigmoid skorun bilinmeyen sınıfı ayırması (AUROC)
Çalıştırma (GPU için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-5/kod/0022_clip_siglip.py
Tohum sabit. Veri: asama-5/veri/cifar-10-batches-py ve asama-5/veri/coco.
"""
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoProcessor, AutoTokenizer

warnings.filterwarnings("ignore")
KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri"
t_bas = time.time()
sys.stdout.reconfigure(encoding="utf-8")
transformers.logging.set_verbosity_error()

np.random.seed(0)
torch.manual_seed(0)
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
print(f"torch {torch.__version__}, transformers {transformers.__version__}, cihaz {cihaz}")


# ---------------------------------------------------------------------------
# 1. Kayıplar sıfırdan
# ---------------------------------------------------------------------------
def clip_kaybi_dongu(cos, olcek):
    """CLIP Şekil 3: logits = cos * exp(t); loss = (loss_i + loss_t) / 2. Döngüyle, tanımdaki gibi."""
    n = cos.shape[0]
    z = cos * olcek
    kay_satir = 0.0                       # görüntü i, n metin arasında: -ln softmax(z[i, :])[i]
    for i in range(n):
        kay_satir += -(z[i, i] - np.log(np.exp(z[i, :]).sum()))
    kay_sutun = 0.0                       # metin j, n görüntü arasında: -ln softmax(z[:, j])[j]
    for j in range(n):
        kay_sutun += -(z[j, j] - np.log(np.exp(z[:, j]).sum()))
    return kay_satir / n, kay_sutun / n, (kay_satir / n + kay_sutun / n) / 2


def clip_kaybi(cos, olcek):
    z = cos * olcek
    et = torch.arange(z.shape[0], device=z.device)
    return (F.cross_entropy(z, et) + F.cross_entropy(z.T, et)) / 2


def siglip_kaybi_dongu(cos, t, b):
    """SigLIP Bölüm 3.2: -1/|B| sum_i sum_j ln sigmoid(z_ij (t cos_ij + b)); z = +1 köşegende, -1 dışında."""
    n = cos.shape[0]
    toplam, ayrinti = 0.0, np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            z = 1.0 if i == j else -1.0
            l = z * (t * cos[i, j] + b)
            ayrinti[i, j] = np.log1p(np.exp(-l))          # -ln sigmoid(l)
            toplam += ayrinti[i, j]
    return toplam / n, ayrinti


def siglip_kaybi(cos, t, b):
    """Algorithm 1: l = -sum(log_sigmoid(labels * logits)) / n."""
    n = cos.shape[0]
    etiket = 2 * torch.eye(n, device=cos.device, dtype=cos.dtype) - 1
    return -F.logsigmoid(etiket * (cos * t + b)).sum() / n


print("\n=== 1. Kayıplar sıfırdan: 3x3 elle örnek ===")
cos3 = np.array([[0.8, 0.2, 0.1],
                 [0.3, 0.6, 0.2],
                 [0.0, 0.1, 0.5]])
olcek = 5.0
z3 = cos3 * olcek
print("logits = cos * 5 =\n", np.round(z3, 3))
e = np.exp(z3)
print("exp(logits) =\n", np.round(e, 3))
print("satır toplamları (görüntü başına):", np.round(e.sum(1), 3))
print("sütun toplamları (metin başına)   :", np.round(e.sum(0), 3))
p_satir = np.diag(e) / e.sum(1)
p_sutun = np.diag(e) / e.sum(0)
print("köşegen olasılığı, satır softmax :", np.round(p_satir, 4))
print("köşegen olasılığı, sütun softmax :", np.round(p_sutun, 4))
print("-ln p satır:", np.round(-np.log(p_satir), 4), "  -ln p sütun:", np.round(-np.log(p_sutun), 4))
ks, kt, k_cl = clip_kaybi_dongu(cos3, olcek)
print(f"loss_satir = {ks:.4f}, loss_sutun = {kt:.4f}, CLIP kaybı = {k_cl:.4f}")
c3 = torch.tensor(cos3, dtype=torch.float64, requires_grad=True)
k_t = clip_kaybi(c3, olcek)
print(f"torch cross_entropy ile CLIP kaybı = {k_t.item():.4f}  (fark {abs(k_t.item() - k_cl):.1e})")
# gradyan: dL/dz = (P_satir - I + P_sutun - I) / (2n)
z_t = torch.tensor(z3, dtype=torch.float64, requires_grad=True)
et3 = torch.arange(3)
((F.cross_entropy(z_t, et3) + F.cross_entropy(z_t.T, et3)) / 2).backward()
P_sat = e / e.sum(1, keepdims=True)
P_sut = e / e.sum(0, keepdims=True)
g_el = (P_sat - np.eye(3) + P_sut - np.eye(3)) / (2 * 3)
print("dL/dz autograd =\n", np.round(z_t.grad.numpy(), 4))
print(f"dL/dz formül (P_satir + P_sutun - 2I)/(2n) ile fark: {np.abs(z_t.grad.numpy() - g_el).max():.1e}")

t_s, b_s = 5.0, -2.0
print(f"\nSigLIP: t = {t_s}, b = {b_s}")
zs = cos3 * t_s + b_s
print("logits = t cos + b =\n", np.round(zs, 3))
k_sg, ayr = siglip_kaybi_dongu(cos3, t_s, b_s)
print("her çiftin kaybı -ln sigmoid(z logit) =\n", np.round(ayr, 4))
print(f"köşegen (pozitif) toplamı = {np.trace(ayr):.4f}, köşegen dışı (negatif) toplamı = {ayr.sum() - np.trace(ayr):.4f}")
print(f"SigLIP kaybı = toplam / n = {k_sg:.4f}")
k_sg_t = siglip_kaybi(c3, t_s, b_s)
print(f"Algorithm 1 (logsigmoid) ile = {k_sg_t.item():.4f}  (fark {abs(k_sg_t.item() - k_sg):.1e})")
zl = torch.tensor(zs, dtype=torch.float64, requires_grad=True)
etk = 2 * torch.eye(3, dtype=torch.float64) - 1
(-F.logsigmoid(etk * zl).sum() / 3).backward()
sig = 1 / (1 + np.exp(-zs))
g_sg = (sig - np.eye(3)) / 3
print("dL/dlogit autograd =\n", np.round(zl.grad.numpy(), 4))
print(f"dL/dlogit formül (sigmoid(l) - y)/n ile fark: {np.abs(zl.grad.numpy() - g_sg).max():.1e}")
# t ve b gradyanı
tt = torch.tensor(t_s, dtype=torch.float64, requires_grad=True)
bb = torch.tensor(b_s, dtype=torch.float64, requires_grad=True)
siglip_kaybi(torch.tensor(cos3), tt, bb).backward()
print(f"dL/db = {bb.grad.item():.4f} (formül: sum(g)  = {g_sg.sum():.4f}),  dL/dt = {tt.grad.item():.4f}"
      f" (formül: sum(g * cos) = {(g_sg * cos3).sum():.4f})")

# ---------------------------------------------------------------------------
# 2. SigLIP sapma ilklendirmesi
# ---------------------------------------------------------------------------
print("\n=== 2. SigLIP sapma ilklendirmesi (N=1024, d=512, rastgele birim vektörler) ===")
g = torch.Generator().manual_seed(0)
N, D = 1024, 512
xi = F.normalize(torch.randn(N, D, generator=g, dtype=torch.float64), dim=1)
yj = F.normalize(torch.randn(N, D, generator=g, dtype=torch.float64), dim=1)
cos_r = xi @ yj.T
print(f"rastgele çiftlerde cos: ort {cos_r.mean().item():+.4f}, std {cos_r.std().item():.4f}  (1/sqrt(d) = {D ** -0.5:.4f})")
for bad in (0.0, -10.0):
    tt = torch.tensor(10.0, dtype=torch.float64)           # t = exp(log 10) = 10
    bb = torch.tensor(bad, dtype=torch.float64, requires_grad=True)
    L = siglip_kaybi(cos_r, tt, bb)
    L.backward()
    etk = 2 * torch.eye(N, dtype=torch.float64) - 1
    lg = cos_r * tt + bb.detach()
    poz = -F.logsigmoid(etk * lg).diag().sum() / N
    neg = L.detach() - poz
    print(f"b = {bad:+5.1f}: kayıp {L.item():8.3f} = pozitif {poz.item():7.3f} + negatif {neg.item():8.3f};  dL/db = {bb.grad.item():+9.3f}")
# karşılaştırma: softmax kaybı ilk değeri ln N
print(f"softmax (CLIP) ilk kayıp ~ ln N = {np.log(N):.3f}  (olcek=1 iken logitler ~0)")

# ---------------------------------------------------------------------------
# 3. Önceden eğitilmiş modeller
# ---------------------------------------------------------------------------
print("\n=== 3. Önceden eğitilmiş modeller ===")
AD = {"CLIP": "openai/clip-vit-base-patch32", "SigLIP 2": "google/siglip2-base-patch16-224"}
model, tok, isl = {}, {}, {}
for k, ad in AD.items():
    model[k] = AutoModel.from_pretrained(ad).to(cihaz).eval()
    tok[k] = AutoTokenizer.from_pretrained(ad)
    isl[k] = AutoProcessor.from_pretrained(ad)
    npar = sum(p.numel() for p in model[k].parameters()) / 1e6
    gor = sum(p.numel() for p in model[k].vision_model.parameters()) / 1e6
    met = sum(p.numel() for p in model[k].text_model.parameters()) / 1e6
    gom = model[k].text_model.embeddings.token_embedding.weight
    print(f"{k:9s} {ad}: toplam {npar:.1f} M (görüntü kulesi {gor:.1f} M, metin kulesi {met:.1f} M; bunun {gom.numel() / 1e6:.1f} M'i sözcük gömme tablosu {tuple(gom.shape)})")
sc_clip = model["CLIP"].logit_scale.exp().item()
t_sg = model["SigLIP 2"].logit_scale.exp().item()
b_sg = model["SigLIP 2"].logit_bias.item()
print(f"CLIP: exp(t) = {sc_clip:.3f}  (tau = {1 / sc_clip:.4f}; makale: üst sınır 100)")
print(f"SigLIP 2: exp(t') = {t_sg:.3f}, b = {b_sg:.3f}")
ort = {k: tuple(isl[k].image_processor.image_mean) for k in AD}
std = {k: tuple(isl[k].image_processor.image_std) for k in AD}
boyut = {k: model[k].config.vision_config.image_size for k in AD}
print("görüntü boyutu:", boyut, "| ort:", {k: tuple(round(x, 4) for x in v) for k, v in ort.items()})
print("görüntü kulesi genişliği:", {k: model[k].config.vision_config.hidden_size for k in AD})


def _t(o):
    """Yeni transformers sürümlerinde get_*_features nesne döndürebilir."""
    return o if torch.is_tensor(o) else o.pooler_output


@torch.no_grad()
def metin_oz(k, metinler, bs=256, kip="dogru"):
    """kip (yalnız SigLIP 2): "dogru" = küçük harf + 64'e doldurma; "uzun" = en uzun metne doldurma; "buyuk" = harfleri olduğu gibi bırak."""
    cik = []
    for i in range(0, len(metinler), bs):
        parca = metinler[i:i + bs]
        if k == "SigLIP 2":      # SigLIP 2: küçük harf ve 64 belirteçe doldurma kullanılır (yanlış kip Bölüm 4'te ölçülür)
            if kip != "buyuk":
                parca = [m.lower() for m in parca]
            giris = tok[k](parca, padding=("longest" if kip == "uzun" else "max_length"), max_length=64, truncation=True, return_tensors="pt")
        else:
            giris = tok[k](parca, padding=True, truncation=True, return_tensors="pt")
        cik.append(_t(model[k].get_text_features(**giris.to(cihaz))).float())
    return F.normalize(torch.cat(cik), dim=-1)


@torch.no_grad()
def goruntu_oz(k, pix, bs=250):
    cik = []
    for i in range(0, len(pix), bs):
        cik.append(_t(model[k].get_image_features(pixel_values=pix[i:i + bs].to(cihaz))).float())
    return F.normalize(torch.cat(cik), dim=-1)


# ---- CIFAR-10 ----
SINIF = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def cifar_oku(dosyalar):
    xs, ys = [], []
    for d in dosyalar:
        with open(VERI / "cifar-10-batches-py" / d, "rb") as f:
            s = pickle.load(f, encoding="bytes")
        xs.append(s[b"data"].reshape(-1, 3, 32, 32))
        ys.append(np.array(s[b"labels"]))
    return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))


x_tr, y_tr = cifar_oku([f"data_batch_{i}" for i in range(1, 6)])
x_te, y_te = cifar_oku(["test_batch"])
y_te_np, y_tr_np = y_te.numpy(), y_tr.numpy()
MOD = {"CLIP": "bicubic", "SigLIP 2": "bilinear"}


def on_isle(k, x_u8, kayma=None):
    """uint8 (N,3,32,32) -> modelin girdisi. kayma: None, "gri", "dusuk" (16x16) ya da "ikisi"."""
    x = x_u8.to(cihaz).float() / 255
    if kayma in ("gri", "ikisi"):
        x = x.mean(1, keepdim=True).expand(-1, 3, -1, -1)
    if kayma in ("dusuk", "ikisi"):
        x = F.interpolate(F.avg_pool2d(x, 2), size=32, mode="bilinear", align_corners=False)
    x = F.interpolate(x, size=boyut[k], mode=MOD[k], align_corners=False).clamp(0, 1)
    m = torch.tensor(ort[k], device=cihaz).view(1, 3, 1, 1)
    s = torch.tensor(std[k], device=cihaz).view(1, 3, 1, 1)
    return (x - m) / s


def cifar_oz(k, x_u8, kayma=None, bs=250):
    cik = []
    for i in range(0, len(x_u8), bs):
        cik.append(goruntu_oz(k, on_isle(k, x_u8[i:i + bs], kayma)))
    return torch.cat(cik)


# GPU ön işlemenin HF işlemcisiyle denetimi
for k in AD:
    pil = [Image.fromarray(x_te[i].permute(1, 2, 0).numpy()) for i in range(8)]
    a = goruntu_oz(k, isl[k](images=pil, return_tensors="pt")["pixel_values"])
    b_ = cifar_oz(k, x_te[:8])
    print(f"{k}: GPU ön işleme ile HF işlemcisi gömme kosinüsü, en küçük = {(a * b_).sum(1).min().item():.4f}")

# kendi kaybımız ile HF kaybı: 8 farklı sınıf, istem "a photo of a {sinif}."
idx8 = [int(np.where(y_te_np == c)[0][0]) for c in range(8)]
met8 = [f"a photo of a {SINIF[c]}." for c in range(8)]
with torch.no_grad():
    for k in AD:
        zi = cifar_oz(k, x_te[idx8])
        zt = metin_oz(k, met8)
        cs = zi @ zt.T
        try:
            if k == "CLIP":
                benim = clip_kaybi(cs.double(), sc_clip).item()
                pix = on_isle(k, x_te[idx8])
                giris = tok[k](met8, padding=True, return_tensors="pt").to(cihaz)
                hf = model[k](input_ids=giris["input_ids"], attention_mask=giris["attention_mask"], pixel_values=pix, return_loss=True).loss.item()
            else:
                benim = siglip_kaybi(cs.double(), t_sg, b_sg).item()
                pix = on_isle(k, x_te[idx8])
                giris = tok[k]([m.lower() for m in met8], padding="max_length", max_length=64, return_tensors="pt").to(cihaz)
                hf = model[k](input_ids=giris["input_ids"], pixel_values=pix, return_loss=True).loss.item()
            print(f"{k}: kendi kaybımız {benim:.5f}, HF kaybı {hf:.5f}, fark {abs(benim - hf):.1e}")
        except Exception as ex:
            print(f"{k}: HF kaybı denetlenemedi ({type(ex).__name__}); kendi kaybımız {benim:.5f}")

# ---------------------------------------------------------------------------
# 4. Sıfır atışlı sınıflandırıcı: sınıf adlarından metin gömmesi tablosu
# ---------------------------------------------------------------------------
print("\n=== 4. Sıfır atışlı sınıflandırıcı (CIFAR-10 test, 10 000 görüntü) ===")
SABLON = ["a photo of a {}.", "a photo of the {}.", "a cropped photo of a {}.", "a close-up photo of a {}.",
          "a blurry photo of a {}.", "a low resolution photo of a {}.", "a photo of a big {}.", "a photo of a small {}."]


def sinif_tablosu(k, adlar, sablonlar, kip="dogru"):
    """W[c] = normalize(mean_s normalize(E_t(sablon_s.format(ad_c)))). Şekil: (C, d)."""
    cik = []
    for ad in adlar:
        e = metin_oz(k, [s.format(ad) for s in sablonlar], kip=kip)
        cik.append(F.normalize(e.mean(0), dim=-1))
    return torch.stack(cik)


t0 = time.time()
Z_te = {k: cifar_oz(k, x_te) for k in AD}
print(f"görüntü gömmeleri: {({k: tuple(v.shape) for k, v in Z_te.items()})}, süre {time.time() - t0:.1f} sn")
yt = torch.tensor(y_te_np, device=cihaz)


def dogru_vektor(Z, W, y):
    return ((Z @ W.T).argmax(1) == y).cpu().numpy().astype(float)


def boot_se(d, n=2000, seed=0):
    r = np.random.default_rng(seed)
    return np.std([d[r.integers(0, len(d), len(d))].mean() for _ in range(n)])


def boot_fark(a, b, n=2000, seed=0):
    r = np.random.default_rng(seed)
    fk = []
    for _ in range(n):
        i = r.integers(0, len(a), len(a))
        fk.append(a[i].mean() - b[i].mean())
    return np.percentile(fk, [2.5, 97.5])


sonuc4 = {}
W_bare, W_tek, W_ens = {}, {}, {}
for k in AD:
    W_bare[k] = sinif_tablosu(k, SINIF, ["{}"])
    W_tek[k] = sinif_tablosu(k, SINIF, ["a photo of a {}."])
    W_ens[k] = sinif_tablosu(k, SINIF, SABLON)
    tek = [dogru_vektor(Z_te[k], sinif_tablosu(k, SINIF, [s]), yt) for s in SABLON]
    d_bare, d_tek, d_ens = (dogru_vektor(Z_te[k], W, yt) for W in (W_bare[k], W_tek[k], W_ens[k]))
    sonuc4[k] = dict(bare=d_bare, tek=d_tek, ens=d_ens, sablonlar=[d.mean() for d in tek])
    print(f"\n{k}: metin tablosu W şekli {tuple(W_ens[k].shape)} (sınıf, gömme)")
    print(f"  yalnız sınıf adı        : {100 * d_bare.mean():.2f} % (± {100 * boot_se(d_bare):.2f})")
    print(f"  'a photo of a {{}}.'      : {100 * d_tek.mean():.2f} % (± {100 * boot_se(d_tek):.2f})")
    print(f"  8 şablon topluluğu      : {100 * d_ens.mean():.2f} % (± {100 * boot_se(d_ens):.2f})")
    print("  tek tek 8 şablon        : " + ", ".join(f"{100 * d.mean():.2f}" for d in tek))
    ort_s, std_s = np.mean([d.mean() for d in tek]), np.std([d.mean() for d in tek])
    print(f"  8 şablonun ortalaması {100 * ort_s:.2f} %, std {100 * std_s:.2f}, en iyi {100 * max(d.mean() for d in tek):.2f}, en kötü {100 * min(d.mean() for d in tek):.2f}")
    lo, hi = boot_fark(d_tek, d_bare)
    print(f"  şablon - yalnız ad farkı: {100 * (d_tek.mean() - d_bare.mean()):+.2f} puan, eşli bootstrap %95 [{100 * lo:+.2f}, {100 * hi:+.2f}]")
    lo, hi = boot_fark(d_ens, d_tek)
    print(f"  topluluk - tek şablon   : {100 * (d_ens.mean() - d_tek.mean()):+.2f} puan, eşli bootstrap %95 [{100 * lo:+.2f}, {100 * hi:+.2f}]")

# SigLIP 2 metin ön işleme hatası: doldurma ve harf büyüklüğü (SigLIP 2 belirteçleyicisi harfi küçültmez)
for kip, ad in (("dogru", "küçük harf + 64'e doldurma (doğru)"), ("uzun", "küçük harf + en uzun metne doldurma")):
    d = dogru_vektor(Z_te["SigLIP 2"], sinif_tablosu("SigLIP 2", SINIF, SABLON, kip=kip), yt)
    print(f"SigLIP 2 metin ön işleme: {ad:42s} {100 * d.mean():.2f} %")
d = dogru_vektor(Z_te["SigLIP 2"], sinif_tablosu("SigLIP 2", [a.upper() for a in SINIF], [s.upper() for s in SABLON], kip="buyuk"), yt)
print(f"SigLIP 2 metin ön işleme: {'bütün metin BÜYÜK HARF, 64 doldurma':42s} {100 * d.mean():.2f} %")

# sıfır atışlı sınıflandırıcı = L2 normlu, sapmasız, sıcaklıklı çok sınıflı lojistik regresyon
k = "CLIP"
lg = Z_te[k][:3] @ W_ens[k].T * sc_clip
pr = lg.softmax(1)
print(f"\nCLIP ilk 3 test görüntüsü: gerçek {[SINIF[i] for i in y_te_np[:3]]}, tahmin {[SINIF[i] for i in pr.argmax(1).tolist()]}")
print("  softmax olasılığı (en yüksek):", [round(x, 4) for x in pr.max(1).values.tolist()])
k = "SigLIP 2"
ps = torch.sigmoid(Z_te[k][:3] @ W_ens[k].T * t_sg + b_sg)
print(f"SigLIP 2 aynı 3 görüntü: tahmin {[SINIF[i] for i in ps.argmax(1).tolist()]}")
print("  sigmoid olasılıkları (10 sınıf, görüntü başına toplam 1 değil):")
for i in range(3):
    print("   ", [round(x, 3) for x in ps[i].tolist()], f"toplam {ps[i].sum().item():.3f}")

# ---------------------------------------------------------------------------
# 5. COCO nesne kırpıkları: sınıf adı eş anlamlılığı
# ---------------------------------------------------------------------------
print("\n=== 5. COCO val2017 nesne kırpıkları (kendi görüntülerimiz) ===")
dj = json.load(open(VERI / "coco" / "annotations" / "instances_val2017.json"))
var = {int(f.stem) for f in (VERI / "coco" / "val2017").glob("*.jpg")}
kat = {c["id"]: c["name"] for c in dj["categories"]}
imgs = {i["id"]: i for i in dj["images"]}
kirp_say = {}
adaylar = []
for a in sorted(dj["annotations"], key=lambda a: a["id"]):
    x0, y0, w, h = a["bbox"]
    if a["image_id"] in var and not a["iscrowd"] and w >= 48 and h >= 48:
        adaylar.append(a)
        kirp_say[kat[a["category_id"]]] = kirp_say.get(kat[a["category_id"]], 0) + 1
secili = sorted([c for c, n in kirp_say.items() if n >= 10])
rng = np.random.default_rng(0)
kirp, etiket = [], []
sayac = {}
for a in adaylar:
    ad = kat[a["category_id"]]
    if ad not in secili or sayac.get(ad, 0) >= 40:
        continue
    sayac[ad] = sayac.get(ad, 0) + 1
    im = Image.open(VERI / "coco" / "val2017" / imgs[a["image_id"]]["file_name"]).convert("RGB")
    x0, y0, w, h = a["bbox"]
    kirp.append(im.crop((int(x0), int(y0), int(x0 + w), int(y0 + h))))
    etiket.append(secili.index(ad))
etiket = np.array(etiket)
print(f"{len(kirp)} kırpık, {len(secili)} sınıf (her biri en az 10 kırpık, en çok 40): {secili}")
YENI_AD = {"tv": "television", "couch": "sofa", "cell phone": "mobile phone", "remote": "remote control",
           "mouse": "computer mouse", "orange": "orange fruit", "sports ball": "ball", "hair drier": "hair dryer",
           "dining table": "dining table", "potted plant": "potted plant"}
yeni_ad = [YENI_AD.get(c, c) for c in secili]
degisen = [(c, y) for c, y in zip(secili, yeni_ad) if c != y]
print("yeniden adlandırılanlar:", degisen)
ytc = torch.tensor(etiket, device=cihaz)
for k in AD:
    Zc = torch.cat([goruntu_oz(k, isl[k](images=kirp[i:i + 100], return_tensors="pt")["pixel_values"]) for i in range(0, len(kirp), 100)])
    d1 = dogru_vektor(Zc, sinif_tablosu(k, secili, ["{}"]), ytc)
    d2 = dogru_vektor(Zc, sinif_tablosu(k, secili, ["a photo of a {}."]), ytc)
    d3 = dogru_vektor(Zc, sinif_tablosu(k, secili, SABLON), ytc)
    d4 = dogru_vektor(Zc, sinif_tablosu(k, yeni_ad, SABLON), ytc)
    print(f"{k:9s} yalnız ad {100 * d1.mean():.2f} | tek şablon {100 * d2.mean():.2f} | topluluk {100 * d3.mean():.2f} | topluluk + yeni adlar {100 * d4.mean():.2f}"
          f"  (n = {len(d1)}, SE ≈ {100 * boot_se(d4):.2f})")
    if k == "CLIP":
        for c, y in degisen:
            ii = etiket == secili.index(c)
            print(f"   {c:12s} n={ii.sum():3d}  eski ad {100 * d3[ii].mean():5.1f} %  yeni ad {100 * d4[ii].mean():5.1f} %")

# ---------------------------------------------------------------------------
# 6. Doğrusal yoklama (aynı gömmeler) ve az örnekli karşılaştırma
# ---------------------------------------------------------------------------
print("\n=== 6. Doğrusal yoklama: CIFAR-10, aynı L2 normlu gömmeler ===")
rg = np.random.default_rng(0)
havuz, val = [], []
for c in range(10):
    ic = rg.permutation(np.where(y_tr_np == c)[0])
    havuz.append(ic[:500])
    val.append(ic[500:600])
havuz, val = np.concatenate(havuz), np.concatenate(val)       # 5000 eğitim havuzu, 1000 doğrulama
Z_havuz = {k: cifar_oz(k, x_tr[havuz]).cpu().numpy() for k in AD}
Z_val = {k: cifar_oz(k, x_tr[val]).cpu().numpy() for k in AD}
y_havuz, y_val = y_tr_np[havuz], y_tr_np[val]
Zte_np = {k: Z_te[k].cpu().numpy() for k in AD}
CGRID = [1, 10, 100, 1000]


def yokla(k, Zx, yx, Zte_k=None):
    """C'yi doğrulama kümesinde seçer; (test doğruluğu, C, model) döndürür."""
    en = (-1, None, None)
    for C in CGRID:
        m = LogisticRegression(C=C, max_iter=1000).fit(Zx, yx)
        a = m.score(Z_val[k], y_val)
        if a > en[0] + 1e-9:
            en = (a, C, m)
    return en[2].score(Zte_np[k] if Zte_k is None else Zte_k, y_te_np), en[1], en[2]


KS = [1, 2, 4, 8, 16, 64, 500]
yoklama = {k: {} for k in AD}
t0 = time.time()
print(f"{'k/sınıf':>8s} | " + " | ".join(f"{k:^24s}" for k in AD))
for kk in KS:
    sat = []
    for k in AD:
        accs, Cs = [], []
        for d in range(3 if kk <= 16 else 1):
            r = np.random.default_rng(100 + d)
            sec = np.concatenate([r.permutation(np.where(y_havuz == c)[0])[:kk] for c in range(10)])
            a, C, _ = yokla(k, Z_havuz[k][sec], y_havuz[sec])
            accs.append(a)
            Cs.append(C)
        yoklama[k][kk] = (np.mean(accs), np.std(accs))
        sat.append(f"{100 * np.mean(accs):6.2f} (± {100 * np.std(accs):4.2f}) C={Cs[0]:<5d}")
    print(f"{kk:8d} | " + " | ".join(f"{s:^24s}" for s in sat))
sifir = {k: sonuc4[k]["ens"].mean() for k in AD}
print("sıfır atışlı (8 şablon topluluğu): " + ", ".join(f"{k} {100 * v:.2f} %" for k, v in sifir.items()))
for k in AD:
    kes = next((kk for kk in KS if yoklama[k][kk][0] > sifir[k]), None)
    print(f"{k}: doğrusal yoklama sıfır atışlıyı ilk geçtiği sınıf başına örnek sayısı = {kes}")
print(f"(yoklama süresi {time.time() - t0:.0f} sn)")

# ---------------------------------------------------------------------------
# 7. Dağılım kayması: gri tonlama, 16x16 çözünürlük, ikisi birlikte
# ---------------------------------------------------------------------------
print("\n=== 7. Dağılım kayması (sentetik; makaledeki doğal kayma değil). Yoklama eğitimi: 5000 temiz görüntü ===")
kayma_tablo = {}
for k in AD:
    _, C, mdl = yokla(k, Z_havuz[k], y_havuz)
    sz_t = dogru_vektor(Z_te[k], W_ens[k], yt).mean()
    dy_t = mdl.score(Zte_np[k], y_te_np)
    print(f"{k} (yoklama C={C}): temiz sıfır atışlı {100 * sz_t:.2f} %, temiz doğrusal yoklama {100 * dy_t:.2f} %")
    for kay, ad in (("gri", "gri tonlama"), ("dusuk", "16x16 çözünürlük"), ("ikisi", "gri + 16x16")):
        Zk = cifar_oz(k, x_te, kayma=kay)
        sz_k = dogru_vektor(Zk, W_ens[k], yt).mean()
        dy_k = mdl.score(Zk.cpu().numpy(), y_te_np)
        kayma_tablo[(k, kay)] = (sz_t, sz_k, dy_t, dy_k)
        print(f"   {ad:17s} sıfır atışlı {100 * sz_k:.2f} % (düşüş {100 * (sz_t - sz_k):.2f} puan) | "
              f"doğrusal yoklama {100 * dy_k:.2f} % (düşüş {100 * (dy_t - dy_k):.2f} puan)")

# ---------------------------------------------------------------------------
# 8. Açık küme: bilinmeyen sınıf
# ---------------------------------------------------------------------------
print("\n=== 8. Açık küme: etiket kümesi 7 sınıf (airplane..frog); bilinmeyen: horse, ship, truck ===")
bilinen = np.where(y_te_np < 7)[0]
bilinmeyen = np.where(y_te_np >= 7)[0]
skor = {}
for k in AD:
    W7 = sinif_tablosu(k, SINIF[:7], SABLON)
    cs = Z_te[k] @ W7.T
    if k == "CLIP":
        olas = (cs * sc_clip).softmax(1).max(1).values
        isim = "en büyük softmax olasılığı"
    else:
        olas = torch.sigmoid(cs * t_sg + b_sg).max(1).values
        isim = "en büyük sigmoid olasılığı"
    kos = cs.max(1).values
    olas, kos = olas.cpu().numpy(), kos.cpu().numpy()
    etk = np.r_[np.ones(len(bilinen)), np.zeros(len(bilinmeyen))]
    ix = np.r_[bilinen, bilinmeyen]
    skor[k] = (olas, kos)
    acc7 = (cs[torch.tensor(bilinen, device=cihaz)].argmax(1).cpu().numpy() == y_te_np[bilinen]).mean()
    print(f"{k:9s} bilinen 7 sınıf doğruluğu {100 * acc7:.2f} %; {isim}: bilinen ort {olas[bilinen].mean():.3f}, bilinmeyen ort {olas[bilinmeyen].mean():.3f}; "
          f"AUROC {roc_auc_score(etk, olas[ix]):.4f} (olasılık), {roc_auc_score(etk, kos[ix]):.4f} (en büyük kosinüs)")

# ---------------------------------------------------------------------------
# Şekiller
# ---------------------------------------------------------------------------
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
REN = {"CLIP": "#1f77b4", "SigLIP 2": "#d95f02"}

fig, ax = plt.subplots(figsize=(7, 4))
for k in AD:
    m = [100 * yoklama[k][kk][0] for kk in KS]
    s = [100 * yoklama[k][kk][1] for kk in KS]
    ax.errorbar(KS, m, yerr=s, marker="o", color=REN[k], label=f"{k} doğrusal yoklama", capsize=3)
    ax.axhline(100 * sifir[k], color=REN[k], ls="--", label=f"{k} sıfır atışlı ({100 * sifir[k]:.1f} %)")
ax.set_xscale("log")
ax.set_xlabel("sınıf başına eğitim örneği k")
ax.set_ylabel("CIFAR-10 test doğruluğu (%)")
ax.set_title("Sıfır atışlı ve az örnekli doğrusal yoklama")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(CIKTI / "0022_az_atis_dogrusal.png", dpi=130)
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
for ax, k in zip(axs, AD):
    v = [100 * x for x in sonuc4[k]["sablonlar"]]
    ax.bar(range(8), v, color=REN[k], alpha=0.8)
    ax.axhline(100 * sonuc4[k]["bare"].mean(), color="gray", ls=":", label="yalnız sınıf adı")
    ax.axhline(100 * sonuc4[k]["ens"].mean(), color="black", ls="--", label="8 şablon topluluğu")
    ax.set_xticks(range(8))
    ax.set_xticklabels([f"Ş{i + 1}" for i in range(8)])
    ax.set_ylim(min(min(v), 100 * sonuc4[k]["bare"].mean()) - 3, max(max(v), 100 * sonuc4[k]["ens"].mean()) + 2)
    ax.set_title(f"{k}: tek şablonlar")
    ax.set_ylabel("CIFAR-10 test doğruluğu (%)")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0022_istem_sablonlari.png", dpi=130)
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, k in zip(axs, AD):
    olas, _ = skor[k]
    bins = np.linspace(0, 1, 26)
    ax.hist(olas[bilinen], bins=bins, alpha=0.6, color="#2ca02c", label="bilinen sınıflar", density=True)
    ax.hist(olas[bilinmeyen], bins=bins, alpha=0.6, color="#d62728", label="bilinmeyen sınıflar", density=True)
    ax.set_title(f"{k}: " + ("en büyük softmax olasılığı" if k == "CLIP" else "en büyük sigmoid olasılığı"))
    ax.set_xlabel("skor")
    ax.set_ylabel("yoğunluk")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0022_acik_kume.png", dpi=130)
plt.close(fig)
print("\nPNG:", "0022_az_atis_dogrusal.png, 0022_istem_sablonlari.png, 0022_acik_kume.png")
print(f"toplam süre {time.time() - t_bas:.0f} sn, tepe GPU belleği {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
```

Gerçek çıktı (bu makinede çalıştırıldı; Python'un ondalık noktası çıktıda olduğu gibi bırakıldı). Bölüm 1: elle örneğin sayıları. Bunlar Elle örnek'teki sayılarla aynı; autograd ile formül arasındaki fark 10⁻¹⁶ düzeyinde.

```
torch 2.15.0+cu132, transformers 5.24.1, cihaz cuda

=== 1. Kayıplar sıfırdan: 3x3 elle örnek ===
logits = cos * 5 =
 [[4.  1.  0.5]
 [1.5 3.  1. ]
 [0.  0.5 2.5]]
exp(logits) =
 [[54.598  2.718  1.649]
 [ 4.482 20.086  2.718]
 [ 1.     1.649 12.182]]
satır toplamları (görüntü başına): [58.965 27.286 14.831]
sütun toplamları (metin başına)   : [60.08  24.453 16.549]
köşegen olasılığı, satır softmax : [0.9259 0.7361 0.8214]
köşegen olasılığı, sütun softmax : [0.9088 0.8214 0.7361]
-ln p satır: [0.0769 0.3064 0.1967]   -ln p sütun: [0.0957 0.1967 0.3064]
loss_satir = 0.1933, loss_sutun = 0.1996, CLIP kaybı = 0.1965
torch cross_entropy ile CLIP kaybı = 0.1965  (fark 2.5e-16)
dL/dz autograd =
 [[-0.0276  0.0262  0.0213]
 [ 0.0398 -0.0737  0.044 ]
 [ 0.014   0.0298 -0.0737]]
dL/dz formül (P_satir + P_sutun - 2I)/(2n) ile fark: 1.7e-17

SigLIP: t = 5.0, b = -2.0
logits = t cos + b =
 [[ 2.  -1.  -1.5]
 [-0.5  1.  -1. ]
 [-2.  -1.5  0.5]]
her çiftin kaybı -ln sigmoid(z logit) =
 [[0.1269 0.3133 0.2014]
 [0.4741 0.3133 0.3133]
 [0.1269 0.2014 0.4741]]
köşegen (pozitif) toplamı = 0.9143, köşegen dışı (negatif) toplamı = 1.6304
SigLIP kaybı = toplam / n = 0.8482
Algorithm 1 (logsigmoid) ile = 0.8482  (fark 0.0e+00)
dL/dlogit autograd =
 [[-0.0397  0.0896  0.0608]
 [ 0.1258 -0.0896  0.0896]
 [ 0.0397  0.0608 -0.1258]]
dL/dlogit formül (sigmoid(l) - y)/n ile fark: 4.9e-17
dL/db = 0.2113 (formül: sum(g)  = 0.2113),  dL/dt = -0.0627 (formül: sum(g * cos) = -0.0627)
```

Bölüm 2: sapma ilklendirmesi. *b* = 0 iken ∂*L*/∂*b* = +510,956 (kuram: *n*/2 − 1 = 511); *b* = −10 iken −0,949. Kayıp 734,086 ve 10,050.

```
=== 2. SigLIP sapma ilklendirmesi (N=1024, d=512, rastgele birim vektörler) ===
rastgele çiftlerde cos: ort -0.0000, std 0.0442  (1/sqrt(d) = 0.0442)
b =  +0.0: kayıp  734.086 = pozitif   0.716 + negatif  733.371;  dL/db =  +510.956
b = -10.0: kayıp   10.050 = pozitif   9.999 + negatif    0.051;  dL/db =    -0.949
softmax (CLIP) ilk kayıp ~ ln N = 6.931  (olcek=1 iken logitler ~0)
```

Bölüm 3: ağırlıklar. CLIP *e*ᵗ = 100,000 (kırpma sınırı). SigLIP 2: `e^(t′) = 112,669`, *b* = −16,772; *p* > 0,5 için *s* > −*b*/*t* = 0,149 gerekir. Kendi kayıplarımız HF kayıplarıyla 10⁻⁷ içinde eşit.

```
=== 3. Önceden eğitilmiş modeller ===
CLIP      openai/clip-vit-base-patch32: toplam 151.3 M (görüntü kulesi 87.5 M, metin kulesi 63.2 M; bunun 25.3 M'i sözcük gömme tablosu (49408, 512))
SigLIP 2  google/siglip2-base-patch16-224: toplam 375.2 M (görüntü kulesi 92.9 M, metin kulesi 282.3 M; bunun 196.6 M'i sözcük gömme tablosu (256000, 768))
CLIP: exp(t) = 100.000  (tau = 0.0100; makale: üst sınır 100)
SigLIP 2: exp(t') = 112.669, b = -16.772
görüntü boyutu: {'CLIP': 224, 'SigLIP 2': 224} | ort: {'CLIP': (0.4815, 0.4578, 0.4082), 'SigLIP 2': (0.5, 0.5, 0.5)}
görüntü kulesi genişliği: {'CLIP': 768, 'SigLIP 2': 768}
CLIP: GPU ön işleme ile HF işlemcisi gömme kosinüsü, en küçük = 0.9721
SigLIP 2: GPU ön işleme ile HF işlemcisi gömme kosinüsü, en küçük = 0.9969
CLIP: kendi kaybımız 0.21367, HF kaybı 0.21367, fark 9.0e-08
SigLIP 2: kendi kaybımız 4.54276, HF kaybı 4.54276, fark 7.5e-08
```

Bölüm 4: sıfır atışlı sınıflandırma (CIFAR-10 test, *n* = 10 000).

```
=== 4. Sıfır atışlı sınıflandırıcı (CIFAR-10 test, 10 000 görüntü) ===
görüntü gömmeleri: {'CLIP': (10000, 512), 'SigLIP 2': (10000, 768)}, süre 28.2 sn

CLIP: metin tablosu W şekli (10, 512) (sınıf, gömme)
  yalnız sınıf adı        : 87.31 % (± 0.34)
  'a photo of a {}.'      : 88.19 % (± 0.32)
  8 şablon topluluğu      : 88.94 % (± 0.31)
  tek tek 8 şablon        : 88.19, 89.14, 89.02, 86.93, 88.18, 89.10, 87.38, 86.96
  8 şablonun ortalaması 88.11 %, std 0.88, en iyi 89.14, en kötü 86.93
  şablon - yalnız ad farkı: +0.88 puan, eşli bootstrap %95 [+0.43, +1.31]
  topluluk - tek şablon   : +0.75 puan, eşli bootstrap %95 [+0.50, +1.01]

SigLIP 2: metin tablosu W şekli (10, 768) (sınıf, gömme)
  yalnız sınıf adı        : 92.40 % (± 0.27)
  'a photo of a {}.'      : 93.74 % (± 0.24)
  8 şablon topluluğu      : 93.40 % (± 0.25)
  tek tek 8 şablon        : 93.74, 92.83, 93.50, 93.22, 92.73, 92.68, 90.89, 92.65
  8 şablonun ortalaması 92.78 %, std 0.81, en iyi 93.74, en kötü 90.89
  şablon - yalnız ad farkı: +1.34 puan, eşli bootstrap %95 [+1.01, +1.68]
  topluluk - tek şablon   : -0.34 puan, eşli bootstrap %95 [-0.58, -0.11]
SigLIP 2 metin ön işleme: küçük harf + 64'e doldurma (doğru)         93.40 %
SigLIP 2 metin ön işleme: küçük harf + en uzun metne doldurma        27.26 %
SigLIP 2 metin ön işleme: bütün metin BÜYÜK HARF, 64 doldurma        9.86 %

CLIP ilk 3 test görüntüsü: gerçek ['cat', 'ship', 'ship'], tahmin ['cat', 'ship', 'automobile']
  softmax olasılığı (en yüksek): [0.623, 0.9933, 0.5554]
SigLIP 2 aynı 3 görüntü: tahmin ['cat', 'ship', 'ship']
  sigmoid olasılıkları (10 sınıf, görüntü başına toplam 1 değil):
    [0.0, 0.0, 0.001, 0.019, 0.001, 0.004, 0.001, 0.0, 0.0, 0.0] toplam 0.027
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.077, 0.0] toplam 0.078
    [0.001, 0.012, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.029, 0.006] toplam 0.048
```

Bölüm 5: COCO nesne kırpıkları.

```
=== 5. COCO val2017 nesne kırpıkları (kendi görüntülerimiz) ===
929 kırpık, 47 sınıf (her biri en az 10 kırpık, en çok 40): ['backpack', 'banana', 'bed', 'bench', 'bicycle', 'boat', 'bottle', 'bowl', 'broccoli', 'bus', 'car', 'carrot', 'cat', 'cell phone', 'chair', 'couch', 'cup', 'dining table', 'elephant', 'handbag', 'horse', 'hot dog', 'keyboard', 'kite', 'knife', 'laptop', 'motorcycle', 'orange', 'oven', 'person', 'pizza', 'potted plant', 'refrigerator', 'sandwich', 'sheep', 'sink', 'suitcase', 'surfboard', 'teddy bear', 'tennis racket', 'tie', 'toilet', 'train', 'truck', 'tv', 'wine glass', 'zebra']
yeniden adlandırılanlar: [('cell phone', 'mobile phone'), ('couch', 'sofa'), ('orange', 'orange fruit'), ('tv', 'television')]
CLIP      yalnız ad 70.72 | tek şablon 73.41 | topluluk 74.38 | topluluk + yeni adlar 74.49  (n = 929, SE ≈ 1.43)
   cell phone   n= 13  eski ad  84.6 %  yeni ad  84.6 %
   couch        n= 25  eski ad  64.0 %  yeni ad  68.0 %
   orange       n= 15  eski ad 100.0 %  yeni ad 100.0 %
   tv           n= 27  eski ad  48.1 %  yeni ad  51.9 %
SigLIP 2  yalnız ad 83.96 | tek şablon 83.75 | topluluk 84.07 | topluluk + yeni adlar 83.85  (n = 929, SE ≈ 1.20)
```

Bölüm 6: doğrusal yoklama.

```
=== 6. Doğrusal yoklama: CIFAR-10, aynı L2 normlu gömmeler ===
 k/sınıf |           CLIP           |         SigLIP 2        
       1 |  66.31 (± 1.41) C=1000   |  72.85 (± 4.06) C=10    
       2 |  77.06 (± 1.14) C=100    |  84.38 (± 2.97) C=10    
       4 |  84.20 (± 0.31) C=100    |  88.66 (± 1.16) C=100   
       8 |  87.56 (± 0.89) C=1000   |  92.18 (± 0.51) C=10    
      16 |  89.54 (± 0.64) C=10     |  93.57 (± 0.37) C=10    
      64 |  91.68 (± 0.00) C=1      |  94.98 (± 0.00) C=10    
     500 |  93.87 (± 0.00) C=10     |  95.45 (± 0.00) C=1     
sıfır atışlı (8 şablon topluluğu): CLIP 88.94 %, SigLIP 2 93.40 %
CLIP: doğrusal yoklama sıfır atışlıyı ilk geçtiği sınıf başına örnek sayısı = 16
SigLIP 2: doğrusal yoklama sıfır atışlıyı ilk geçtiği sınıf başına örnek sayısı = 16
(yoklama süresi 38 sn)
```

Bölüm 7: sentetik dağılım kayması.

```
=== 7. Dağılım kayması (sentetik; makaledeki doğal kayma değil). Yoklama eğitimi: 5000 temiz görüntü ===
CLIP (yoklama C=100): temiz sıfır atışlı 88.94 %, temiz doğrusal yoklama 93.90 %
   gri tonlama       sıfır atışlı 72.83 % (düşüş 16.11 puan) | doğrusal yoklama 80.43 % (düşüş 13.47 puan)
   16x16 çözünürlük  sıfır atışlı 62.41 % (düşüş 26.53 puan) | doğrusal yoklama 64.49 % (düşüş 29.41 puan)
   gri + 16x16       sıfır atışlı 37.66 % (düşüş 51.28 puan) | doğrusal yoklama 33.36 % (düşüş 60.54 puan)
SigLIP 2 (yoklama C=1): temiz sıfır atışlı 93.40 %, temiz doğrusal yoklama 95.45 %
   gri tonlama       sıfır atışlı 78.24 % (düşüş 15.16 puan) | doğrusal yoklama 79.75 % (düşüş 15.70 puan)
   16x16 çözünürlük  sıfır atışlı 72.44 % (düşüş 20.96 puan) | doğrusal yoklama 75.60 % (düşüş 19.85 puan)
   gri + 16x16       sıfır atışlı 47.66 % (düşüş 45.74 puan) | doğrusal yoklama 40.88 % (düşüş 54.57 puan)
```

Bölüm 8: açık küme.

```
=== 8. Açık küme: etiket kümesi 7 sınıf (airplane..frog); bilinmeyen: horse, ship, truck ===
CLIP      bilinen 7 sınıf doğruluğu 89.31 %; en büyük softmax olasılığı: bilinen ort 0.848, bilinmeyen ort 0.617; AUROC 0.7855 (olasılık), 0.9307 (en büyük kosinüs)
SigLIP 2  bilinen 7 sınıf doğruluğu 93.00 %; en büyük sigmoid olasılığı: bilinen ort 0.220, bilinmeyen ort 0.005; AUROC 0.9791 (olasılık), 0.9791 (en büyük kosinüs)

PNG: 0022_az_atis_dogrusal.png, 0022_istem_sablonlari.png, 0022_acik_kume.png
toplam süre 223 sn, tepe GPU belleği 3.90 GB
```

![Tek tek şablonların CIFAR-10 doğruluğu](gorsel/k1-sek-03.png)

*Şekil 3. Sekiz şablonun tek tek CIFAR-10 doğruluğu. Gri noktalı çizgi yalnız sınıf adı, siyah kesikli çizgi 8 şablonun topluluğu. CLIP'te tek şablonlar 86,93 ile 89,14 arasında dağılır; topluluk 88,94. SigLIP 2'de 90,89 ile 93,74 arası; topluluk 93,40, yani en iyi tek şablonun biraz altında ve ortalamanın (92,78) üstünde.*

![Sıfır atışlı ve az örnekli doğrusal yoklama](gorsel/k1-sek-04.png)

*Şekil 4. Sınıf başına *k* örnekle doğrusal yoklama (hata çubuğu: 3 farklı örnek seçimi, *k* ≥ 64 için tek çalıştırma) ve sıfır atışlı doğruluk (kesikli çizgi). Hem CLIP hem SigLIP 2'de eğri sıfır atışlı çizgiyi *k* = 16 ile *k* = 8 arasında geçer: *k* = 8'de altında (87,56 ve 92,18), *k* = 16'da üstünde (89,54 ve 93,57).*

![Bilinen ve bilinmeyen sınıflar için en büyük olasılık dağılımı](gorsel/k1-sek-05.png)

*Şekil 5. Etiket kümesi 7 sınıf; bilinmeyen sınıflar (horse, ship, truck) için en büyük skor. Solda CLIP'in en büyük softmax olasılığı: bilinmeyen görüntüler de çoğunlukla yüksek olasılık alır, iki dağılım üst üste biner. Sağda SigLIP 2'nin en büyük sigmoid olasılığı: bilinmeyenlerin neredeyse tamamı 0'a yakın.*

**Okuma.**

- **Şablon etkisi.** CLIP: yalnız ad 87,31 → tek şablon 88,19 (+0,88; eşli bootstrap %95 aralığı [+0,43; +1,31]) → topluluk 88,94 (+0,75 daha; [+0,50; +1,01]). SigLIP 2: 92,40 → 93,74 (+1,34; [+1,01; +1,68]) → topluluk 93,40. SigLIP 2'de topluluk, tek varsayılan şablondan 0,34 puan *kötü* ([−0,58; −0,11]); yani topluluk her zaman kazandırmaz. Topluluğun avantajı, test kümesine bakmadan seçilebilmesi: 8 şablonun ortalamasına göre CLIP'te +0,83 (88,11 → 88,94), SigLIP 2'de +0,62 (92,78 → 93,40). En iyi şablonu test kümesinde seçmek sızıntıdır. Makalenin %5 kazancı (ImageNet, 80 şablon) burada görülmez: CIFAR-10 doğruluğu zaten yüksek ve şablonlarımız 8 tane.
- **COCO kırpıkları (929 kırpık, 47 sınıf).** CLIP: 70,72 → 73,41 → 74,38 → yeni adlarla 74,49 (SE ≈ 1,43 puan). SigLIP 2: 83,96 → 83,75 → 84,07 → 83,85 (SE ≈ 1,20 puan). CLIP'te şablon kazancı (+2,7) SE'nin üstünde; SigLIP 2'de hiçbir fark SE'yi geçmez. Yeniden adlandırma: `tv` 13/27 → 14/27, `couch` 16/25 → 17/25; yani her biri tek kırpıklık fark. Bu ölçümle polisemi etkisi kanıtlanamaz, yalnız yönü (iyileşme) görülür.
- **SigLIP 2 metin ön işleme.** Küçük harf ve 64'e doldurma ile 93,40. En uzun metne doldurma: 27,26. Bütün metin büyük harf: 9,86 (10 sınıfta tesadüf %10'dur). Bu SigLIP 2 ağırlığı doldurma uzunluğuna ve harf büyüklüğüne duyarlı; belirteçleyici büyük harfi küçültmez (küçük harfli adlarla büyük harfli aynı sonucu vermez).
- **Sigmoid olasılıkları.** SigLIP 2 ilk 3 görüntüde en yüksek olasılık 0,019, 0,077, 0,029; toplam 0,027 ile 0,078 arası. Softmax'ta toplam 1 olurdu. Bu mutlak skorlar kalibre edilmiş "eşleşme olasılığı" olarak okunmaz: *b* = −16,77 ile skor düşüktür.
- **Doğrusal yoklama.** Sıfır atışlı sınıflandırıcıyı, CLIP'te de SigLIP 2'de de *k* = 16 örnek/sınıf geçer. Makalenin 4-shot eşdeğerliği 20 veri kümesinin ortalamasıdır (Şekil 6); tek veri kümesinde (CIFAR-10, 32×32 görüntüler 224'e büyütülmüş) eşik 16'dır. İkisi çelişmez: tek veri kümesi ortalamayı temsil etmez. Seçilen *C*, *k*'ye göre 1 ile 1000 arasında oynar.
- **Sentetik kayma.** Gri tonlama: CLIP sıfır atışlı −16,11 puan, yoklama −13,47; SigLIP 2: −15,16 ve −15,70. 16×16: CLIP −26,53 ve −29,41; SigLIP 2: −20,96 ve −19,85. İkisi birlikte: CLIP −51,28 ve −60,54; SigLIP 2: −45,74 ve −54,57. Altı karşılaştırmadan dördünde sıfır atışlının düşüşü daha küçük; ikisinde yoklamanın. Şiddetli kaymada sıfır atışlı daha yüksek kalır (CLIP 37,66 ve 33,36; SigLIP 2 47,66 ve 40,88). Kanıt zayıf ve karışık; makalenin doğal-kayma bulgusunu desteklemez ya da çürütmez. Her iki yöntem de bu kayma altında çöker.
- **Açık küme.** En büyük softmax olasılığı ile bilinen/bilinmeyen ayrımı (AUROC) CLIP'te 0,7855; aynı modelde en büyük kosinüsle 0,9307. Softmax, bütün logitlere eklenen sabiti göremediği için mutlak benzerlik bilgisini atar. SigLIP 2'de olasılık ve kosinüs aynı sıralamayı verir (sigmoid artan bir dönüşüm), AUROC 0,9791. Karşılaştırmada iki ağırlığın farklı mimari ve veriyle eğitildiğini unutma: temiz karşılaştırma CLIP'in kendi içindeki 0,7855'e karşı 0,9307'dir.

### Sık yapılan hatalar

**Hata 1: SigLIP 2 metnini CLIP gibi doldurmak.** Belirti: sıfır atışlı doğruluk yüzde onlara düşer, hata mesajı yoktur. Neden (açıklama; ayrıca doğrulamadık): konum gömmesi 64 uzunluğunda (`max_position_embeddings = 64`), en uzun metne doldurma ise kulenin beklediğinden çok farklı bir dolgu miktarı verir; belirteçleyici de harfi küçültmez. Ölçüm (CIFAR-10, 8 şablon topluluğu): 64'e doldurma 93,40; en uzun metne doldurma 27,26; bütün metin büyük harf 9,86 (10 sınıfta tesadüf %10). Düzeltme: `padding="max_length", max_length=64` ve metni küçük harfle ver.

**Hata 2: Sınıf adını şablonsuz ya da belirsiz kullanmak.** Belirti: "tv", "couch", "crane", "boxer" gibi adlarda ya da kısa adlarda doğruluk düşük. Neden: eğitim metni tam cümledir ve tek sözcük çok anlamlı olabilir (§3.1.4). Ölçüm: CLIP COCO kırpıklarında yalnız ad 70,72, topluluk 74,38. Düzeltme: "a photo of a {}." ya da veri kümesine özel şablon; belirsiz adı açık adla değiştir. Küçük bir veri kümesinde farkın SE altında kalabileceğini unutma.

**Hata 3: Topluluğu olasılık uzayında kurmak ya da normalleştirmeyi atlamak.** Belirti: her tahminde *S* kat metin hesabı; ya da sınıflar arasında hafif, sistematik bir skor kayması (bu derste ölçülmedi). Neden: makalenin topluluğu gömme uzayındadır; bir kez hesaplanır. `m_c` birim norma getirilmezse `‖m_c‖ ≤ 1` olan sınıfın logiti küçülür; sınıflar arası ölçek bozulur. Düzeltme: `W_c = m_c/‖m_c‖` ve *W*'yi sakla.

**Hata 4: Softmax olasılığını "güven" ya da açık küme skoru sanmak.** Belirti: etiket kümesinde olmayan nesne yüksek olasılıkla bir sınıfa atanır. Neden: softmax göreli; olasılıklar toplamı 1. Ölçüm: CLIP'te bilinmeyen sınıfların ortalama en büyük softmax olasılığı 0,617 (bilinen 0,848); AUROC 0,7855. Aynı modelde en büyük kosinüs 0,9307. Düzeltme: açık küme eşiği için olasılık yerine ham kosinüs ya da sigmoid skoru; eşiği doğrulama kümesinde seç.

**Hata 5: SigLIP'te sapmayı sıfırla başlatmak ya da sigmoid skorunu olasılık sanmak.** Belirti (eğitimde): ilk adımlarda kayıp çok büyük, *b* gradyanı baskın. Ölçüm: *n* = 1024, *t* = 10: *b* = 0 ile kayıp 734,086 ve ∂*L*/∂*b* = +510,956; *b* = −10 ile 10,050 ve −0,949. Belirti (çıkarımda): sigmoid skorları 0,02-0,08. Neden: model *n*² − *n* negatifin önselini taşır; *b* = −16,77. Düzeltme: eğitimde *b* = −10, *t*′ = ln 10; çıkarımda skoru ham olasılık değil sıralama ya da eşikli skor olarak kullan.

**Hata 6: Test kümesinde şablon ya da C seçmek.** Belirti: sıfır atışlı sonuç, doğrusal yoklamadan iyi görünür. Neden: en iyi tek şablonu ya da *C*'yi test doğruluğuna bakarak seçmek sızıntıdır. Ölçüm: şablon doğrulukları CLIP'te 86,93-89,14, SigLIP 2'de 90,89-93,74 arasında dağılır. Düzeltme: topluluk gibi test bilgisi kullanmayan bir seçim; *C* için ayrı doğrulama kümesi (bu derste 1 000 görüntü).

**Hata 7: Sıfır atışlı dayanıklılığı her kaymaya genellemek.** Belirti: "CLIP kaymaya dayanıklı" diye düşük çözünürlüklü ya da gri girdiye güvenmek. Neden: makale doğal kayma ve ImageNet'e eğitilmiş modellerle ölçer. Ölçüm: gri + 16×16 kaymasında CLIP sıfır atışlı 88,94 → 37,66; SigLIP 2 93,40 → 47,66. Düzeltme: kendi dağıtım kaymanda ölç; gerekiyorsa o kayma için artırma ya da ince ayar.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *n* = 256 çiftli bir batch'te iki kule rastgele ve bütün logitler eşit. Simetrik CLIP kaybı yaklaşık kaçtır?

a) 0

b) 256

c) ln 256 = 5,545

d) 2 ln 256 = 11,09

**Soru 2.** SigLIP'te *n* = 1024, *t* = 10, *b* = −10 ve başlangıçta *s*ᵢⱼ ≈ 0. Kayıp yaklaşık kaçtır?

a) ≈ 10,05 (pozitiflerden ≈ 10, negatiflerden ≈ 0,05)

b) ≈ 709,8 (*n* ln 2)

c) ≈ 6,93 (ln *n*)

d) ≈ 0,05

**Soru 3.** CLIP softmax kaybına SigLIP'teki gibi öğrenilen bir sapma *b* eklemek neden anlamsızdır?

a) Softmax sapma terimlerini her zaman sıfıra çeker.

b) Sapma ancak batch 32 binden büyükse işe yarar.

c) Sapma, kosinüs benzerliğinin aralığını bozar.

d) Bir satırın bütün logitlerine aynı sabit eklenirse softmax olasılıkları değişmez; ∂*L*/∂*b* = 0.

**Soru 4.** Sıfır atışlı sınıflandırıcıda istem topluluğu, `m_c = (1/S) Σ_s v(π_s (a_c))` ve `W_c = m_c/‖m_c‖`. Hangi ifade doğrudur?

a) Topluluk, *S* ayrı softmax olasılığının ortalamasıdır; her tahmin *S* kat metin hesabı ister.

b) Normalleştirmeden önce topluluk logitlerin ortalamasıdır; *W* bir kez hesaplanır ve tahmin maliyeti tek şablonla aynıdır.

c) `‖m_c‖ ≥ 1` olduğundan yeniden normalleştirme sınıf logitini her zaman küçültür.

d) Topluluk, görüntü kulesinde bir artırma ortalamasıdır; metin kulesine dokunmaz.

**Soru 5.** 7 sınıflık etiket kümesinde, kümede olmayan sınıfların görüntüleri için CLIP'in en büyük softmax olasılığıyla AUROC 0,7855, aynı modelin en büyük kosinüsüyle 0,9307 çıktı. Bunun en iyi açıklaması hangisidir?

a) Softmax, bütün logitlere eklenen sabiti görmez ve olasılık göreceli kalır; kosinüs mutlak benzerliği taşır.

b) Kosinüs ile olasılık aynı sıralamayı verir; fark ölçüm gürültüsüdür.

c) CLIP'in görüntü kulesi bilinmeyen sınıfları hiç temsil edemez.

d) Sıcaklık *e*ᵗ = 100 kosinüsleri sıfıra bastırır, bu yüzden kosinüs bilgisi kaybolur.

### Kendin yap

1. **Elle iki kayıp.** *n* = 2, `S = [0,5 0,3; 0,2 0,4]`. CLIP için *e*ᵗ = 5; SigLIP için *t* = 5, *b* = −2. İki kaybı ve SigLIP için ∂*L*/∂*b*'yi hesapla. **Cevap:**  CLIP: `z = [2,5 1,5; 1 2]`, üsler `[12,1825 4,4817; 2,7183 7,3891]`. Satır toplamları 16,6642; 10,1073, sütun toplamları 14,9008; 11,8707. *P*ᵢᵢˢᵃᵗ = 0,7311; 0,7311 (−ln = 0,3133 iki satırda), `L_(g→m) = 0,3133`. `P_ii^süt = 0,8176; 0,6225`, −ln = 0,2014; 0,4741; `L_(m→g) = 0,3377`. `L_(CLIP) = 0,3255`. SigLIP: `l = 5S−2 = [0,5 −0,5; −1 0]`. Köşegen: `ln(1 + e^(−0,5)) = 0,4741`; ln(1 + *e*⁰) = 0,6931. Köşegen dışı (ln(1 + *e*ˡ)): `ln(1 + e^(−0,5)) = 0,4741`; ln(1 + *e*⁻¹) = 0,3133. Toplam 1,9546; `L_(SigLIP) = 1,9546/2 = 0,9773`. *G* = (*σ*(*l*) − *I*)/2: `[−0,1888 0,1888; 0,1345 −0,25]`; ∂*L*/∂*b* = Σ *G* = −0,1155. Negatif: *b* artırılırsa kayıp azalır; pozitiflerin logiti fazla düşük.
2. **Sıfır toplam.** CLIP için Σᵢⱼ *G*ᵢⱼ = 0 olduğunu göster; sigmoid'de neden olmadığını açıkla. **Cevap:**  `Σ_ij G_ij = (1/2n)(Σ_i Σ_j P_ij^sat + Σ_j Σ_i P_ij^süt − 2 Σ_i δ_ii)`. Her satırda Σⱼ *P*ᵢⱼˢᵃᵗ = 1: ilk toplam *n*. Her sütunda `Σ_i P_ij^süt = 1`: ikinci toplam *n*. Σᵢ *δ*ᵢᵢ = *n*. Toplam (*n* + *n* − 2*n*)/(2*n*) = 0. Sigmoid'de Σᵢⱼ *G*ᵢⱼ = (Σᵢⱼ *σ*(*l*ᵢⱼ) − *n*)/*n*. Σᵢⱼ *σ*(*l*ᵢⱼ) serbest bir sayıdır: sabit *n* olmak zorunda değil, *n*²'ye kadar çıkabilir ve logitlerle değişir. *b* = 0'da ≈ *n*²/2, *b* = −10'da ≈ 0. Bu yüzden Σ *G* ≈ +511 (*b* = 0) ve ≈ −0,95 (*b* = −10) çıkar (kod, çıktı 1).
3. **Sıfır atışlıyı doğrusal yoklamanın önseli yap.** Kodun 6. bölümündeki *k* = 4 yoklamayı, ağırlığı *W*₀ = *e*ᵗ*W*ₑₙₛ ile başlatıp *λ*‖*W* − *W*₀‖² cezasıyla eğit. *λ*'yı doğrulama kümesinde seç. Makalenin gözlemiyle ne bekliyorsun? **Cevap:**  İskelet: `W = torch.nn.Parameter(olcek * W_ens.clone())`; kayıp `F.cross_entropy(Z @ W.T, y) + lam * ((W - W0) ** 2).sum()`; Adam ile birkaç yüz adım; *λ* ∈ {0, 10⁻³, 10⁻², 10⁻¹, 1, 10}. Beklenti (makale §3.1.5): doğrulama kümesinde seçilen *λ* çok büyük çıkar ve sonuç sıfır atışlı sınıflandırıcıdan ayırt edilemez olur; yani few-shot'ta örneğin ek bilgisi cezayla bastırılır. Bu derste bu deneyi çalıştırmadık; sonucu kendi verinde ölç ve *k* = 4 yoklamasıyla karşılaştır.

**Medium yazısı fikri.** Başlık: "Etiketsiz sınıf: CLIP ve SigLIP ile sıfır atışlı sınıflandırma". Üç şekil: (1) Şekil 1'deki *n*×*n* benzerlik matrisi ve iki kule; (2) Şekil 4'teki sıfır atışlı çizgisi ve doğrusal yoklama eğrisi; (3) Şekil 5'teki bilinmeyen sınıf için softmax ve sigmoid skor dağılımı.

## Konu 2: Açık sözlüklü tespit: Grounding DINO, OWLv2, YOLO-World

### Önce hatırla

Ön koşul: [Ders 0022](0022-clip-siglip.html) (görüntü-metin hizalama, sigmoid kaybı), [Ders 0019](0019-detr-uctan-uca-tespit.html) (DETR ve sorgu), [Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html) (mAP). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0022](0022-clip-siglip.html), Bölüm 8): Bir bölgenin sınıf skorları softmax ile üretilirse, bölge listedeki hiçbir sınıfa ait değilken ne olur? Sigmoid ile ne olur?

**Soru 2.** Soru 2 ([Ders 0019](0019-detr-uctan-uca-tespit.html), [Ders 0018](0018-macar-algoritmasi-atama.html)): DETR ailesinde çıkarımda neden NMS gerekmez? NMS'siz bir yoğun dedektörde (her yama bir kutu tahmin eder) ne olur?

**Soru 3.** Soru 3 ([Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html)): mAP için tespitler neden 0,001 gibi çok düşük bir güven eşiğiyle toplanır? Ders 0014'te aynı YOLO11n çıktısı 0,25 eşiğiyle süzülünce mAP ne oldu?

### Neden gerekli

Şimdiye kadarki tespit ağlarının çıktı katmanı sabitti: COCO için 80 sınıf, her biri için bir ağırlık satırı. Yeni sınıf, yeni etiket ve yeni eğitim demekti. [Ders 0022](0022-clip-siglip.html) sınıfı bir cümlenin gömmesine çevirdi. Bu ders o fikri tespite taşır: sınıf ağırlığı yerine **metin gömmesi** kullanılırsa sözlük çalışma zamanında seçilir.

- **Etiketsiz yeni sınıf:** "kiwi", "forklift", "oto kapı kolu" için kutu etiketi toplamadan ilk sonucu almak.
- **Otomatik etiketleme:** Bir modelin önerdiği kutuları insan onaylar (Ders 0039). Açık sözlüklü model, etiketleme sürecinin ilk önerisini verir.
- **Maliyet kararı:** Üç yaklaşımın bedeli çok farklıdır. Bu derste ölçülen kare başı gecikme yaklaşık 12 ms ile 156 ms arasındadır (Bölüm 5).

Cevaplayacağımız sorular: (1) Metin gömmesi bir tespit başlığına nasıl bağlanır? (2) Üç modelin bağlama yeri neden farklıdır ve bu fark neyin bedelidir? (3) Aynı sözlükte üçü COCO'da ne ölçer? (4) İstem ve eşik ne kadar oynatır?

**Kapsam sınırı.** CLIP ve SigLIP kayıpları [Ders 0022](0022-clip-siglip.html)'de. DETR sorgu mekanizması [Ders 0019](0019-detr-uctan-uca-tespit.html)'da. Eğitim bu derste yapılmaz: yalnız önceden eğitilmiş ağırlıklar çıkarımda ölçülür.

### Sezgi

**Kapalı küme** bir dedektörde sınıf bilgisi ağırlıktadır: kafa her bölge için *C* sayı üretir ve *C* eğitimde sabitlenir. **Açık sözlüklü** dedektörde sınıf bilgisi bir *metin gömmesidir*; *C* kullanıcının o an yazdığı sözcük sayısıdır. Bölge, bir sözcükle aynı uzaya düşerse (benzerlik yüksekse) o sözcüğün sınıfı verilir. Kutu bulma işi sözcükten bağımsızdır; sözcük yalnız hangi kutuya hangi adın yapışacağını seçer.

Üç modelin ayrıldığı nokta: **metin görüntü yoluna nerede girer?**

![Üç açık sözlüklü tespit mimarisinde metnin görüntüyle birleştiği yer](gorsel/k2-sek-01.png)

*Şekil 1. Metnin görüntüyle birleştiği yer. OWLv2'de görüntü yolu metni hiç görmez; sözlük değişince yalnız son nokta çarpımı yenilenir. YOLO-World'de sözlük bir kez kodlanır (çevrimdışı) ve hem boyuna (T-CSPLayer) hem kafaya girer. Grounding DINO'da metin kodlayıcı ve iki yönlü dikkat her istemde çalışır; görüntü öznitelikleri isteme bağlıdır. Bu fark Bölüm 5'teki gecikmenin kaynağıdır.*

- **Geç birleşme (OWLv2):** görüntü öznitelikleri sözlükten bağımsız. Bir görüntüyü bir kez işle, sınırsız sözlükle sorgula. Bedel: görüntü kulesi "ne aranıyor" bilgisinden yararlanamaz.
- **Orta birleşme (YOLO-World):** metin boyun katmanlarında görüntü özniteliklerini yönlendirir; sözlük sabitse kafa tek evrişime katlanır. Bedel: sözlük değişince boyun çıktıları da değişir.
- **Sıkı birleşme (Grounding DINO):** görüntü ve metin kodlayıcıda ve çözücüde karşılıklı dikkat eder. Aranan sözcük görüntü özniteliğini şekillendirir; en güçlü yol budur. Bedel: her kare ve her istem için tam bir ileri geçiş.

Bölge-metin hizalaması kayıp bölümünde [Ders 0022](0022-clip-siglip.html)'den tanıdık: bir benzerlik matrisi (bölge × sözcük) ve sigmoid ya da softmax. Fark: satırlar artık görüntüler değil, bir görüntünün bölgeleridir. Bu yüzden her bölge, sözlükte "hiçbiri" diyebilmelidir; bu da sigmoid ister (Bölüm 1 elle örnek).

### Matematik: adım adım

**Gösterim.** *C*: sözlükteki sözcük sayısı. *D*: ortak gömme boyutu. *e*ₖ ∈ ℝᴰ: *k*. bölgenin gömmesi (kutu başına bir tane). *w*ⱼ ∈ ℝᴰ: *j*. sözcüğün metin gömmesi, *ŵ*ⱼ = *w*ⱼ/‖*w*ⱼ‖. *s*ₖⱼ: *k*. bölge ile *j*. sözcüğün skoru. `N_I`: görüntü belirteci sayısı, `N_T`: metin belirteci sayısı, `N_q`: sorgu sayısı. *σ*(*l*) = 1/(1 + *e*⁻ˡ). elu(*x*) = *x* (*x* > 0), *e*ˣ − 1 (*x* ≤ 0).

#### 1. Kapalı küme ve açık küme

Kapalı küme kafa, öğrenilen bir matris `W ∈ ℝ^(C×D)` ile sınıf logitini üretir:

![Formül: z_{kj} = W_{j}^{\top} e_k + b_j, \qquad j = 1,\dots,C\ (\text{sabit}).](gorsel/k2-form-01.png)

Açık sözlüklü kafa aynı biçimi korur ama *W* öğrenilmez, bir metin kodlayıcı *g* üretir:

![Formül: w_j = g(T_j), \qquad s_{kj} = \phi(e_k, w_j), \qquad j = 1,\dots,C\ (\text{çalışma zamanında seçilir}).](gorsel/k2-form-02.png)

Burada *ϕ* üç modelde farklıdır (bu bölümün 2, 5 ve 6. alt başlıkları). Ortak olan: *g* görüntü-metin ön eğitimi görmüş bir dil kodlayıcıdır (OWLv2'de CLIP metin kulesi, YOLO-World'de CLIP ViT-B/32 metin kulesi, Grounding DINO'da BERT; kaynak: ilgili makalelerin kuruluş bölümleri). Böylece eğitimde hiç görülmemiş bir sözcük de anlamlı bir *w*ⱼ alır. Hesap yükü *C*'ye doğrusal bağlıdır: skor matrisi *K*×*C*.

#### 2. Bölge-metin skoru: üç biçim

![Tablo](gorsel/k2-tab-01.png)

**OWLv2 başlığı.** Son ViT katmanından belirteç *k* için *z*ₖ ∈ ℝ⁷⁶⁸ çıkar. Üç doğrusal katman vardır: sınıf gömmesi *c*ₖ = *Az*ₖ (*D* = 512), kayma *b*ₖ = *u*ᵀ*z*ₖ + *u*₀ ve ölçek *τ*ₖ = elu(*v*ᵀ*z*ₖ + *v*₀) + 1. Metin *j* için:

![Formül: s_{kj} = \Bigl(\frac{c_k^{\top} q_j}{\|c_k\|\,\|q_j\|} + b_k\Bigr)\,\tau_k, \qquad p_{kj} = \sigma(s_{kj}).](gorsel/k2-form-03.png)

Üç ayrıntı. (i) elu(*x*) > −1 olduğundan *τ*ₖ > 0: ölçek kosinüs sıralamasını bozmaz. (ii) Kayma ve ölçek belirtece özgüdür; her bölge kendi taban skor düzeyini taşır (ölçülen: kayma ortalaması −0,544, ölçek ortalaması 26,9, en küçük 15,0; kodda Bölüm 2). (iii) Her sözcük bağımsız sigmoid alır; "hiçbiri" mümkündür.

**YOLO-World, Eş. (1).** Makale (§3.2) `s_(k,j) = α·L2\text{-}Norm(e_k)·L2\text{-}Norm(w_j)^T + β` yazar ve "hem L2 normları hem de afin dönüşüm, bölge-metin eğitimini kararlı kılmak için önemlidir" der. Bu derste kullanılan `yolov8s-worldv2` ağırlığında kafa (kod: `BNContrastiveHead`) bölge tarafında L2 yerine toplu normalleştirme (BN) kullanır: *s*ₖⱼ = *α* BN(*e*ₖ) *ŵ*ⱼᵀ + *β*. Makalenin *α* ve *β* rolü aynı kalır.

**Grounding DINO.** Skor, sorgunun her metin belirteciyle nokta çarpımıdır ve her belirteç için odak kaybı alır (§3.5). Bir sınıf adı birkaç belirteçten oluşabilir ("traffic light" iki belirteç). Makale sınıf skorunu nasıl toplayacağınızı kuralla söylemez; bu derste bir sınıfın skoru, adının belirteçlerinin sigmoid olasılıklarının en büyüğüdür (benim seçimim; HF'nin yardımcı işlevi belirteç eşiği kullanır).

#### 3. OWL-ViT ve OWLv2: belirteç başına kutu

OWL mimarisi tek bir ViT'tir (encoder-only). Görüntü kare olarak doldurulur ve 960×960'a getirilir; yama 16×16 olduğundan 60×60 = 3600 belirteç oluşur. **Her belirteç bir kutu tahmin eder.** Kutu başlığı üç katmanlı bir MLP'dir (*m*(*z*ₖ) ∈ ℝ⁴) ve çıktıya sabit bir ön bilgi (bias) eklenir:

![Formül: \mathrm{kutu}_k = \sigma\bigl(m(z_k) + \beta_k\bigr),\qquad \beta_k = \Bigl[\,\mathrm{logit}(x_k),\ \mathrm{logit}(y_k),\ \mathrm{logit}\bigl(\tfrac{1}{60}\bigr),\ \mathrm{logit}\bigl(\tfrac{1}{60}\bigr)\Bigr],](gorsel/k2-form-04.png)

logit(*p*) = ln(*p*/(1 − *p*)). *m*(*z*ₖ) = 0 olsaydı *σ*(logit(*p*)) = *p* olduğundan kutu (*x*ₖ, *y*ₖ, 1/60, 1/60) olurdu: belirtecin ızgara konumunda ve tek yama boyutunda. Ağ yalnız bu ön bilgiden sapmayı öğrenir. HF kodunda *x*ₖ ve *y*ₖ yamanın sağ-alt köşe koordinatıdır, yani (*j* + 1)/60 (kod bunu böyle yazıyor; özgün OWL-ViT uygulamasından geldiği anlaşılıyor, bu dersin kodu aynı değeri kullanır). Kodda Bölüm 2'de bu formülle kurduğumuz kutular HF çıktısından 10⁻⁶ düzeyinde ayrılır.

İkinci bir tahmin başlığı nesnelik (objectness) skorudur: bir belirtecin bir nesneyi temsil etme olasılığı. OWLv2 bunu eğitim verimliliği için kullanır (§3.2, "instance selection"): her görüntüde yalnız nesnelik skoruna göre en yüksek yaklaşık yüzde 10 belirteç için kutu, sınıf skoru ve kayıp hesaplanır; çıkarımda bütün belirteçler kullanılır.

#### 4. OWLv2: büyük ölçekli sahte etiketle öz-eğitim (OWL-ST)

Sorun: açık sözlüklü tespit için milyarlarca kutu etiketi yok, ama milyarlarca (görüntü, alt metin) çifti var. OWLv2 (§3.1-3.2) üç adım izler:

1. **Etiketle:** OWL-ViT CLIP L/14 ile WebLI'nin yaklaşık 10 milyar görüntüsüne sahte kutu etiketi bas. Sorgular, görüntünün alt metninin 10 uzunluğa kadar bütün sözcük N-gram'larıdır (dilbilgisel ayrıştırma yok; "image", "png" gibi genel sözcükler ve yalnız durak sözcüklerden oluşan sorgular çıkarılır). Her kutu için en yüksek skorlu sorgu onun etiketi olur; skoru bir eşiğin üstündeki kutular tutulur.
2. **Eğit:** yeni modeli yalnız sahte etiketlerle eğit (öz-eğitim, self-training).
3. **İnce ayar (isteğe bağlı):** kısa süre insan etiketiyle (LVIS taban sınıfları) ince ayar yap.

Eşik seçimi önemlidir. Makalenin Şekil 3 açıklaması, eşiğe göre kalan görüntü sayısını verir: 0,1 için 5 milyar, 0,3 için 2 milyar, 0,5 için 782 milyon, 0,7 için 224 milyon. 10 milyarın yüzdesi olarak %50, %20, %7,8, %2,2. Eşik arttıkça etiket temizlenir ama kapsam hızla daralır (yanlılık-gürültü dengesi). Makale (§4.4) orta düzey 0,3 eşiğinin iyi çalıştığını, sıkı eşiklerin zayıf sonuç verdiğini bildirir; ana sonuçlar için 0,1 üstündeki bütün kutuları tutar, ama yalnız 0,3 üstünde en az bir kutusu olan görüntüleri alır. (Benim çıkarımım, makalede yok: nadir sınıflar çoğunlukla daha düşük skorlu olduğundan sıkı eşikte en çok onlar kaybolur.)

Verimlilik için üç hile (§3.2): *belirteç atma* (piksel varyansı en düşük yarı yama eğitimde atılır; çıkarımda atılmaz), *nesnelik tabanlı örnek seçimi* (yukarıda) ve *mozaik* (1×1, 2×2, 3×3, 4×4 ve 6×6 ızgaralar eşit oranda; bir eğitim örneğinde ortalama 13,2 ham görüntü). Makale eğitim FLOP'unun yaklaşık yarıya indiğini ve iş hacminin 2 kat arttığını bildirir; çıkarımda OWLv2, OWL-ViT ile aynı mimaridir. Sonuç (Tablo 1): OWL-ST B/16 yalnız makinede üretilmiş sorgularla LVIS nadir sınıflarda %29,6 mAP'ye ulaşır; denk OWL-ViT'ten 9 puan yüksek. G/14 %37,5; LVIS taban sınıflarında ince ayarla G/14 %47,2, L/14 %44,6.

#### 5. Grounding DINO makalesi (arXiv 2303.05499, §3)

Grounding DINO, DINO'yu (Ders 0019) metne bağlar: görüntü omurgası (Swin) + metin omurgası (BERT) → öznitelik güçlendirici → dil güdümlü sorgu seçimi → çok kipli çözücü. Dört parça:

**(a) Öznitelik güçlendirici (§3.1).** Her katmanda görüntü için deforme öz-dikkat, metin için sade öz-dikkat uygulanır; ardından görüntüden metne ve metinden görüntüye çapraz dikkat (GLIP'ten ilhamla) iki kipi hizalar. Altı katman. `N_I`, 800×1201 girişte 20 097 görüntü belirtecidir (çok ölçekli, Bölüm 3'te ölçülür); `N_T` iki yüzün altındadır.

**(b) Dil güdümlü sorgu seçimi (§3.2, Eş. 1).** `X_I ∈ ℝ^(N_I×d)` görüntü, `X_T ∈ ℝ^(N_T×d)` metin öznitelikleri (*d* = 256). Seçilecek `N_q = 900` sorgunun indisleri:

![Formül: I_{N_q} = \mathrm{Top}_{N_q}\!\bigl(\mathrm{Max}^{(-1)}(X_I X_T^{\top})\bigr).](gorsel/k2-form-05.png)

Adımlar. (1) `S = X_I X_T^T`, `S_ab = x_a·t_b` (`N_I×N_T` nokta çarpımı). (2) Max⁽⁻¹⁾: son eksende (metin ekseni) en büyük: `m_a = max_b S_ab`. Yani bir görüntü belirteci, *herhangi bir* metin belirteciyle iyi eşleşirse yüksek puan alır. (3) *m* vektörünün en büyük `N_q` elemanının indisleri. Anlamı: çok sınıflı bir istemde "veya" mantığı. Maliyet `N_I N_T d` çarpma-toplamdır: 20 097×195×256 ≈ 1,0 G; omurgaya göre ihmal edilebilir. Seçilen belirteçlerin kutuları sorguların *konum* kısmını başlatır (dinamik çapa kutuları); *içerik* kısmı öğrenilen sabit vektörlerdir (§3.2, "mixed query selection"). Seçimin ölçütü metindir: aynı görüntüde farklı sözlük farklı 900 sorgu seçer.

![Dil güdümlü sorgu seçimi: görüntü belirteçleri ile metin belirteçlerinin nokta çarpımı, metin ekseninde en büyük, ilk iki](gorsel/k2-sek-02.png)

*Şekil 2. Eş. (1) küçük örnekte. Her satırın en büyük nokta çarpımı yazıldı (Max⁽⁻¹⁾); en büyük iki değer (3 ve 2) *x*₃ ve *x*₅'i seçer. *x*₁, *x*₂, *x*₄ hepsi 1 aldı ve elenir. Gerçek modelde 20 097 satır, 195 sütun, 900 seçim.*

**(c) Çok kipli çözücü (§3.3).** Her çözücü katmanında sorgu şu sırayla işlenir: öz-dikkat, görüntü çapraz dikkati (deforme), **metin çapraz dikkati** (DINO çözücüsünde yok), FFN. Altı katman.

**(d) Alt cümle düzeyi metin istemi (§3.4).** Birçok sınıf adı tek istemde birleştirilirse ("cat . baseball glove . dog .") sözcük düzeyi dikkat ilgisiz adları birbirine bağlar. Çözüm: ayraçlar (nokta ve özel belirteçler) arasındaki her bloğu ayrı bir "alt cümle" sayıp, bloklar arasındaki dikkati bir maskeyle kapatmak. Maske `A ∈ {0, 1}^(N_T×N_T)`:

![Formül: A_{ab} = 1 \iff \mathrm{blok}(a) = \mathrm{blok}(b)\ \ \text{ya da}\ \ a = b,](gorsel/k2-form-06.png)

ve [CLS] ile son [SEP] yalnız kendine bakar. Konum kimlikleri de blok içinde sıfırdan başlar; böylece sınıf adlarının sırası önemsizleşir. Bakılan çift sayısı bloklar için Σₛ ℓₛ² (ℓₛ: ayraç dahil blok uzunluğu) artı 2'dir. Küçük örnek: 2² + 3² + 2² + 2 = 19, tam dikkatte 9² = 81.

![Alt cümle dikkat maskesi: üç sınıf adı için blok köşegen](gorsel/k2-sek-03.png)

*Şekil 3. "cat . traffic light . dog ." için alt cümle maskesi. Üç sınıf adı birbirini görmez; her blok kendi ayracıyla birlikte bakışır. Matris, HF'nin `generate_masks_with_special_tokens_and_transfer_map` işleviyle aynıdır (Bölüm 1 çıktısı).*

**(e) Kayıp (§3.5, §4.1).** Kutu için L1 ve GIoU; sınıflandırma için sorgunun her metin belirtecine nokta çarpımı ve her logitte odak kaybı (Ders 0016). Eşleme maliyeti ve kayıp ağırlıkları: maliyette sınıflandırma, L1, GIoU için 2,0; 5,0; 2,0; nihai kayıpta 1,0; 5,0; 2,0. Her çözücü katmanından sonra ve kodlayıcı çıktısında yardımcı kayıp (DETR'deki gibi).

**Makale sayıları.** Grounding DINO-T (Swin-T), O365 + GoldG ile COCO sıfır atış 48,1 AP (Tablo 2); LVIS minival 25,6 AP, nadir sınıf 14,4 (Tablo 3); Cap4M ile 27,4 ve 18,1. Katkılar (§4.5, Tablo 7, LVIS): dil güdümlü sorgu seçimi +3,0 AP, metin çapraz dikkati +1,8, alt cümle istemi +0,5. Maksimum metin belirteci 256 (§4.1).

#### 6. YOLO-World (arXiv 2401.17270, §3)

YOLOv8 omurgası + PAN + metin kodlayıcı (CLIP) + RepVL-PAN (yeniden parametrelendirilebilir görü-dil PAN). Dört parça:

**(a) Karşıtlık başlığı (Eş. 1).** Bölüm 2'de yazıldı. Eğitimde her mozaik örnek (4 görüntü) için bir *çevrimiçi sözlük* kurulur: örnekteki bütün pozitif adlar artı veri kümesinden rastgele negatif adlar, en çok *M* = 80 ad.

**(b) Metin yönlendirmeli CSPLayer, Eş. (2).** *l* ∈ {3, 4, 5} ölçeği için görüntü öznitelikleri *X*ₗ ∈ ℝᴴˣᵂˣᴰ:

![Formül: X_l' = X_l \cdot \delta\Bigl(\max_{j\in\{1..C\}} \bigl(X_l W_j^{\top}\bigr)\Bigr)^{\top}.](gorsel/k2-form-07.png)

Her konumda bütün sözcüklere bakılıp en büyük benzerlik alınır, sigmoidden geçer, öznitelik bu kapıyla çarpılır: sözlükteki herhangi bir sözcüğe benzeyen konumlar güçlenir. Kod (`MaxSigmoidAttnBlock`) metne önce bir doğrusal katman uygular; bu katman sözlük sabit olduğunda bir kez hesaplanır.

**(c) Görüntü havuzlama dikkati, Eş. (3).** Çok ölçekli özniteliklere en büyük havuzlama ile 3×3 bölgeler alınır, toplam 27 yama belirteci *X̃* ∈ ℝ²⁷ˣᴰ; metin gömmeleri *W*′ = *W* + MultiHead\text{-}Attention(*W*, *X̃*, *X̃*) ile görüntüye duyarlı olur. (Bu derste kullanılan `worldv2` yapılandırmasında bu blok bulunmaz; yalnız C2fAttn vardır.)

**(d) Kayıp.** Bölge-metin karşıtlık kaybı `L_con`: öngörü ile atanan sözcük arasında çapraz entropi (görev hizalı atama); toplam `L(I) = L_con + λ_I(L_iou + L_dfl)`. `λ_I = 1` tespit ve temellendirme verisinde, 0 görüntü-metin verisinde (kutuları gürültülü). Görüntü-metin verisi için sahte etiket: N-gram ile ad öbeği, GLIP ile sahte kutu, CLIP ile süzme, NMS; CC3M'den 246 bin görüntü ve 821 bin sahte etiket (§3.4).

**(e) Çevrimdışı sözlük ve yeniden parametrelendirme (§3.2, §3.3).** Çıkarımda kullanıcı sözcüklerini bir kez kodlar (*prompt-then-detect*) ve "çevrimdışı sözlük gömmeleri evrişim ya da doğrusal katman ağırlıklarına yeniden parametrelendirilir". Bunu kendimiz türetelim (BN'li kafa için). Kafa girdisi *z* ∈ ℝᶜ (kafadaki son 1×1 evrişimin girdisi), evrişim *e* = *Wz* + *b*, BN `u = g⊙(e − μ) + β_BN`, *g* = *γ*/√(*σ*² + *ε*) (eşit çıkarım, sabit istatistik):

![Formül: s_j = \alpha\,\hat w_j^{\top} u + \beta = \underbrace{\alpha\,\bigl(\hat w_j\odot g\bigr)^{\top} W}_{a_j^{\top}}\ z + \underbrace{\alpha\,\hat w_j^{\top}\bigl(g\odot(b-\mu)+\beta_{\mathrm{BN}}\bigr)+\beta}_{c_j}.](gorsel/k2-form-08.png)

Hepsi *z*'de doğrusal olduğundan sınıf *j* için tek bir 1×1 evrişim yeter: ağırlık *a*ⱼ ∈ ℝᶜ, sapma *c*ⱼ. *C* sözcük için `A ∈ ℝ^(C×c)`. Makaledeki L2 normlu sürümde bölge tarafı L2(*e*ₖ) çarpımsal bir skaler (1/‖*e*ₖ‖) kalır; bu durumda doğrusal parça katlanır, skaler her çapada ayrıca uygulanır. Katlamanın kazancı: çapa başına çarpma-toplama 512*c* + *C*·512'den *C*·*c*'ye iner (Bölüm 4: 106 496 yerine 10 240). Sözlük değişince yalnız *A* ve *c* yeniden hesaplanır.

**Makale sayıları (Tablo 2, LVIS minival, sıfır atış, V100, TensorRT yok).** YOLO-World-S 26,2 AP (nadir 19,1), 74,1 FPS; M 31,0 (23,8), 58,1; L 35,0 (27,1), 52,0 FPS; L + CC3M sahte etiket 35,4 (27,6). Parantezsiz değerler yeniden parametrelendirilmiş sürümdür; S için özgün sürüm 19,9 FPS'tir. Karşılaştırma satırları: Grounding DINO-T 25,6 AP (nadir 14,4), 1,5 FPS; DetCLIP-T 34,4 AP, 2,3 FPS. RepVL-PAN, YOLOv8-PAN taban çizgisine göre LVIS'te +1,1 AP (Tablo 4).

#### 7. YOLOE ve YOLOE-26: metin, görsel ve istemsiz çıkarım

**Doğrulama sınırı.** YOLOE makalesi bu kurs kaynak setinde yok; ağırlıkları indirmedik ve çalıştırmadık. Aşağıdaki bilgi yalnız kurulu Ultralytics 8.4.223 kod ve belge metninden okunmuştur; başarım sayısı vermiyoruz.

- **Metin istemi:** `YOLOE.get_text_pe(names)` metin gömmesi üretir (YOLO-World'deki çevrimdışı sözlüğün karşılığı).
- **Görsel istem:** `predict(..., visual_prompts={"bboxes": ..., "cls": ...})`; örnek görüntüdeki kutular sözcük yerine sınıf gömmesi verir (`get_visual_pe`). Sözcüğü olmayan ya da yazıyla anlatılması zor nesneler için.
- **İstemsiz çıkarım:** `-pf` ağırlıkları (`prompt-free`). Kafa `LRPCHead` (hafif bölge önerisi ve sınıflandırma): bir öneri süzgeci (`pf`) kutuların çoğunu eler, kalanlar gömülü bir sözlüğe (`vocab`, doğrusal katman) sınıflanır. Çıkarımda metin kodlayıcı yoktur.
- **Çevrimdışı sözlük:** `set_vocab(get_vocab(names), names)` modeli istem almayan ama seçilen adlarla sabitlenmiş bir kafaya çevirir (bu dersteki katlama fikrinin Ultralytics karşılığı).
- Ağırlık adları (`ultralytics/utils/downloads.py`): `yoloe-11{s,m,l}-seg`, `yoloe-26{n,s,m,l,x}-seg` ve her biri için `-pf` sürümü.

#### 8. Değerlendirme: sıfır atışlı COCO ve LVIS nadir sınıfları

**COCO sıfır atış:** model COCO görüntüsü görmeden, sözlük olarak 80 sınıf adıyla değerlendirilir. Grounding DINO makalesinin dipnotuna göre O365'in kategorileri COCO'yu "neredeyse" kapsar; sıfır atış sayıları bu yüzden tam anlamıyla bilinmeyen sınıf anlamına gelmez (Tablo 2 notu). **LVIS** (Ders 0017) 1000'den fazla sınıflı uzun kuyruklu bir veri kümesidir; APᵣ, `AP_c`, `AP_f` nadir, ortak, sık sınıf kümelerinin AP'sidir. Nadir sınıflar açık sözlüklü modelin gerçek sınavıdır, çünkü eğitimde az örnek görülmüştür. OWLv2'de nadir sınıflar "görülmemiş" sayılır: ne etiketleyici ne model nadir sınıflar için insan kutusu görmüştür (§3.1). İnsan hazırlamış etiket uzayı (LVIS adları dahil) kullanıldığında model tam açık sözlüklü sayılmaz (§3.1).

Bu derste LVIS indirilmedi; yerelde yalnız COCO val2017 alt kümesi (500 görüntü) var. Aşağıdaki ölçümler bu yüzden COCO'nun 80 sınıfıyladır ve nadir sınıf AP'si içermez. Makale sayılarını Bölüm 5'teki sayılarla karıştırma: eğitim verisi, görüntü boyutu, model boyutu ve sürüm (v1/v2) aynı değildir.

### Elle örnek

Kodun 1. bölümü aynı sayıları üretir. Üç bölge gömmesi *e*₁ = (3, 4), *e*₂ = (12, 5), *e*₃ = (−4, 3) ve üç sözcük gömmesi *w*₁ = (4, 3) ("köpek"), *w*₂ = (0, 5) ("kedi"), *w*₃ = (−3, −4) ("bisiklet"). Gerçek gömmeler 512 boyutludur; iki boyutta her adım elle izlenir.

#### Adım 1: normlar

‖*e*‖ = (5, 13, 5) (√(9 + 16) = 5, √(144 + 25) = 13, √(16 + 9) = 5); ‖*w*‖ = (5, 5, 5).

#### Adım 2: kosinüs matrisi

Nokta çarpımları: *e*₁·*w*₁ = 12 + 12 = 24, *e*₁·*w*₂ = 20, *e*₁·*w*₃ = −9 − 16 = −25; *e*₂·*w*₁ = 48 + 15 = 63, *e*₂·*w*₂ = 25, *e*₂·*w*₃ = −36 − 20 = −56; *e*₃·*w*₁ = −16 + 9 = −7, *e*₃·*w*₂ = 15, *e*₃·*w*₃ = 12 − 12 = 0. Normlara bölünce (5·5 = 25 ve 13·5 = 65):

![Formül: \cos = \begin{pmatrix} 0{,}96 & 0{,}8 & -1\\ 0{,}9692 & 0{,}3846 & -0{,}8615\\ -0{,}28 & 0{,}6 & 0 \end{pmatrix}.](gorsel/k2-form-09.png)

Bölge 1 "köpek" yönünde, bölge 2 de; bölge 3 hiçbir sözcüğe iyi uymaz (en yükseği "kedi" ile 0,6).

#### Adım 3: OWL tarzı skor (kayma *b* = −0,7, ölçek *τ* = 10)

*s* = (cos+*b*) *τ*: `[2,6 1 −17; 2,6923 −3,1538 −15,6154; −9,8 −1 −7]`. Sigmoid: *σ*(2,6) = 0,9309, *σ*(1) = 0,7311, *σ*(2,6923) = 0,9366, *σ*(−3,1538) = 0,0409, *σ*(−1) = 0,2689, *σ*(−7) = 0,0009, *σ*(−9,8) = 0,0001; −15 ve altı 0 yuvarlanır. Bölge 3'ün en yüksek skoru 0,2689 (kedi): 0,5 eşiğinde hiçbiri.

#### Adım 4: YOLO-World Eş. (1) (*α* = 10, *β* = −8)

*s* = 10 cos−8: `[1,6 0 −18; 1,6923 −4,1538 −16,6154; −10,8 −2 −8]`. Sigmoid: 0,832; 0,5; 0 / 0,8445; 0,0155; 0 / 0; 0,1192; 0,0003. Bölge 3 yine eşik altında.

#### Adım 5: aynı kosinüs, softmax (karşılaştırma)

10 cos üzerinden satır başına softmax. Bölge 3: `e^(−2,8) = 0,0608`, *e*⁶ = 403,43, *e*⁰ = 1; toplam 404,49; olasılıklar 0,0002; 0,9974; 0,0025. Bölge 3, hiçbir sözcüğe uymadığı hâlde "kedi" için 0,9974 alır. Sigmoidle 0,2689 ve 0,1192 çıkmıştı. Açık sözlükte yanlış pozitifin kaynağı budur: softmax "hiçbiri" diyemez.

#### Adım 6: Eş. (1), `N_I = 5`, `N_T = 3`, `N_q = 2`

`X_I = [1 0; 0 1; 2 1; −1 2; 1 −1]`, `X_T = [1 1; −1 0; 0 −2]`. `S = X_I X_T^T` satırları: (1, −1, 0), (1, 0, −2), (3, −2, −2), (1, 1, −4), (0, −1, 2). Max⁽⁻¹⁾ = (1, 1, 3, 1, 2). En büyük iki değer 3 ve 2: *I*₂ = {3, 5}. (Şekil 2.)

#### Adım 7: alt cümle maskesi

"cat . traffic light . dog ." belirteçleri (BERT): [CLS], cat, ., traffic, light, ., dog, ., [SEP]; `N_T = 9`. Bloklar: {[CLS]}, {cat, .} (uzunluk 2), {traffic, light, .} (3), {dog, .} (2), {[SEP]}. Bakılan çift: 2² + 3² + 2² + 1 + 1 = 19 ([CLS] ve [SEP] yalnız kendine); tam dikkatte 9² = 81. HF konum kimlikleri: (0, 0, 1, 0, 1, 2, 0, 1, 0): her blokta sıfırdan sayar.

#### Adım 8: sözlüğü evrişime katlamak

*c* = 2 kanallı girdi *z* = (1, 2); son 1×1 evrişim `W=[1 2; 3 −1]`, *b* = (0,5, − 0,5); BN: *γ* = (4, 3), *σ*² + *ε* = (4, 9) yani *g* = *γ*/√(*σ*² + *ε*) = (2, 1), *μ* = (1, 2), `β_BN = (0,5, −1)`; tek sözcük *ŵ* = (0,6, 0,8), *α* = 2, *β* = −1.

Doğrudan: *e* = *Wz* + *b* = (1 + 4 + 0,5, 3 − 2 − 0,5) = (5,5; 0,5). `u = g⊙(e − μ) + β_BN = (2·4,5 + 0,5; 1·(−1,5) − 1) = (9,5; −2,5)`. *s* = 2 (0,6·9,5 + 0,8·(−2,5)) − 1 = 2·3,7 − 1 = 6,4.

Katlanmış: *ŵ*⊙*g* = (1,2; 0,8); *a*ᵀ = *α* (*ŵ*⊙*g*)ᵀ*W* = 2 (1,2·1 + 0,8·3; 1,2·2 + 0,8·(−1)) = (7,2; 3,2). `g⊙(b − μ) + β_BN = (2·(−0,5) + 0,5; −2,5 − 1) = (−0,5; −3,5)`; *c* = 2 (0,6·(−0,5) + 0,8·(−3,5)) − 1 = 2·(−3,1) − 1 = −7,2. *s* = 7,2·1 + 3,2·2 − 7,2 = 6,4. Aynı sonuç.

```
1. Elle örnek: bölge-metin logitleri, Eş. (1) sorgu seçimi, alt cümle maskesi
====================================================================================================
bölge normları [ 5. 13.  5.]  metin normları [5. 5. 5.]
kosinüs matrisi (satır: bölge, sütun: metin) =
 [[ 0.96    0.8    -1.    ]
 [ 0.9692  0.3846 -0.8615]
 [-0.28    0.6    -0.    ]]
OWL tarzı: logit = (cos + -0.7) * 10 =
 [[  2.6      1.     -17.    ]
 [  2.6923  -3.1538 -15.6154]
 [ -9.8     -1.      -7.    ]]
sigmoid =
 [[0.9309 0.7311 0.    ]
 [0.9366 0.0409 0.    ]
 [0.0001 0.2689 0.0009]]
YOLO-World Eş. (1): s = 10 * cos + (-8) =
 [[  1.6      0.     -18.    ]
 [  1.6923  -4.1538 -16.6154]
 [-10.8     -2.      -8.    ]]
sigmoid =
 [[0.832  0.5    0.    ]
 [0.8445 0.0155 0.    ]
 [0.     0.1192 0.0003]]
karşılaştırma: aynı cos*10 ile softmax (satır toplamı 1, 'hiçbiri' seçeneği yok) =
 [[0.832  0.168  0.    ]
 [0.9971 0.0029 0.    ]
 [0.0002 0.9974 0.0025]]
Eş. (1): X_I X_T^T =
 [[ 1. -1.  0.]
 [ 1.  0. -2.]
 [ 3. -2. -2.]
 [ 1.  1. -4.]
 [ 0. -1.  2.]]
Max(-1) = [1. 1. 3. 1. 2.]  Top_2 indisleri (1 tabanlı) = [3 5]
torch.topk ile aynı mı: True

alt cümle maskesi: 'cat . traffic light . dog .' -> belirteçler ['[CLS]', 'cat', '.', 'traffic', 'light', '.', 'dog', '.', '[SEP]']
[[1 0 0 0 0 0 0 0 0]
 [0 1 1 0 0 0 0 0 0]
 [0 1 1 0 0 0 0 0 0]
 [0 0 0 1 1 1 0 0 0]
 [0 0 0 1 1 1 0 0 0]
 [0 0 0 1 1 1 0 0 0]
 [0 0 0 0 0 0 1 1 0]
 [0 0 0 0 0 0 1 1 0]
 [0 0 0 0 0 0 0 0 1]]
kendi maskem HF işleviyle aynı: True  konum kimlikleri (HF): [0, 0, 1, 0, 1, 2, 0, 1, 0]
kısıtsız dikkatte bakılan çift 81  maskeli: 19
```

Yukarıdaki çıktıda bölge normları, kosinüs matrisi, iki sigmoid matrisi, softmax, Eş. (1) örneği ve maske görünür; aşağıdaki çıktı Adım 8'i doğrular.

```
yeniden parametrelendirme oyuncağı: z = [1. 2.]  e = Wz + b = [5.5 0.5]  g = γ/√(σ²+ε) = [2. 1.]
BN(e) = g(e - μ) + β = [ 9.5 -2.5]  s (doğrudan) = [6.4]
katlanmış A = α·w·diag(g)·W = [[7.2 3.2]]  c = α·w·(g(b - μ) + β) + β_başlık = [-7.2]  s (katlanmış) = [6.4]
```

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0023_acik_sozluk_tespit.py`. Çalıştırma (zorunlu GPU sarmalayıcısıyla):

```
asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0023_acik_sozluk_tespit.py
```

Süre yaklaşık 6 dakika (tek GPU süreci; kilit başka işte ise bekler). Tepe GPU belleği 3,66 GB. Tohum sabit. Ortam: torch 2.15.0+cu132, transformers 5.24.1, ultralytics 8.4.223. Ağırlıklar: `IDEA-Research/grounding-dino-tiny` (172,3 M parametre), `google/owlv2-base-patch16-ensemble` (155,0 M), `yolov8s-worldv2.pt` (12,76 M, CLIP metin kulesi hariç) ve `openai/clip-vit-base-patch32` (ilk çalıştırmada indirilir). Veri: COCO val2017'nin yerel 500 görüntüsü (`asama-5/veri/coco`; Ders 0014, 0021 ile aynı alt küme) ve `asama-4/veri/opencv`.

**Önceki dersin kodu.** Ders 0014 modülü içe aktarılır (`importlib`): `coco_degerlendir` (mAP), `pycoco` (pycocotools sarmalayıcısı), `letterbox`, `adaylar`, `geri_olcekle`, `coco_bbox_iou`, `xyxy_xywh`, `cxcywh_xyxy`. Yeniden yazılmadı.

**YOLO-World metin kodlayıcısı hakkında.** Ultralytics'in `set_classes` işlevi, GitHub'dan kurulan ayrı bir `clip` paketini ister. Kaynağı bu kursun dışında bir paketi kurmadık. Aynı ViT-B/32 CLIP metin kulesini Hugging Face'ten yükleyip birim normlu 512 boyutlu gömmeleri kendimiz kodlayarak `txt_feats` alanına koyduk (`clip_metin`, `yw_sozluk`). İki yolun gömmelerini sayısal olarak karşılaştırmadık; elimizdeki dolaylı kanıt, modelin COCO'da anlamlı mAP vermesidir (Bölüm 5).

**İşlevler.**

- `blok_maskesi`: alt cümle maskesi, HF işleviyle karşılaştırılır.
- `owl_sinif_basligi`, `owl_kutu_basligi`: OWLv2 başlıkları sıfırdan; HF çıktısıyla karşılaştırılır.
- `gd_siniflar`: sınıf adı → belirteç konumları. Sınıf skoru = adının belirteçleri üzerinde en büyük sigmoid.
- `clip_metin`, `yw_sozluk` ve Bölüm 4'teki katlama döngüsü: çevrimdışı sözlük ve yeniden parametrelendirme.
- `sec_ve_donustur`: sınıf bazlı NMS (ya da yok) ve görüntü başına en çok 100 tespit; COCO biçimine çevirir.
- `eslesme_bayraklari`, `pr_f1`: eşik taraması. Açgözlü eşleme skor sırasıyla yürüdüğünden, eşik üstü tespitlerin eşlemesi tüm eşlemenin önekidir; tek eşlemeyle bütün eşikler okunur.

Alt cümle maskesi (Bölüm 1 ve 3):

```
def blok_maskesi(ids):
    """Alt cümle dikkat maskesi: iki belirteç yalnız aynı ayraç bloğundaysa birbirine bakar (kendine her zaman).
    Blok = bir ayraçtan sonraki belirteçler ve onları kapatan ayraç. [CLS] ve son [SEP] tek başına kalır."""
    n = len(ids)
    blok = np.zeros(n, int)
    b = 0
    for i, t in enumerate(ids):
        blok[i] = b
        if t in OZEL:
            b += 1
    m = blok[:, None] == blok[None, :]
    m[0, :] = False; m[:, 0] = False; m[n - 1, :] = False; m[:, n - 1] = False
    m |= np.eye(n, dtype=bool)
    return m
```

OWLv2'nin sınıf ve kutu başlıkları (Bölüm 2):

```
def owl_sinif_basligi(m, ozn, q):
    """Sıfırdan: logit = (cos(Wx, q) + kayma(x)) * (elu(ölçek(x)) + 1)."""
    h = m.class_head
    c = h.dense0(ozn)
    c = c / (torch.linalg.norm(c, dim=-1, keepdim=True) + 1e-6)
    q = q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-6)
    cos = c @ q.T
    kayma = h.logit_shift(ozn)
    olcek = F.elu(h.logit_scale(ozn)) + 1
    return (cos + kayma) * olcek, kayma, olcek

def owl_kutu_basligi(m, ozn, ng=60):
    """Sıfırdan: kutu = sigmoid(MLP(x) + b), b: ızgara koordinatının ve yama boyutunun ters sigmoidi.
    HF kodunda koordinat (j + 1) / ng: yamanın sağ-alt köşesi (özgün OWL-ViT uygulamasından devralınmış)."""
    d = m.box_head(ozn)
    eps = 1e-4
    ax = (torch.arange(ng, device=ozn.device) + 1.0) / ng
    cy, cx = torch.meshgrid(ax, ax, indexing="ij")
    merkez = torch.stack([cx, cy], -1).reshape(-1, 2).clamp(0, 1)
    boyut = torch.full_like(merkez, 1.0 / ng)
    inv = lambda x: torch.log(x + eps) - torch.log1p(-x + eps)
    bias = torch.cat([inv(merkez), inv(boyut)], -1)
    return torch.sigmoid(d + bias)
```

Sınıf adlarından belirteç konumlarına (Grounding DINO):

```
def gd_siniflar(ids, n):
    """Belirteç konumlarını sınıfa böl: ayraçlar arasındaki her blok bir sınıf adı."""
    bloklar, cur = [], []
    for i, t in enumerate(ids):
        if t in OZEL:
            if cur:
                bloklar.append(cur)
            cur = []
        else:
            cur.append(i)
    assert len(bloklar) == n, (len(bloklar), n)
    return bloklar
```

Sözlüğü evrişime katlamak (Bölüm 4; `cv3[i][-1]` kafadaki son 1×1 evrişim, `cv4[i].norm` BN):

```
son, bn, h = bas.cv3[i][-1], bas.cv4[i].norm, bas.cv4[i]
g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
W = son.weight[:, :, 0, 0]                                   # (512, c3)
A = h.logit_scale.exp() * (feats[0] @ (g[:, None] * W))     # (C, c3)
c = h.logit_scale.exp() * (feats[0] @ (g * (son.bias - bn.running_mean) + bn.bias)) + h.bias
yeni = F.conv2d(girdi[i], A[:, :, None, None], c)
```

Gerçek çıktı (bu makinede çalıştırıldı; Python'un ondalık noktası çıktıda olduğu gibi bırakıldı). Bölüm 2: OWLv2. Kendi sınıf ve kutu başlığımız HF çıktısıyla 10⁻⁶ düzeyinde aynı.

```
OWLv2 base/16: parametre 155.0 M; görüntü kulesi 88.4 M; metin kulesi 63.1 M; sınıf başlığı 0.40 M; kutu başlığı 1.18 M
görüntü 640x426 -> kare doldurma -> (960, 960); yama 16x16 -> 60x60 = 3600 belirteç = 3600 kutu
logit  (3600 x 80): kendi - HF en büyük mutlak fark 7.63e-06  (logit aralığı -40.8 .. 0.9)
kutu   (3600 x 4)  : kendi - HF en büyük mutlak fark 1.01e-06
kayma(x): ortalama -0.544, std 0.191; ölçek(x) = elu + 1: ortalama 26.922, std 5.815, en küçük 15.017 (her belirteç kendi kayma ve ölçeğini öğrenir)
sigmoid skor: 80 sınıf için en büyük 0.706; skor > 0,1 olan (belirteç, sınıf) çifti 42 / 288000
nesnelik (objectness) skoru: ortalama 0.008; > 0,5 olan belirteç 2 / 3600
```

Bölüm 3: Grounding DINO. Eş. (1) ile seçtiğimiz 900 belirtecin kutuları modelin seçtiğiyle aynı. 80 sınıflı istemde alt cümle maskesi 195² = 38 025 çiftten yalnız 501'ine izin verir. 160 sınıflı istem (360 belirteç) HF sürümünde hata verir.

```
Grounding DINO tiny: parametre 172.3 M; sorgu sayısı N_q = 900; en çok metin belirteci 256; kodlayıcı 6 kat, çözücü 6 kat; d = 256
80 sınıf bir istemde: 195 belirteç (sınır 256); sınıf başına ortalama 2.41 belirteç
256 sınırına göre tek istemde en çok yaklaşık 105 sınıf sığar
alt cümle maskesi, 80 sınıflı istem: bakılan çift 501 / 38025 (yüzde 1.3); HF işleviyle aynı: True
160 sınıflı istem: 360 belirteç; model RuntimeError verdi: The size of tensor a (360) must match the size of tensor b (256) at non-singleton dimensio; 256. belirtece kadar tam sığan sınıf 111 / 160
```

Bölüm 4: YOLO-World. Katlanmış 1×1 evrişim, modelin kendi karşıtlık başlığından 3·10⁻⁵ içinde aynı sonucu verir (logit aralığı −53 ile 2,4 arası). Çapa başına çarpma-toplama 106 496'dan 10 240'a düşer.

```
YOLOv8s-worldv2: parametre 12.76 M (CLIP metin kulesi hariç); ultralytics 8.4.223; kafa WorldDetect, karşıtlık başlığı BNContrastiveHead
öğrenilmiş α = exp(logit_scale) ve β = bias, her ölçek için: [(1.7862, -11.9531), (1.7499, -10.4062), (1.8958, -8.8672)]
CLIP metin kodlayıcı: 80 ad -> (1, 80, 512) gömme, 9.0 ms (bir kez; kare başına değil). Satır normları 1.0000..1.0000
çıktı (1, 84, 8400) = 4 kutu (DFL öncesi çözülmüş) + 80 sınıf x 8400 çapa
ölçek P3: cv3 son 1x1 evrişim (512, 128) + BN + metin (80x512) -> tek 1x1 evrişim (80, 128); en büyük mutlak fark 2.29e-05 (logit aralığı -41.3..0.8)
ölçek P4: cv3 son 1x1 evrişim (512, 128) + BN + metin (80x512) -> tek 1x1 evrişim (80, 128); en büyük mutlak fark 3.05e-05 (logit aralığı -53.2..2.3)
ölçek P5: cv3 son 1x1 evrişim (512, 128) + BN + metin (80x512) -> tek 1x1 evrişim (80, 128); en büyük mutlak fark 3.05e-05 (logit aralığı -53.4..2.4)
karşıtlık yolu parametresi (bir ölçek): önce 109058 (son 1x1 evrişim + BN + α, β + 80x512 gömme), sonra 10320; çapa başına çarpma-toplama: önce 106496, sonra 10240
sözlük değişince yeniden hesaplanacak olan: A = α·W̃·diag(g)·W matrisi, (80, 128); ağın geri kalanı aynı kalır
```

Bölüm 5: aynı 80 sınıf listesi, 500 görüntü, üç model. Ders 0014 değerlendiricisi ile pycocotools 12 istatistikte birebir aynı (fark 0). Tespit sayısı 50 000 = 500 görüntü × 100 sınır; YOLO-World'ün 44 811'i, bazı görüntülerde 100'den az aday kalmasındandır. Kapalı küme başvurusu: COCO'da eğitilmiş YOLO11n, aynı alt kümede 0,4287 (Ders 0014).

```
Ders 0014 değerlendiricisi (coco_degerlendir) ile, 500 görüntü; kapalı küme başvurusu: Ders 0014 YOLO11n (COCO'da eğitilmiş) mAP 0.4287
model                  mAP    AP50    AP75     APs     APm     APl   AR100   tespit
Grounding DINO-T    0.5086  0.6585  0.5536  0.3674  0.5691  0.6624  0.7162    50000
OWLv2 B/16          0.4846  0.6887  0.5290  0.3483  0.5453  0.6310  0.6635    50000
YOLO-World-S v2     0.4172  0.5679  0.4504  0.2390  0.4825  0.5363  0.6230    44811
pycocotools çapraz kontrol: 3 model x 12 istatistiğin en büyük mutlak farkı 0.0e+00
```

Gecikme: fp32, toplu iş 1, ön işleme ve son işleme hariç, GPU olaylarıyla 30 kare ortancası (Grounding DINO'da 20 kare). YOLO-World ölçümü sözlüğü çevrimdışı alır (CLIP kulesi döngüde değil) ama katlanmamış kafayla çalışır; katlamanın ek kazancını ölçmedik. OWLv2'de metin gömmeleri önbellekte. Grounding DINO'da BERT her çalışmada işler. GPU makinede başka işlerle paylaşılıyorsa ms değerleri yüzde birkaç oynar.

```
model                               ms/kare  kare/sn  tepe bellek GB
YOLO-World-S v2 (sözlük çevrimdışı)     11.9     84.0            1.52
OWLv2 B/16 (metin önbellekte)          87.7     11.4            2.20
Grounding DINO-T, 80 sınıf (1 istem)    155.6      6.4            3.84
Grounding DINO-T, 20 sınıf (1 istem)    138.7      7.2            3.66
Grounding DINO 80 sınıfı 4 x 20 isteme bölünce kare başına 554.8 ms; OWLv2 metin kodlama (80 ad, bir kez) 10.4 ms
```

![Üç modelin COCO mAP'i ve kare başına gecikmesi](gorsel/k2-sek-04.png)

*Şekil 4. Sol: mAP ve gecikme (log ekseni). Sağ: AP50 (açık, geniş çubuk) ve mAP (koyu, dar çubuk). Sıkı birleşme en iyi mAP'i verir ve 13 kat yavaştır (YOLO-World-S ile 155,6 / 11,9 ms). OWLv2 AP50'de en iyisidir (0,6887) ama mAP'te Grounding DINO'nun gerisindedir: AP75 0,5290 ile 0,5536; kutular daha az sıkı oturur.*

**Okuma.** (i) Grounding DINO-T 0,5086, OWLv2 0,4846, YOLO-World-S 0,4172. Makale Grounding DINO-T için COCO sıfır atış 48,1 AP bildirir (Tablo 2); bizim 500 görüntülük alt kümemizde, görüntü başına 100 tespit ve belirteç-üzeri-en-büyük skor kuralıyla 50,9 çıktı. Sayılar yakın ama aynı protokol değil. (ii) COCO'da eğitilmiş YOLO11n (0,4287) ile kıyas: iki büyük model hiç COCO kutusu görmeden onu geçer; YOLO-World-S geçemez (0,4172). (iii) Küçük nesnelerde fark büyür: AP\_*s* 0,3674; 0,3483; 0,2390. Olası neden giriş çözünürlüğü ve belirteç sayısı (800×1201, 960×960 ve 640×640) olabilir; bunu ayrıca ölçmedik. (iv) Gecikme: YOLO-World-S yaklaşık 12 ms (84 kare/sn), OWLv2 yaklaşık 88 ms, Grounding DINO-T yaklaşık 156 ms. Grounding DINO'da 80 yerine 20 sınıf yalnız 139 ms'ye iner: maliyetin çoğu sınıf sayısından değil, görüntü yolundan gelir.

Bölüm 6: istem etkisi. Üç ayrı soru: şablon, eş anlamlı ve sözlük büyüklüğü.

```
istem kümesi            OWLv2 mAP  YOLO-World mAP
ad                         0.4846          0.4172
şablon                     0.4904          0.3537
eş anlamlı                 0.4842          0.4133
ad + 111 ek ad             0.4846          0.3691

eş anlamlı değişiminin sınıf AP'sine etkisi (AP50:95; önce -> sonra)
sınıf         yeni ad                    OWLv2        YOLO-World
tv            television        0.654-> 0.625    0.642-> 0.562
couch         sofa              0.547-> 0.594    0.545-> 0.546
dining table  table             0.238-> 0.206    0.316-> 0.209
potted plant  houseplant        0.317-> 0.322    0.280-> 0.239
cell phone    mobile phone      0.471-> 0.483    0.470-> 0.404
sports ball   ball              0.394-> 0.361    0.413-> 0.425
hair drier    hair dryer          nan->   nan      nan->   nan
remote        remote control    0.393-> 0.398    0.139-> 0.103
```

![İstem kümesinin mAP'e etkisi](gorsel/k2-sek-05.png)

*Şekil 5. İstem kümesine göre COCO mAP. "a photo of a" şablonu OWLv2'de +0,006, YOLO-World'de −0,064. 111 ek ad OWLv2'yi hiç değiştirmez (COCO sütunları bağımsız sigmoid; yalnız o sütunlar okundu) ve YOLO-World'ü −0,048 düşürür.*

**Okuma.** (i) Şablon CLIP'te yardım eder (Ders 0022), ama YOLO-World'ün eğitimi tek sözcüklü adlarla yapıldığından şablon orada zarar verir: 0,4172 → 0,3537. İstem tarzını modelin eğitim dağılımına uydur. (ii) Eş anlamlı değişimi tek yönlü kazanç değildir: OWLv2'de "couch → sofa" +0,047 AP, "tv → television" −0,029, "dining table → table" −0,032; YOLO-World'de "tv → television" −0,080, "dining table → table" −0,107, "remote → remote control" −0,036. Sınıf başına GT sayısı küçüktür (500 görüntü); tek sınıftaki oynama gürültü olabilir. (iii) OWLv2'nin ek adlardan etkilenmemesi tasarım gereğidir (her sütun bağımsız sigmoid; Bölüm 2). Gerçek uygulamada ek adlar da kutu üretir ve yanlış pozitif olur; bu ölçümde yalnız COCO sütunlarını okuduk, o yüzden fark sıfır çıktı. YOLO-World'de ise sözlük boyuna girer (max-sigmoid kapısı), bu yüzden sözlüğü büyütmek COCO sütunlarını da etkiler. (iv) "hair drier" alt kümede GT'siz (nan); 500 görüntülük örneklem için normal.

NMS ve istem başına sınıf sayısı:

```
NMS gerekli mi (500 görüntü, tespit/görüntü sınırı 100)
OWLv2 B/16         NMS ile 0.4846   NMS'siz 0.4928
YOLO-World-S v2    NMS ile 0.4172   NMS'siz 0.1395
Grounding DINO-T   NMS'siz 0.5086 (DETR ailesi: kümeyle eşleşme, NMS uygulanmadı; Ders 0018)

Grounding DINO'da istem başına sınıf sayısı (ilk 50 görüntü)
1 x 80 sınıf (tek istem): mAP 0.5675;  4 x 20 sınıf (dört istem, 4 kat kare maliyeti): mAP 0.5640
```

**Okuma.** YOLO-World'de NMS'siz mAP 0,4172'den 0,1395'e çöker: yoğun başlıkta aynı nesnenin onlarca komşu çapası yüksek skor alır ve görüntü başına 100 sınırını doldurur. OWLv2'de NMS'siz mAP biraz yüksektir (0,4928, +0,008). Açıklama (doğrulamadık): OWL-ViT'in DETR tarzı eşleme kaybıyla eğitilmesi (OWLv2 §3.2 aynı kayıpları kullandığını söyler) yinelenen kutuları zaten azaltmış olabilir; kalabalıkta NMS komşu gerçek nesneleri de siler. Grounding DINO'ya NMS uygulanmadı (Ders 0018, 0019). İstem başına sınıf sayısı: tek istemde 80 sınıf (0,5675) ile dört istemde 20'şer sınıf (0,5640) arasında fark yok (ilk 50 görüntü; fark gürültü içinde), ama ikincisi 4 kat pahalı (554,8 ms). Alt cümle maskesi sınıfları birbirinden yalıttığı için sınıfları bölmek doğruluk kazandırmaz; yalnız 256 belirteç sınırı yüzünden bölmek gerekir.

Bölüm 7: eşik kalibrasyonu.

```
eşik                    Grounding DINO-T                        OWLv2 B/16                   YOLO-World-S v2
                     P / R / F1 (tespit)               P / R / F1 (tespit)               P / R / F1 (tespit)
0.05     0.076 / 0.878 / 0.140 ( 40619)   0.123 / 0.848 / 0.214 ( 24256)   0.253 / 0.725 / 0.375 ( 10032)
0.10     0.122 / 0.868 / 0.215 ( 24852)   0.225 / 0.812 / 0.353 ( 12619)   0.372 / 0.670 / 0.479 (  6307)
0.20     0.284 / 0.795 / 0.419 (  9798)   0.425 / 0.645 / 0.512 (  5323)   0.533 / 0.580 / 0.555 (  3816)
0.30     0.484 / 0.714 / 0.577 (  5165)   0.562 / 0.463 / 0.508 (  2889)   0.658 / 0.518 / 0.580 (  2759)
0.40     0.679 / 0.596 / 0.635 (  3074)   0.683 / 0.325 / 0.440 (  1667)   0.749 / 0.453 / 0.565 (  2118)
0.50     0.813 / 0.458 / 0.586 (  1975)   0.758 / 0.232 / 0.355 (  1073)   0.823 / 0.391 / 0.530 (  1664)
0.60     0.913 / 0.342 / 0.497 (  1311)   0.848 / 0.161 / 0.271 (   665)   0.884 / 0.334 / 0.485 (  1325)
Grounding DINO-T: en iyi F1 0.635, eşik 0.38 (0,02 ile 0,90 arası 45 noktalı ızgara)
OWLv2 B/16: en iyi F1 0.522, eşik 0.24 (0,02 ile 0,90 arası 45 noktalı ızgara)
YOLO-World-S v2: en iyi F1 0.582, eşik 0.32 (0,02 ile 0,90 arası 45 noktalı ızgara)
sonuç: bir model için seçilen eşik ötekine taşınmaz; skor ölçekleri farklıdır
```

![Eşiğe göre F1 ve duyarlılık-anma yolu](gorsel/k2-sek-06.png)

*Şekil 6. Sol: skor eşiğine göre F1 (IoU 0,5, sınıf bazlı). Üç eğrinin tepesi farklı eşiklerde: 0,38; 0,24; 0,32. Sağ: eşiğin izlediği duyarlılık-anma yolu; yüksek duyarlılığa varmak anmayı hızla yer.*

**Okuma.** (i) Aynı 0,3 eşiğinde Grounding DINO 5165, OWLv2 2889, YOLO-World 2759 tespit bırakır; P/R: 0,484/0,714; 0,562/0,463; 0,658/0,518. En iyi F1 eşikleri 0,38 (0,635), 0,24 (0,522) ve 0,32 (0,582). (ii) Otomatik etiketleme (Ders 0039) için asıl ders: duyarlılığı yüzde 90 civarına çıkarmak çok anma harcar. 0,6 eşiğinde Grounding DINO P 0,913, R 0,342; YOLO-World P 0,884, R 0,334; OWLv2 P 0,848, R 0,161. Yani yüzde 90 duyarlı bir otomatik etiketleyici nesnelerin yaklaşık üçte birini bulur, geri kalanı insana düşer. (iii) mAP eşiksiz bir sayıdır; uygulama bir eşik seçer. mAP 0,5086 olan model 0,5 eşiğinde anma 0,458 verir.

Bölüm 8: kendi karelerimiz, COCO'da olmayan sözcüklerle ("kiwi", "lime", "red cabbage"). Her model kendi en iyi F1 eşiğiyle çalıştı.

```
fruits.jpg (512x480), sözcükler ['kiwi', 'lemon', 'lime', 'banana', 'orange', 'red cabbage']
  Grounding DINO-T   eşik 0.38: 6 kutu; sınıf başına {'kiwi': 1, 'lemon': 1, 'lime': 1, 'banana': 0, 'orange': 2, 'red cabbage': 1}; en yüksek skor 0.708
  OWLv2 B/16         eşik 0.24: 10 kutu; sınıf başına {'kiwi': 1, 'lemon': 2, 'lime': 3, 'banana': 0, 'orange': 3, 'red cabbage': 1}; en yüksek skor 0.718
  YOLO-World-S v2    eşik 0.32: 3 kutu; sınıf başına {'kiwi': 0, 'lemon': 1, 'lime': 2, 'banana': 0, 'orange': 0, 'red cabbage': 0}; en yüksek skor 0.523

messi5.jpg (548x342), sözcükler ['soccer ball', 'player', 'goalkeeper', 'referee']
  Grounding DINO-T   eşik 0.38: 2 kutu; sınıf başına {'soccer ball': 1, 'player': 1, 'goalkeeper': 0, 'referee': 0}; en yüksek skor 0.890
  OWLv2 B/16         eşik 0.24: 2 kutu; sınıf başına {'soccer ball': 1, 'player': 1, 'goalkeeper': 0, 'referee': 0}; en yüksek skor 0.672
  YOLO-World-S v2    eşik 0.32: 1 kutu; sınıf başına {'soccer ball': 1, 'player': 0, 'goalkeeper': 0, 'referee': 0}; en yüksek skor 0.976
```

![Üç modelin kendi karelerimizdeki tespitleri](gorsel/k2-sek-07.png)

*Şekil 7. Üst sıra: fruits.jpg, sözcükler kiwi, lemon, lime, banana, orange, red cabbage. Alt sıra: messi5.jpg, sözcükler soccer ball, player, goalkeeper, referee. Grounding DINO altı kutu verir (kiwi, limon, lime, iki portakal, kırmızı lahana; muz hiçbir modelde yok); OWLv2 aynı nesneye birden çok kutu verir (10 kutu); YOLO-World-S üç kutu verir ve kiwi, portakal, lahanayı kaçırır. Grounding DINO ve OWLv2 top ve oyuncuyu bulur; YOLO-World-S yalnız topu. "goalkeeper" ve "referee" görüntüde yok ve hiçbir model onlar için kutu üretmez.*

Bu bölüm sayı değil gözlemdir: COCO dışı sözcüklerde de sıralama COCO'daki gibi görünür (Grounding DINO, OWLv2, YOLO-World-S), ama iki kare istatistik sayılmaz.

```
tepe GPU belleği (bu süreç) 3.66 GB; toplam süre 337 sn
```

### Sık yapılan hatalar

**Hata 1: Sözlüğü tek istemde 256 belirteçten fazla yazmak (Grounding DINO).** Belirti: HF sürümünde `RuntimeError: The size of tensor a (360) must match the size of tensor b (256)`. Neden: metin belirteci sınırı 256 (makale §4.1). 80 COCO adı 195 belirteç eder (adı başına 2,41); tek istemde en çok yaklaşık 105 ad sığar. 160 adın yalnız 111'i ilk 256 belirtece sığıyor. Düzeltme: adları en çok yaklaşık 100'lük gruplara böl. Ölçüm: 4×20 bölme 1×80'e göre doğruluk kazandırmaz (0,5640 ve 0,5675) ve 4 kat pahalıdır; bölmek yalnız sınır için.

**Hata 2: Skor eşiğini modeller arasında taşımak.** Belirti: aynı 0,3 eşiğinde Grounding DINO 5165, OWLv2 2889 tespit bırakır; anma 0,714 ve 0,463. Neden: skor ölçekleri farklı (ham nokta çarpımının sigmoidi; belirteç başına kayma ve ölçek; öğrenilmiş α ve β). Ölçüm: en iyi F1 eşikleri 0,38; 0,24; 0,32. Düzeltme: eşiği her model için kendi doğrulama kümende, hedef duyarlılık ya da F1 ile seç. mAP'in eşiksiz olduğunu unutma.

**Hata 3: NMS'i her modele aynı biçimde uygulamak ya da atlamak.** Belirti: YOLO-World'de NMS'siz mAP 0,1395 (NMS ile 0,4172); OWLv2'de NMS'siz mAP biraz yüksek (0,4928 ve 0,4846). Neden: yoğun başlıklar komşu çapalarda yinelenen kutu üretir ve görüntü başına 100 sınırı bunlarla dolar; yinelemenin ne kadar olduğu modele bağlıdır. Düzeltme: her modelde NMS'li ve NMS'siz ölç; DETR ailesinde (Grounding DINO) NMS uygulanmaz.

**Hata 4: Sınıf adını ya da şablonu doğrulamadan değiştirmek.** Belirti: "tv" yerine "television" yazınca iki modelde de AP düşer (−0,029 ve −0,080); "couch → sofa" OWLv2'de yükselir (+0,047). "a photo of a {}" OWLv2'de +0,006, YOLO-World'de −0,064. Neden: sözlük, modelin eğitimde gördüğü adlarla uyumluysa iyi çalışır; CLIP tarzı şablon her modelde iyi değildir. Düzeltme: sözlük değişikliğini bütün doğrulama kümesinde ölç; 500 görüntülük örneklemde tek sınıftaki farkı gürültü say.

**Hata 5: Sözlüğü gereğinden büyük tutmak (YOLO-World).** Belirti: 80 adın yanına 111 ek ad koyunca YOLO-World mAP'i 0,4172'den 0,3691'e düşer. Neden: sözlük boynun max-sigmoid kapısına da girer (Eş. 2) ve ek adlar yarışır. Düzeltme: sözlüğü uygulamanın gerçek sınıflarıyla sınırla. OWLv2'de bu etki bizim ölçümümüzde yoktu çünkü yalnız COCO sütunlarını okuduk; gerçek bir uygulamada ek adlar da kutu üretir.

**Hata 6: mAP'i uygulama başarımı sanmak.** Belirti: mAP 0,5086 olan Grounding DINO 0,5 eşiğinde yalnız 0,458 anma verir; duyarlılık 0,9 olsun diye 0,6 eşiği koyunca anma 0,342. Neden: mAP bütün eşikleri tarar. Düzeltme: otomatik etiketlemede hedef duyarlılığı seç, o eşikte anmayı ölç ve kalanı insana bırak (Ders 0039).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 80 COCO adı tek istemde 195 belirteç eder. Grounding DINO'da 1×80 istem mAP 0,5675, 4×20 istem 0,5640 verir (ilk 50 görüntü); ikincisi 4 kat pahalı. Ne çıkarırsın?

a) Sınıfları bölmek doğruluğu belirgin artırır; hep bölünmeli.

b) Alt cümle maskesi sınıf adlarını birbirinden yalıttığı için bölmek doğruluk kazandırmaz; bölme yalnız 256 belirteç sınırı için gerekir.

c) Tek istem hep daha iyidir çünkü bir sınır yoktur.

d) 4×20 kazanır (0,0035 fark); maske hiçbir şey yapmıyor.

**Soru 2.** Bir bölgenin üç sözcüğe kosinüsü (−0,28; 0,6; 0). Skor 10 cos ile softmax, ya da 10 cos−8 ile sigmoid olursa ne olur?

a) İkisi de aynı skoru verir.

b) Softmax bütün skorları sıfıra yaklaştırır.

c) Softmax toplamı 1'e zorlar ve "kedi" için 0,9974 verir; sigmoid 0,1192 verir ve eşik altında kalır.

d) Sigmoid skorların toplamını 1 yapar.

**Soru 3.** YOLO-World'de sözlük hangi koşulda tek bir 1×1 evrişime katlanır ve ne kazandırır?

a) Bölge gömmesinden skora giden yol, sabit sözlük için kafa girdisinin afin fonksiyonuysa (1×1 evrişim, BN, metin matrisi çarpımı). Çapa başına çarpma-toplama 106 496'dan 10 240'a düşer.

b) Yalnız metin kodlayıcı her karede çalıştırılırsa.

c) Yalnız skor softmax ile alınırsa.

d) Yalnız sözlük 512 sözcükten küçükse; kazanç yoktur.

**Soru 4.** Aynı 0,3 eşiğinde Grounding DINO P/R 0,484/0,714; OWLv2 0,562/0,463; YOLO-World 0,658/0,518. En iyi F1 eşikleri 0,38; 0,24; 0,32. Doğru sonuç hangisi?

a) 0,3 her modelde iyi bir eşiktir.

b) OWLv2 küçük eşikte her zaman daha iyidir.

c) mAP zaten eşik seçer; ayrıca eşik gerekmez.

d) Skor ölçekleri modele göre farklı olduğundan eşik her model için kendi doğrulama kümesinde seçilmelidir.

**Soru 5.** YOLO-World'de NMS'siz mAP 0,1395, NMS ile 0,4172. Grounding DINO'ya ise NMS uygulanmadı. Neden?

a) NMS, CLIP gömmelerini düzeltir.

b) Yoğun başlıkta komşu çapalar aynı nesne için yüksek skorlu yinelenen kutular üretir ve görüntü başına 100 sınırını doldurur; DETR ailesi eğitimde bire bir eşleme kullandığı için yineleme azdır.

c) NMS skorları kalibre eder.

d) NMS'siz sınıf adları kaybolur.

### Kendin yap

1. **Max mı toplam mı?** Eş. (1) için `X_I` satırları *a* = (3, −3), *b* = (1,5; 1,5), *c* = (2, 0), *d* = (−1, −1); `X_T` satırları *t*₁ = (1, 0), *t*₂ = (0, 1); `N_q = 2`. Max⁽⁻¹⁾ ile hangi iki belirteç seçilir? Max yerine satır toplamı kullanılsaydı hangileri? Hangisi çok sınıflı istem için daha uygun? **Cevap:**  *S* satırları: *a*: (3, −3), *b*: (1,5; 1,5), *c*: (2, 0), *d*: (−1, −1). Max: 3; 1,5; 2; −1 → seçilen {*a*, *c*}. Toplam: 0; 3; 2; −2 → seçilen {*b*, *c*}. Max, bir belirteç *herhangi bir* sözcükle güçlü eşleşirse onu seçer ("veya"): *a* birinci sözcüğe çok yakın. Toplam, iki sözcüğe orta eşleşen *b*'yi öne alır. İstemde birçok sınıf adı var ve bir nesne yalnız birine uyar; bu yüzden max uygundur. Toplam, sınıf sayısı arttıkça skoru seyrelten bir ölçüt olurdu.
2. **Sözlüğü katla.** *z* = (2, 1), son 1×1 evrişim `W=[2 0; 1 1]`, *b* = (0, 0); BN: *g* = (1, 2), *μ* = (0, 1), `β_BN = (1, 0)`; *ŵ* = (0,8; 0,6), *α* = 1, *β* = 0. Skoru doğrudan ve katlanmış hesapla. Sonra *c* = 128 kanal, *D* = 512, *C* = 1000 sözcük için çapa başına çarpma-toplama oranını bul. **Cevap:**  Doğrudan: *e* = *Wz* + *b* = (4, 3); `u = g⊙(e − μ) + β_BN = (1·4 + 1; 2·2 + 0) = (5, 4)`; *s* = 0,8·5 + 0,6·4 = 6,4. Katlanmış: *ŵ*⊙*g* = (0,8; 1,2); *a*ᵀ = (0,8·2 + 1,2·1; 0,8·0 + 1,2·1) = (2,8; 1,2); `g⊙(b − μ) + β_BN = (0 + 1; −2 + 0) = (1, − 2)`; *c* = 0,8·1 + 0,6·(−2) = −0,4; *s* = 2,8·2 + 1,2·1 − 0,4 = 6,4. Aynı. Maliyet: önce 512·128 + 1000·512 = 65 536 + 512 000 = 577 536; sonra 1000·128 = 128 000; oran 4,51. Sözlük büyüdükçe kazanç artar çünkü metin matrisiyle çarpım (*C*·512) ortadan kalkar.
3. **1000 sınıf.** Bir model ile 1000 sınıflık sözlük taramak istiyorsun. Ortalama 2,41 belirteç/ad ve 256 sınır ile Grounding DINO kaç istem ister? 80 sınıflık istem ölçümü (yaklaşık 156 ms) esas alınırsa kare başına süre ne olur? OWLv2'de kare başına süre ve bir kerelik metin maliyeti nedir (80 ad için 10,4 ms ve kare başına yaklaşık 88 ms ölçüldü)? **Cevap:**  İstem başına ⌊254/2,41⌋ = 105 ad; ⌈1000/105⌉ = 10 istem. Süre ≈ 10×156 = 1,6 s/kare (105 adlık istem 80 adlıktan biraz uzundur; alt sınır). OWLv2'de görüntü kulesi sözlükten bağımsızdır: kare başına yaklaşık 88 ms; sınıf eşleme 3600×512×1000 ≈ 1,8 G çarpma-toplama ve ViT'in yanında küçük. Metin kulesi bir kez çalışır: doğrusal ölçekle 1000×10,4/80 ≈ 130 ms (üst sınır; toplu işte daha kısa olabilir). Yani çok büyük sözlükte geç birleşme çok daha ucuz; sıkı birleşme sözlükle doğrusal pahalanır ama en iyi doğruluğu verir.

## Cevaplar

### Konu 1: CLIP ve SigLIP: metin-görüntü hizalama

#### Önce hatırla

**Soru 1.** Her satırda olasılık 1/*n* olur. Kayıp −ln(1/*n*) = ln *n*. *n* = 256 için ln 256 = 8 ln 2 = 5,545. Eğitimin başındaki kayıp bu değere yakındır. Ders 0011'deki InfoNCE alt sınırı da aynı ln *n* ile kurulur: bir batch'ten öğrenilebilecek bilgi ln *n* nat'ı geçemez.

**Soru 2.** ∂*L*/∂*z*ₖ = *p*ₖ − **1**[*k* = *j*], `p_k = e^(z_k)/Σ_m e^(z_m)`. Toplam: Σₖ *p*ₖ − 1 = 0. Bu sıfır toplam, softmax'ın bütün logitlere eklenen sabite duyarsız olmasının sonucudur. Bu derste iki kez kullanacağız.

**Soru 3.** *σ*′(*u*) = *σ*(*u*)(1 − *σ*(*u*)) ve *σ*(−*u*) = 1 − *σ*(*u*). Zincir kuralı: ∂*L*/∂*l* = −*σ*′(*zl*) *z*/*σ*(*zl*) = −*z* (1 − *σ*(*zl*)) = −*z* *σ*(−*zl*). *z* = +1 için *σ*(*l*) − 1; *z* = −1 için *σ*(*l*). İkisi tek formülde: *σ*(*l*) − *y*, *y* = (*z* + 1)/2 ∈ {1, 0}. Bölüm 8 bunu *n*² çift üzerinde kullanır.

#### Kendini sına

**Soru 1: c)** Doğru: ln 256 = 5,545. Her satırda ve her sütunda olasılık 1/256. `L_(g→m) = L_(m→g) = ln 256` ve ortalama da ln 256. 11,09 iki yönün toplamıdır; CLIP ortalama alır (Şekil 3: `(loss_i + loss_t)/2`). 256 bir olasılık değil, sınıf sayısıdır.

**Soru 2: a)** Doğru: ölçülen 10,050 (pozitif 9,999 + negatif 0,051). Logit ≈ −10: pozitif hücre ln(1 + *e*¹⁰) ≈ 10, toplam *n* pozitif /*n*; negatif hücre ln(1 + *e*⁻¹⁰) ≈ 4,5·10⁻⁵, toplam *n*(*n* − 1) hücre /*n* ≈ 0,047. 709,8 ve ölçülen 734,086, *b* = 0 durumudur. 6,93 softmax'ın başlangıç kaybıdır.

**Soru 3: d)** Doğru: Σᵢⱼ *G*ᵢⱼ = 0 (Bölüm 3). Sigmoid'de *G*ᵢⱼ = (*σ*(*l*ᵢⱼ) − *δ*ᵢⱼ)/*n* ve toplamı sıfır değildir; *b* bu yüzden öğrenilebilir. Birinci seçenek yanlış: softmax sapma terimini "çekmez", gradyanı sıfır olur. İkinci ve üçüncüsü uydurma.

**Soru 4: b)** Doğru: `u^T m_c = (1/S) Σ_s u^T v_s`; *W* önbelleğe alınır (§3.1.4). Birinci seçenek olasılık uzayını anlatır; makale gömme uzayını kullanır. `‖m_c‖ ≤ 1` (üçgen eşitsizliği), dolayısıyla `1/‖m_c‖ ≥ 1` logiti büyütür. Dördüncü seçenek yanlış: topluluk metin tarafındadır.

**Soru 5: a)** Doğru: softmax olasılığı, sınıflar arası farktan hesaplanır; hiçbir sınıfa benzemeyen bir görüntüde de bir sınıfın payı yüksek çıkabilir. Ham kosinüs mutlak benzerliği korur. İkinci seçenek yanlış: iki skor farklı sıralar (AUROC farklı). Üçüncü seçenek yanlış: kosinüs aynı kuleyle 0,93 AUROC verir. Dördüncüsü yanlış: sıcaklık yalnız ölçektir; kosinüsün kendisi değişmez ve bir satır içinde sıralama korunur. Fark, olasılığın öteki logitlere de bağlı olmasından gelir.

### Konu 2: Açık sözlüklü tespit: Grounding DINO, OWLv2, YOLO-World

#### Önce hatırla

**Soru 1.** Softmax skorları toplamı 1 olmaya zorlar. "Hiçbiri" diyecek bir çıkış yoktur; en az kötü sınıf yüksek skor alır. Sigmoid her sınıfı bağımsız bir ikili karar yapar; bütün skorlar birlikte düşük kalabilir. Açık sözlüklü tespitte sözlük kullanıcıdan gelir ve çoğu bölge sözlükteki hiçbir sözcüğe uymaz. Bu yüzden Bölüm 1'deki elle örnekte ikisini yan yana göreceğiz.

**Soru 2.** Eğitimde Macar eşlemesi her gerçek kutuya tek bir sorgu atar; atanmayan sorgular "nesne yok" olmayı öğrenir. Böylece yinelenen kutu cezalandırılır ve çıkışta yineleme azalır. Yoğun bir dedektörde (YOLO, OWL) birçok komşu yama aynı nesneye yüksek skor verir; bu yinelemeler yanlış pozitif sayılır ve NMS ile ayıklanır. Bölüm 6'da NMS'in üç modelde ne yaptığını ölçeceğiz.

**Soru 3.** AP, duyarlılık-anma eğrisinin altındaki alandır; eğri bütün skor aralığını ister. Yüksek eşik anmayı keser. Ders 0014'te 500 görüntülük aynı alt kümede mAP 0,4287'den 0,3712'ye düştü. Aynı ayrım bu derste de var: mAP eşiksiz bir ölçüdür, uygulamada ise bir eşik seçmek gerekir; Bölüm 7 bu iki dünyanın arasındaki boşluğu gösterir.

#### Kendini sına

**Soru 1: b)** Doğru: ikinci seçenek. Maske, bir sınıf adının belirteçlerinin başka sınıf adlarına bakmasını engeller (80 sınıflı istemde 38 025 çiftten yalnız 501'ine izin verir). Bu yüzden istemi bölmek sınıfları "yalıtmak" için gerekmez; fark 0,0035 ve gürültü içindedir. Sınır vardır: 256 belirteç (adı başına 2,41 belirteçle yaklaşık 105 ad); 160 ad hata verir. Bölme yalnız bunun için yapılır.

**Soru 2: c)** Doğru: üçüncü seçenek. Softmax "hiçbiri" diyemez: `e^(−2,8), e^6, e^0` toplamı 404,49 ve en az kötü sözcük 0,9974 alır. Sigmoid sözcükleri bağımsız değerlendirir: *σ*(10·0,6 − 8) = *σ*(−2) = 0,1192. Bu fark açık sözlükte yanlış pozitifin kaynağıdır (Bölüm 1, Adım 5).

**Soru 3: a)** Doğru: birinci seçenek. *s*ⱼ = *a*ⱼᵀ*z* + *c*ⱼ, *a*ⱼ = *α*(*ŵ*ⱼ⊙*g*)ᵀ*W*, `c_j = α ŵ_j^T (g⊙(b − μ) + β_BN) + β`. Küçük örnekte 6,4 ile 6,4; gerçek modelde 3·10⁻⁵ içinde. L2 normlu sürümde 1/‖*e*ₖ‖ çarpımsal skaler kalır. Metin kodlayıcının döngüde olması katlamayı değil, çevrimdışı sözlüğü anlatır.

**Soru 4: d)** Doğru: dördüncü seçenek. Skorlar farklı üretilir (ham nokta çarpımının sigmoidi; belirteç başına kayma ve ölçek; öğrenilmiş α ve β); aynı sayı aynı güveni anlatmaz. mAP bütün eşikleri tarar ve bir eşik seçmez. Uygulamada eşik, hedef duyarlılık ya da F1 ile model başına seçilir (Bölüm 7).

**Soru 5: b)** Doğru: ikinci seçenek. YOLO-World'de 8400 çapadan çoğu aynı nesne için yüksek skor verir; NMS olmadan bunlar yanlış pozitif sayılır ve 100 sınırını doldurur. Grounding DINO'da Macar eşlemesi (Ders 0018, 0019) her gerçek kutuya tek sorgu atar. OWLv2'de NMS'siz sonuç biraz daha iyi çıktı (0,4928 ve 0,4846), yani bu ayrım modele göre ölçülmelidir.

## Ders özeti

- CLIP görüntü ve metni ortak gömme uzayına koyar; sınıf adlarından metin gömmesi kurulur. İstem topluluğu doğruluğu artırır. SigLIP softmax yerine çift bazlı sigmoid kaybı kullanır. CLIP öznitelikleri yoğun görevlerde zayıftır.
- Açık sözlüklü tespitte sınıf ağırlığının yerini metin gömmesi alır. Grounding DINO görüntü-metin çapraz dikkatiyle, YOLO-World çevrimdışı sözlükle gerçek zamanlı çalışır. İstem, eş anlamlı ve eşik seçimi skoru değiştirir; araç otomatik etiketlemede de kullanılır.

## Gezinme

- Önceki ders: Derin Öğrenme 5.5 — Nesne tespiti (yakında)
- Sonraki ders: Derin Öğrenme 5.7 — Bölütleme (yakında)
- Aşama dizini: [Derin Öğrenme 5 — Modern bilgisayarlı görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-5/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Radford ve ark. — Learning Transferable Visual Models From Natural Language Supervision (CLIP), arXiv 2103.00020](https://arxiv.org/abs/2103.00020) — Konu 1: . §2.3 (ön eğitim yöntemi, Şekil 3 sözde kod, simetrik çapraz entropi), §2.4 (kuleler), §2.5 (eğitim: sıcaklık, kırpma, batch 32 768), §3.1.2 (sıfır atışlı sınıflandırıcı), §3.1.4 (istem mühendisliği ve topluluk), §3.1.5 (Şekil 6 ve 8: sıfır atışlı ile doğrusal yoklama), §3.3 (dağılım kaymasına dayanıklılık, Şekil 13 ve 14).

Kaynak 2: [Zhai ve ark. — Sigmoid Loss for Language Image Pre-Training (SigLIP), arXiv 2303.15343](https://arxiv.org/abs/2303.15343) — Konu 1: . §3.1 (softmax kaybı), §3.2 (sigmoid kaybı, öğrenilen *t* ve *b*, ilklendirme *t*′ = ln 10, *b* = −10), Algorithm 1, §3.3 (parçalı gerçekleme), §4.1-4.2 (batch boyutu), §4.8-4.9 (negatif oranı, sapma terimi).

Kaynak 3:  — Konu 1: Ağırlıklar: Hugging Face `openai/clip-vit-base-patch32` ve `google/siglip2-base-patch16-224`. SigLIP 2 makalesi (Tschannen ve ark. 2025) kaynak setinde yok; yalnız ağırlık ve adıyla anılır.

Kaynak 4: [Liu ve ark. — Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection, arXiv 2303.05499](https://arxiv.org/abs/2303.05499) — Konu 2: . §3 (mimari), §3.1 (öznitelik güçlendirici), §3.2 (dil güdümlü sorgu seçimi, Eş. 1, Algoritma 1), §3.3 (çapraz modlu çözücü), §3.4 (alt cümle düzeyi metin), §3.5 (kayıp), §4.1 (256 belirteç, 900 sorgu, ağırlıklar), §4.2 (Tablo 2 ve 3), §4.5 (Tablo 7).

Kaynak 5: [Minderer ve ark. — Scaling Open-Vocabulary Object Detection (OWLv2, OWL-ST), arXiv 2306.09683](https://arxiv.org/abs/2306.09683) — Konu 2: . §3.1 (WebLI sahte etiketleri, etiket uzayı), §3.2 (öz-eğitim, belirteç atma, nesnelik başlığı, mozaik), §4.2 (Tablo 1), §4.4 (Şekil 3, eşik).

Kaynak 6: [Cheng ve ark. — YOLO-World: Real-Time Open-Vocabulary Object Detection, arXiv 2401.17270](https://arxiv.org/abs/2401.17270) — Konu 2: . §3.2 (Eş. 1, çevrimiçi ve çevrimdışı sözlük), §3.3 (RepVL-PAN, Eş. 2 ve 3, yeniden parametrelendirme), §3.4 (bölge-metin karşıtlık kaybı, sahte etiket), §4.2-4.3 (Tablo 2 ve 4).

Kaynak 7:  — Konu 2: Ağırlıklar: Hugging Face `IDEA-Research/grounding-dino-tiny`, `google/owlv2-base-patch16-ensemble`, `openai/clip-vit-base-patch32`; Ultralytics `yolov8s-worldv2.pt`. Metin istemi için [CLIP, arXiv 2103.00020](https://arxiv.org/abs/2103.00020), §3.1.4.

Kaynak 8:  — Konu 2: YOLOE ve YOLOE-26: makaleleri kaynak setinde yok; Bölüm 7 yalnız kurulu Ultralytics 8.4.223 kodundan okunmuş bilgiyi aktarır, ağırlıkları çalıştırılmadı.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
