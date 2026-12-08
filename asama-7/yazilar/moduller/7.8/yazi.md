# Derin Öğrenme 7.8 — Görü-dil modelleri: CLIP, SigLIP, BLIP-2, LLaVA, Qwen-VL ve video

Derin Öğrenme Türkçe · Aşama 7 · Ders 7.8 · Okuma süresi: yaklaşık 234 dk

**Bu dersin sonunda:**

- CLIP'in simetrik kontrastif kaybını ve SigLIP'in ikili sigmoid kaybını türetir, sıcaklığın ve ek bir sapmanın rolünü elle hesaplarsın.
- BLIP-2'nin Q-Former mimarisini, üç önişlem hedefini (ITC, ITM, dil üretimi) ve dikkat maskelerinin hücre sayısını açıklarsın.
- LLaVA'nın görsel talimat ince ayarını, izdüşüm katmanının parametre sayısını, maskeli kaybı ve görsel token sayısına bağlı dizi uzunluğunu hesaplarsın.
- Qwen-VL ailesinde dinamik çözünürlüğü, yeniden boyutlamayı, M-RoPE konum kimliklerini, pencereli dikkati ve kutu geri çevirmeyi elle yürütürsün.
- VLM ile video anlamada kare örneklemeyi, sahne değişimi bulmayı, token ve bellek bütçesini hesaplar; POPE gibi ölçütleri karışıklık matrisinden okursun.
- Küçük gömmelerle kontrastif kaybı, Q-Former maskelerini ve kare örnekleme kodunu çalıştırır, çıktılarını elle hesapla karşılaştırırsın.

## Bu derste

- Konu 1: CLIP ve SigLIP kayıpları
- Konu 2: BLIP-2: Q-Former ile görüntüyü dil modeline bağlamak
- Konu 3: LLaVA: görsel talimat ince ayarı
- Konu 4: Güncel açık VLM'ler ve Qwen-VL ailesi
- Konu 5: VLM ile video anlama

## Konu 1: CLIP ve SigLIP kayıpları

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 5, Ders 0011): InfoNCE kaybı `L_NCE` ile karşılıklı bilgi *I*(*X*; *Y*) arasındaki eşitsizlik nedir? Sağ taraf neden en çok ln *N*'dir?

**Soru 2.** Soru 2 (Aşama 5, Ders 0008): ViT bir görüntüden tek bir vektörü nasıl çıkarır?

**Soru 3.** Soru 3 (Aşama 3, Ders 0029): DDP'de her adımda cihazlar arasında ne iletilir? Bu iletişim batch boyutuna bağlı mıdır?

### Neden gerekli

[Aşama 5, Ders 0022](../../asama-5/lessons/0022-clip-siglip.html)'de CLIP ve SigLIP'i hazır model olarak *kullandık*: sıfır atış sınıflandırma, istem şablonu. Bu derste onları eğiten *kayıpları* türetiriz. Ön koşullar: [Aşama 5, Ders 0008](../../asama-5/lessons/0008-oz-dikkat-ve-vit.html) (ViT), [Aşama 5, Ders 0011](../../asama-5/lessons/0011-kontrastif-ogrenme-simclr.html) (InfoNCE), [Aşama 3, Ders 0029](../../asama-3/lessons/0029-cok-gpu-ddp.html) (DDP). Sebepler:

- **Sonraki dersler bu kayıplara dayanır.** BLIP-2'nin ilk aşamasındaki görüntü-metin kontrastı (Ders 0029) aynı kayıptır. LLaVA (Ders 0030) ve güncel açık VLM'ler (Ders 0031) görü kodlayıcı olarak CLIP ya da SigLIP kullanır.
- **Ölçek kararları kayıptan çıkar.** CLIP 32 768'lik batch ile eğitildi. Bu batch'in belleği ve iletişimi kaybın biçiminden gelir. SigLIP'in bütün katkısı bu biçimi değiştirmektir.
- **Sınırlar kayıptan çıkar.** Kontrastif modellerin sayamaması ve sözcük sırasına duyarsızlığı, kaybın neyi ödüllendirdiğiyle açıklanır.

Gösterim. *B* batch boyutu (makalelerde *N* ya da |ℬ|). *d* ortak gömme boyutu (CLIP'te *d*ₑ). *x*ᵢ, *y*ᵢ ∈ ℝᵈ: *i*. görüntünün ve *i*. metnin *normalize* gömmesi (SigLIP makalesinin harfleri). *s*ᵢⱼ = *x*ᵢᵀ*y*ⱼ kosinüs benzerliği; *S* = *XY*ᵀ benzerlik matrisi. `t = e^(t′)` logit ölçeği; *t*′ öğrenilen sayıdır. ℓᵢⱼ logit. *z*ᵢⱼ ∈ {+1, −1} SigLIP etiketi. *L* kayıp. *σ*(*u*) = 1/(1 + *e*⁻ᵘ). *D* cihaz sayısı, *p* = *B*/*D* cihaz başına batch (SigLIP makalesi buna *b* der; biz *b*'yi sapmaya ayırdık).

### Sezgi

Bir batch'te *B* görüntü ve onların *B* altyazısı var. Bütün görüntüleri ve bütün altyazıları aynı uzaya göm. Her görüntüyü her altyazıyla karşılaştır: *B*×*B*'lik bir tablo çıkar. Doğru eşler köşegendedir. Gerisi yanlış eşlerdir.

- **CLIP** her satıra "bu görüntünün altyazısı hangisi?" diye **B* seçenekli bir sınav* sorar. Her sütuna da tersini sorar. Cevap softmax'tır: satırın bütün hücreleri birbiriyle yarışır.
- **SigLIP** her hücreye ayrı ayrı "bu ikisi eş mi?" diye *evet/hayır* sorar. Hücreler yarışmaz. Satırı ya da sütunu toplamaya gerek yoktur.

Bu fark küçük görünür. Ama softmax bütün satırı ister; satır da bütün batch'in metin gömmelerini ister. Dağıtık eğitimde bu, her cihazın her cihazın gömmesini toplaması demektir. Sigmoid'de hücreler bağımsızdır; tablo parça parça hesaplanabilir.

![İki kodlayıcı, ortak uzay ve B çarpı B benzerlik matrisi; CLIP satır ve sütun softmax'ı, SigLIP hücre başına sigmoid](gorsel/k1-sek-01.png)

*Şekil 1. İki kodlayıcı, aynı *d* boyutlu uzaya izdüşüm ve L2 normalizasyon. Benzerlik tablosunun köşegeni (yeşil) doğru eşlerdir. CLIP her satırda (mavi) ve her sütunda (turuncu) softmax alır; SigLIP her hücreyi bağımsız bir ikili sınıflandırma olarak puanlar.*

### Matematik: adım adım

#### 1. Kurgu: iki kodlayıcı, ortak uzay, L2 normalizasyon

CLIP ("Learning Transferable Visual Models From Natural Language Supervision", Radford ve ark. 2021) iki ayrı ağ eğitir (§2.4):

- **Görüntü kodlayıcı (image encoder)**: ResNet ya da ViT. ViT'te [CLS] çıktısı alınır (Aşama 5, Ders 0008). Boyut *d*ᵢ.
- **Metin kodlayıcı (text encoder)**: 12 katmanlı, 512 genişlikli, 8 başlı Transformer; maskeli öz-dikkat; BPE sözlüğü 49 152; en çok 76 token. Metnin temsili son katmandaki [EOS] token'ının çıktısıdır; LayerNorm'dan geçer. Boyut *d*ₜ.
- **Doğrusal izdüşüm**: `W_i ∈ ℝ^(d_i×d)`, `W_t ∈ ℝ^(d_t×d)`. Makale doğrusal olmayan izdüşüm başlığını (SimCLR'daki gibi) denemiş, fark görmemiş; yalnız doğrusal izdüşüm kullanır (§2.3).

Şekil 3'teki sözde kod (CLIP §2.3) gömmeyi şöyle kurar: *x*ᵢ = *f*(*I*ᵢ)*W*ᵢ/‖*f*(*I*ᵢ)*W*ᵢ‖₂, *y*ᵢ = *g*(*T*ᵢ)*W*ₜ/‖*g*(*T*ᵢ)*W*ₜ‖₂. İkisi de birim küre üzerindedir: **ortak gömme uzayı (joint embedding space)**. Bir görüntü ile bir metnin benzerliği *s*ᵢⱼ = *x*ᵢᵀ*y*ⱼ ∈ [−1, 1], yani kosinüs benzerliğidir.

**Neden normalize?** Üç sebep:

![Türetme kartı: 1. Kurgu: iki kodlayıcı, ortak uzay, L2 normalizasyon](gorsel/k1-tur-01.png)

*Türetme kartı: Kurgu: iki kodlayıcı, ortak uzay, L2 normalizasyon (adımlar numaralı).*

**Önerme (normalizasyonun Jacobian'ı).** *u* ≠ 0, *r* = ‖*u*‖, *û* = *u*/*r*. O zaman ∂*û*/∂*u* = (1/*r*)(*I* − *ûû*ᵀ). Kayıp *L* için `∇_u L = (1/r)(I − ûû^T)∇_(û) L`.

![Türetme kartı: 1. Kurgu: iki kodlayıcı, ortak uzay, L2 normalizasyon](gorsel/k1-tur-02.png)

*Türetme kartı: Kurgu: iki kodlayıcı, ortak uzay, L2 normalizasyon (adımlar numaralı).*

*I* − *ûû*ᵀ, *û*'ya dik düzleme izdüşümdür. Sonuç: *û*ᵀ∇ᵤ*L* = 0. Gradyanın *u* yönünde bileşeni yoktur; gradyan inişi yalnız yönü döndürür. 1/*r* çarpanı da büyük normlu vektörün daha yavaş döndüğünü söyler. Kodun 2. bölümü bu formülü autograd ile karşılaştırır.

> **Sonuç: kurgu.** İki kodlayıcı + doğrusal izdüşüm + L2 normalizasyon. *s*ᵢⱼ = *x*ᵢᵀ*y*ⱼ ∈ [−1, 1]. Logit aralığını yalnız *t* belirler. Normalizasyonun gradyanı (1/*r*)(*I* − *ûû*ᵀ) ile yöne izdüşer.

#### 2. Benzerlik matrisi ve simetrik kontrastif kayıp

Logit matrisi ℓᵢⱼ = *t* *x*ᵢᵀ*y*ⱼ, yani Λ = *t* *XY*ᵀ ∈ ℝᴮˣᴮ. İki olasılık dağılımı tanımlarız:

![Formül: P_{ij} = \frac{e^{\ell_{ij}}}{\sum_{k=1}^{B} e^{\ell_{ik}}}\quad\text{(satır softmax'ı: görüntü } i \to \text{ metin)},\qquad Q_{ij} = \frac{e^{\ell_{ij}}}{\sum_{k=1}^{B} e^{\ell_{kj}}}\quad\text{(sütun softmax'ı: metin } j \to \text{ görüntü)}](gorsel/k1-form-01.png)

Kayıp, doğru eşin iki yönde de olasılığını büyütür (SigLIP §3.1'deki denklem; CLIP Şekil 3'teki `(loss_i + loss_t)/2`):

![Formül: L_{\text{CLIP}} = -\frac{1}{2B}\sum_{i=1}^{B}\Big(\ln P_{ii} + \ln Q_{ii}\Big) = \frac12\big(L_I + L_T\big),\qquad L_I = -\frac1B\sum_i \ln P_{ii},\quad L_T = -\frac1B\sum_i \ln Q_{ii}](gorsel/k1-form-02.png)

![Türetme kartı: 2. Benzerlik matrisi ve simetrik kontrastif kayıp](gorsel/k1-tur-03.png)

*Türetme kartı: Benzerlik matrisi ve simetrik kontrastif kayıp (adımlar numaralı, sonuç kutusu en altta).*

#### 3. Simetrik kaybın gradyanı

Kaybı logitlerle açık yaz:

![Formül: 2B\,L = \sum_{i}\Big(-\ell_{ii} + \ln\sum_k e^{\ell_{ik}}\Big) + \sum_{j}\Big(-\ell_{jj} + \ln\sum_k e^{\ell_{kj}}\Big)](gorsel/k1-form-03.png)

![Türetme kartı: 3. Simetrik kaybın gradyanı](gorsel/k1-tur-04.png)

*Türetme kartı: Simetrik kaybın gradyanı (adımlar numaralı).*

Yorum. Görüntü *x*ₐ iki kuvvet alır. Doğru metin *y*ₐ onu çeker (katsayı Pₐₐ + Qₐₐ − 2 < 0; gradyan inişi işareti çevirir). Her yanlış metin `y_b` onu `P_ab + Q_ab` ağırlıkla iter. En benzer yanlış metinler (sert negatifler) en büyük ağırlığı alır; *t* büyüdükçe bu yoğunlaşma artar (Aşama 5, Ders 0011, Bölüm 6). Kodun 2. bölümü *G* formülünü ve ham gömme gradyanını autograd ile 2,78×10⁻¹⁶ farkla, autograd'ı sonlu farkla 2,04×10⁻⁹ farkla doğrular.

> **Sonuç: gradyan.** *G* = (*P* + *Q* − 2*I*)/2*B*; `∇_X L = tGY`, `∇_Y L = tG^T X`, ∂*L*/∂*t*′ = *t*⟨*G*, *S*⟩.

#### 4. Öğrenilebilir logit ölçeği *t* ve üst sınırı

CLIP'te sıcaklık *τ* bir hiperparametre değildir; "log-parametreli çarpımsal bir skaler" olarak eğitilir (§2.3). Kodda `t = e^(t′)` ve *t* = 1/*τ*: **ters sıcaklık (inverse temperature)**. Başlangıç *τ* = 0,07, yani *t* = 14,2857, *t*′ = ln(1/0,07) = 2,6593. Üst sınır: "logitleri 100'den fazla ölçeklemesin diye kırpıldı; eğitim kararsızlığını önlemek için gerekliydi" (§2.5; Ek F, Tablo: "Maximum temperature 100.0"). Kodda `t'.clamp_(max=ln 100)`, ln 100 = 4,6052.

**Neden log-parametre?** *t* pozitif olmalı. `t = e^(t′)` her *t*′ için pozitiftir. Ayrıca *t*′'deki bir adım *t*'yi oransal değiştirir: Δ*t*/*t* ≈ Δ*t*′. Ölçek parametresi için bu doğal adımdır.

**Önerme 1 (küçük *t* kaybı aşağıda tutar).** Birim vektörlerde her satır için −ln *P*ᵢᵢ ≥ ln(1 + (*B* − 1)*e*⁻²ᵗ).

![Türetme kartı: 4. Öğrenilebilir logit ölçeği t ve üst sınırı](gorsel/k1-tur-05.png)

*Türetme kartı: Öğrenilebilir logit ölçeği t ve üst sınırı (adımlar numaralı).*

Kodun 3. bölümü *B* = 32 768 için sınırı hesaplar: *t* = 1'de 8,397 nat (kayıp ln *B* = 10,397'den çok aşağı inemez); *t* = 14,29'da 1,3×10⁻⁸; *t* = 100'de 0. Sabit küçük *t* modeli kötü bir sınırda tutar. *t* öğrenilmelidir.

**Önerme 2 (ayrılabilir batch'te *t* hep büyümek ister).** Bir satırda köşegen en büyükse (*s*ᵢᵢ ≥ *s*ᵢₖ her *k* için), (∂(−ln *P*ᵢᵢ))/∂*t* ≤ 0. Eşitlik yalnız bütün *s*ᵢₖ eşitken olur.

![Türetme kartı: 4. Öğrenilebilir logit ölçeği t ve üst sınırı](gorsel/k1-tur-06.png)

*Türetme kartı: Öğrenilebilir logit ölçeği t ve üst sınırı (adımlar numaralı).*

Sonuç: model eşleri doğru sıraladığı anda gradyan inişi *t*'yi sürekli büyütür; kayıp *t* → ∞'da 0'a gider. Sınırsız *t* logitleri büyütür, softmax'ı sertleştirir, gradyanı tek bir sert negatife yığar ve karışık duyarlıkta taşmaya yol açar. Kırpma bu yüzden gerekir. Kodun 3. bölümü bunu gösterir: gömmeler sabitken yalnız *t*′ eğitilir; *dL*/*dt*′ hep negatiftir; *t* 300 adımda 14,29'dan 30,87'ye çıkar ve yükselmeyi sürdürür (kayıp 0'a iner, gradyan 10⁻⁵ mertebesine düşer). 100 sınırı bu kısa koşuda devreye girmez; uzun eğitimde *t* o sınıra doğru gider.

> **Sonuç: logit ölçeği.** `t = e^(t′)`, başlangıç 1/0,07, üst sınır 100. Doğru sıralanmış batch'te ∂ L/∂ t' < 0 olduğundan sınır olmadan *t* büyümeye devam eder.

#### 5. ln *B*: başlangıç kaybı ve tavan

![Türetme kartı: 5. ln B: başlangıç kaybı ve tavan](gorsel/k1-tur-07.png)

*Türetme kartı: ln B: başlangıç kaybı ve tavan (adımlar numaralı).*

#### 6. Batch boyutu ve dağıtık eğitimde all-gather

CLIP batch'i 32 768'dir (§2.5). Bu batch tek cihaza sığmaz. *D* cihaz olsun; her biri *p* = *B*/*D* çift taşır. DDP (Aşama 3, Ders 0029) yalnız gradyanları ortalar. Kontrastif kayıpta bu yetmez:

![Türetme kartı: 6. Batch boyutu ve dağıtık eğitimde all-gather](gorsel/k1-tur-08.png)

*Türetme kartı: Batch boyutu ve dağıtık eğitimde all-gather (adımlar numaralı).*

**Sayılarla** (kodun 6. bölümü). *B* = 32 768, *d* = 512, *D* = 256, *p* = 128, fp16 (2 bayt):

- İleri geçişte alınan gömme: 2·255·128·512·2 = 66 846 720 bayt ≈ 66,8 MB / cihaz / adım.
- Logit bloğu (fp32): 128·32 768·4 = 16 777 216 bayt ≈ 16,8 MB. Tek cihazda tam matris: 32 768²·4 = 4 294 967 296 bayt ≈ 4,3 GB.

Gradyan all-reduce'u model boyutuyla ölçeklenir; gömme all-gather'ı batch boyutuyla. Batch büyüdükçe ikinci maliyet öne çıkar.

> **Sonuç: dağıtık CLIP.** Softmax'ın normalleştirici toplamı bütün batch'i ister: iki all-gather (≈ 2*Bd* sayı / cihaz) ve *p*×*B* logit bloğu.

#### 7. Sıfır atış sınıflandırmanın kayıpla ilişkisi

Sıfır atış sınıflandırma, satır softmax'ının (`L_I`) metin yerine sınıf adlarıyla kurulmuş bir *C* seçenekli hâlidir; eğitim her adımda "32 768 sınıflı, sınıf başına bir örnekli" böyle bir sınavı çözer (CLIP §3.1.2; uygulaması Aşama 5, Ders 0022).

#### 8. SigLIP: her çifti ikili sınıflandırma sayan kayıp

SigLIP ("Sigmoid Loss for Language Image Pre-Training", Zhai ve ark. 2023) softmax'ı atar. *B*² çiftin her birini bağımsız bir ikili sınıflandırma örneği sayar (§3.2): eş çift pozitif (*z*ᵢᵢ = +1), diğerleri negatif (*z*ᵢⱼ = −1, *i* ≠ *j*).

![Formül: L_{\text{SigLIP}} = -\frac{1}{B}\sum_{i=1}^{B}\sum_{j=1}^{B}\ln\sigma\big(z_{ij}\,\ell_{ij}\big),\qquad \ell_{ij} = t\,x_i^\top y_j + b,\qquad z_{ij} = \begin{cases}+1 & i = j\\ -1 & i \ne j\end{cases}](gorsel/k1-form-04.png)

![Türetme kartı: 8. SigLIP: her çifti ikili sınıflandırma sayan kayıp](gorsel/k1-tur-09.png)

*Türetme kartı: SigLIP: her çifti ikili sınıflandırma sayan kayıp (adımlar numaralı).*

**Not: makaledeki işaret.** SigLIP §3.2'deki denklem `ln 1/(1 + e^(z_(ij)(−t x_i· y_j + b)))` diye basılmıştır; bu ln *σ*(*z*ᵢⱼ(*tx*ᵢ·*y*ⱼ − *b*)) demektir. Algoritma 1 ise `logits = dot(zimg, ztxt.T) * t + b` yazar. İkisi *b*'nin işaretinde ayrılır. *b* = −10 başlangıcı yalnız Algoritma 1 ile anlamlıdır (Bölüm 9: negatif çoğunluğu için logit negatif olmalı). Bu ders, müfredat ve kod Algoritma 1'i izler: ℓᵢⱼ = *t* *x*ᵢᵀ*y*ⱼ + *b*.

> **Sonuç: SigLIP.** *L* = −(1/*B*) Σᵢⱼ ln *σ*(*z*ᵢⱼℓᵢⱼ); gradyan *G* = (*σ*(Λ) − *I*)/*B*. Her hücre kendi başına bir lojistik regresyon örneğidir.

#### 9. Sapma *b*, −10 başlangıcı ve negatif çokluğu

Batch'te *B* pozitif, *B*² − *B* negatif vardır. *B* = 16 384'te bu, 16 bin pozitife karşı 268 milyon negatiftir (§4.8). Başlangıçta ne olur?

![Türetme kartı: 9. Sapma b, −10 başlangıcı ve negatif çokluğu](gorsel/k1-tur-10.png)

*Türetme kartı: Sapma b, −10 başlangıcı ve negatif çokluğu (adımlar numaralı).*

**Neden *t* de?** SigLIP *t*′ = ln 10, yani *t* = 10 ile başlar (§3.2). *s* ∈ [−1, 1] iken logit [*b* − 10, *b* + 10] aralığındadır; *b* = −10 ile pozitif çift en iyi durumda logit 0'a ulaşır. Tablo 4'ün ablasyonu (B/16, 8 k batch, 900M örnek, ImageNet sıfır atış): *b* = −10, *t*′ = ln 10: 63,0; sapmasız: 62,0; *b* = 0, *t*′ = ln 10: 61,7; *b* = 0, *t*′ = ln 1: 53,7 (§4.9).

**Dengesizlik zararlı mı?** §4.8 negatifleri maskeleyerek oranı 1:16 k'dan 1:1,6'ya kadar değiştirir. Rastgele negatif atmak sonucu kötüleştirir; yalnız kolay negatifleri tutmak hiç çalışmaz; en sert negatifleri tutmak kaliteyi neredeyse korur. Makalenin sonucu: dengesizlik ciddi bir sorun görünmüyor; öğrenme çoğunlukla sert negatiflerden geliyor.

![Sigmoid kaybının başlangıç değeri, sapma b'ye göre, üç batch boyutu için; en küçük noktalar -ln(B-1)'de](gorsel/k1-sek-02.png)

*Şekil 2. *s*ᵢⱼ = 0 varsayımıyla başlangıç kaybı *L*(*b*) = −ln *σ*(*b*) − (*B* − 1) ln *σ*(−*b*). Noktalı çizgiler *b*\* = −ln(*B* − 1): *B* = 64 için −4,14, *B* = 1024 için −6,93, *B* = 16 384 için −9,70. Siyah çizgi *b* = −10. *b* = 0'da kayıp *B* ln 2'dir; büyük batch'te yüzlerce, binlerce nat.*

> **Sonuç: sapma.** *dL*/*db* = *Bσ*(*b*) − 1 (başlangıçta); en iyi sabit *b*\* = −ln(*B* − 1). *b* = −10, *B* ≈ 22 bin için bu önseldir.

#### 10. Küresel normalizasyon yok: parçalı hesap

Sigmoid kaybı hücrelerin toplamıdır. Toplamı istediğimiz sırayla, bloklar hâlinde yapabiliriz. SigLIP §3.3 bunu cihazlar üzerinden yazar (*p* = *B*/*D*, ℒᵢⱼ tek hücrenin kaybı):

![Formül: L = -\frac{1}{B}\;\underbrace{\sum_{d_i=1}^{D}}_{\text{A: her cihaz}}\;\underbrace{\sum_{d_j=1}^{D}}_{\text{B: negatifler komşudan}}\;\underbrace{\sum_{i \in d_i}\;\sum_{j \in d_j}}_{\text{C: cihaz başına blok}}\ln\sigma(z_{ij}\ell_{ij})](gorsel/k1-form-05.png)

![Türetme kartı: 10. Küresel normalizasyon yok: parçalı hesap](gorsel/k1-tur-11.png)

*Türetme kartı: Küresel normalizasyon yok: parçalı hesap (adımlar numaralı).*

Not: softmax da bloklarla hesaplanabilir. Satır ve sütun logsumexp'i çevrimiçi biriktirilir (Ders 0014'teki çevrimiçi softmax). Ama bunun için ya iki geçiş ya da satır başına çalışan maksimum ve toplam gerekir; ayrıca her cihaz bütün gömmeleri yine görmelidir. Sigmoid'de hiçbir ara istatistik yoktur.

![Üç cihazlı parçalı sigmoid kaybı: her cihaz görüntülerini tutar, metin blokları halkada dolaşır](gorsel/k1-sek-03.png)

*Şekil 3. SigLIP'in parçalı hesabı (SigLIP Şekil 1'in özeti). Cihaz *k* (C1, C2, C3) kendi 4 görüntüsünü tutar. Adım 1'de kendi metinleriyle 4×4 bloğu hesaplar; köşegen pozitiftir. Sonra metin blokları halkada bir cihaz kayar; adım 2 ve 3'teki bloklar yalnız negatif içerir. Üç adımın sonunda her cihaz 4 × 12 çiftin kaybını toplamıştır; son bir toplama kaybı birleştirir.*

> **Sonuç: parçalı hesap.** Tam kayıpla birebir aynı. Bellek *p*² (CLIP: *pB*), iletişim (*D* − 1)*pd* (CLIP: 2(*D* − 1)*pd*), satır maksimumu gerekmez.

#### 11. Makalenin bulgusu: küçük ve büyük batch

- **SigLiT** (görüntü kodlayıcı donmuş, yalnız metin kulesi eğitilir; §4.1, Şekil 2 sol): batch 16 k'nın altında sigmoid kaybı softmax'ı büyük farkla geçer. Batch büyüdükçe softmax yetişir. 1 milyonluk batch ile eğitim mümkün oldu; ama iki kayıp da yaklaşık 32 k'da doyar; tepe 256 k'dadır.
- **SigLIP** (iki kule birlikte; §4.2, Şekil 2 orta): 32 k'nın altında SigLIP, softmax'lı CLIP (WebLI) temelini geçer. SigLIP'in tepesi daha erken gelir: sigmoid 32 k'da, softmax 98 k'da en iyiye ulaşır ve yine sigmoid'i geçemez. Çok büyük batch (307 k) iki kayba da zarar verir.
- **Bellek etkisi** (§4.2): dört TPU-v4 çipinde Base boyutta SigLIP 4096'lık batch'e sığar, CLIP 2048'e.

Kısacası: sigmoid kaybı küçük batch'te açıkça iyidir, büyük batch'te eşit ya da biraz iyidir, her boyutta daha ucuzdur. "Daha büyük batch her zaman daha iyi" savı 32 k civarında biter.

#### 12. SigLIP 2'nin eklemeleri

SigLIP 2 (Tschannen ve ark. 2025; bu dersin kaynak listesinde değildir) sigmoid kaybını korur ve üç şey ekler: altyazı tabanlı kayıp (görüntüden altyazı ve konum üreten bir kod çözücü), öz-damıtma ve maskeli tahmin, NaFlex ile değişken çözünürlük ve en-boy oranı.

#### 13. Kontrastif modellerin sınırları

Kayıp yalnız "bu batch'teki adaylardan hangisi?" sorusunu ödüllendirir. Bir yetenek bu soruyu çözmek için gerekmiyorsa kayıp onu öğretmez.

- **Sayma.** CLIP sıfır atışta CLEVRCounts gibi sentetik sahnelerde nesne saymada zayıftır (§3.1.5); makale bunu "soyut ve sistematik görevler" başlığında sınır sayar (§6). Web altyazıları sayıyı nadiren söyler; söylese de batch'te "üç köpek" ile "dört köpek"in aynı anda bulunması çok seyrektir. Sayıyı ayırt etmek kaybı neredeyse hiç düşürmez.
- **Uzamsal ilişki.** "Kedi masanın solunda" ile "kedi masanın sağında" aynı nesneleri anar. Rastgele batch'te ikisi birlikte negatif olarak nadiren çıkar. Görüntü kodlayıcı "sol/sağ" bilgisini koruma baskısı görmez.
- **Sözcük torbası (bag-of-words) davranışı.** Bir metin kodlayıcı sözcüklerin sırasını görmezden gelse bile, batch'teki altyazıları ayırt edebilir: rastgele iki altyazı neredeyse her zaman farklı sözcükler içerir. Sırayı kodlamak kaybı düşürmez; kodlayıcı sıraya duyarsızlaşabilir. CLIP makalesi de ilk denemelerinde sözcük torbası tahmin eden bir temelin, altyazıyı tam üreten modelden üç kat verimli öğrendiğini raporlar (§2.3, Şekil 2): kayıp, "hangi sözcükler var" bilgisiyle büyük ölçüde çözülebilir. Bu davranış sonradan ayrıca ölçülmüştür (Yuksekgonul ve ark. 2023, "When and Why Vision-Language Models Behave like Bags-of-Words"; kaynak listesinde değildir).
- **Çare yönü.** Sert negatifleri batch'e bilinçli koymak (sözcük sırası değiştirilmiş altyazılar) ya da üretken bir kayıp eklemek. SigLIP 2'nin altyazı kaybı ve BLIP-2'nin ITM/ITG kayıpları (Ders 0029) bu yöndedir.

### Elle örnek

*B* = 3, *d* = 2. Gömmeler zaten birim vektör:

- Görüntüler: *x*₁ = (1; 0), *x*₂ = (0; 1), *x*₃ = (0,6; 0,8).
- Metinler: *y*₁ = (0,8; 0,6), *y*₂ = (0; 1), *y*₃ = (0,6; 0,8).

#### A. Benzerlik matrisi

*s*ᵢⱼ = *x*ᵢᵀ*y*ⱼ. Örnek: *s*₃₁ = 0,6·0,8 + 0,8·0,6 = 0,96.

![Formül: S = \begin{pmatrix} 0{,}8 & 0 & 0{,}6\\ 0{,}6 & 1 & 0{,}8\\ 0{,}96 & 0{,}8 & 1\end{pmatrix}](gorsel/k1-form-06.png)

Dikkat: *s*₃₁ = 0,96, *s*₁₁ = 0,8'den büyüktür. Metin 1 için görüntü 3 doğru görüntüden daha benzerdir. Satır yönünde sorun yok (satır 1'in en büyüğü köşegen); sütun yönünde var.

#### B. CLIP kaybı (*t* = 2)

![Türetme kartı: B. CLIP kaybı (t = 2)](gorsel/k1-tur-12.png)

*Türetme kartı: B. CLIP kaybı (t = 2) (adımlar numaralı).*

#### C. SigLIP kaybı (*t* = 10, *b* = −7)

![Türetme kartı: C. SigLIP kaybı (t = 10, b = −7)](gorsel/k1-tur-13.png)

*Türetme kartı: C. SigLIP kaybı (t = 10, b = −7) (adımlar numaralı).*

Kodun 1. bölümü her ara sonucu aynı değerlerle yazar; elle hesap ile kayıp fonksiyonları arasındaki fark CLIP'te 0, SigLIP'te 8,88×10⁻¹⁶'dır.

#### D. Sapma için kâğıt hesabı

*B* = 1024, *s* = 0. *b* = 0: *L* = 1024 ln 2 = 709,78; *dL*/*db* = 512 − 1 = 511. *b* = −10: *σ*(−10) = 4,540×10⁻⁵. *L* = ln(1 + *e*¹⁰) + 1023 ln(1 + *e*⁻¹⁰) = 10,0000454 + 1023·4,540×10⁻⁵ = 10,0465; *dL*/*db* = 1024·4,540×10⁻⁵ − 1 = −0,9535. En iyi sabit: *b*\* = −ln 1023 = −6,93.

### Kod: sıfırdan

Dosya: `asama-7/kod/0028_clip_siglip_kayip.py`. GPU kilidi ve bellek kapısı için `araclar/gpu_calistir.py` ile çalışır. Tohum sabit. Doğrulamalar float64 ile CPU'da, ölçümler fp32 ile GPU'da yapılır (TF32 kapalı). Yedi bölüm:

1. Elle örnek: *S*, *P*, *Q*, *G* ve SigLIP hücre kayıpları.
2. Gradyan: elle türetilen formül (Bölüm 3, 8 ve normalizasyon Jacobian'ı) ile autograd; autograd ile merkezi sonlu fark; `gradcheck`.
3. ln *B* başlangıcı, *t*'nin alt sınırı ve yalnız *t*′ eğitilince *t*'nin sürekli büyümesi.
4. Sapma: başlangıç kaybı, *dL*/*db*, en iyi *b* ile −ln(*B* − 1).
5. Parçalı sigmoid kaybı ile tam kayıp: değer ve gradyan eşitliği.
6. Dağıtık iletişim ve bellek hesabı.
7. Bellek ve süre: *B* = 32 ile 4096 arası (müfredatın 32-1024 aralığı ve *B*² eğilimini görmek için iki ek nokta).

Satır satır önemli noktalar:

- `F.normalize(x, dim=-1)`: her satırı L2 normuna böler (Bölüm 1). Kayıplar ham gömme alır; böylece gradyan normalizasyondan da geçer.
- `logit = t_us.exp() * (x @ y.T)`: `Λ = e^(t′) XY^T`. `t_us` *t*′'dir.
- `F.cross_entropy(logit, etiket)` satır softmax'ının çapraz entropisini ortalar: `L_I`. `logit.T` ile aynı çağrı `L_T`'yi verir. Logsumexp kararlılığını PyTorch kendisi sağlar.
- `z = 2 * eye - 1`: Algoritma 1'in `labels`'ı. `-F.logsigmoid(z * logit).sum() / B`: `L_(SigLIP)`. `logsigmoid`, büyük negatif girdide ln *σ*(*u*) ≈ *u*'yu taşmadan verir.
- `SigmoidParcali.forward`: dış döngü cihaz *k* (toplam A), iç döngü halka adımı (toplam B); `j = (k + adim) % D` komşu cihazın metin bloğu. `adim == 0` yerel bloktur; köşegeni pozitiftir. Diğer bloklar yalnız negatiftir (`z = -1`).
- `SigmoidParcali.backward`: blokları yeniden hesaplar; `G = (sigmoid(logit) - hedef) / B` Bölüm 8'in gradyanıdır. `dx += t * G @ yj`, `dy += t * G.T @ xk`, `dt_us += t * (G * s).sum()`, `db += G.sum()`. İleri geçiş blok saklamaz: ek bellek *p*² ile büyür.
- `sayisal_gradyan`: her elemanı ±*h* (*h* = 10⁻⁶) oynatır, (*f*₊ − *f*₋)/2*h* alır. Hata *O*(*h*²) kesme + *O*(*ε*/*h*) yuvarlama; float64'te 10⁻⁹ mertebesi beklenir.
- Ölçüm: `reset_peak_memory_stats` ve `max_memory_allocated - taban` yalnız kayıp hesabının ek belleğini verir (girdiler hariç). Süre CUDA olaylarıyla, 30 çalıştırmanın ortancası; 5 ısınma çalıştırması önce gelir.

Çalıştırma (depo kökünden; GPU kuralı gereği kilitli çalıştırıcıyla). Betik çıktıyı `asama-7/kod/cikti/0028_cikti.txt` dosyasına ve iki şekli (`0028_bellek_sure.png`, `0028_sapma.png`) aynı klasöre kendisi yazar:

```
asama-7\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-7\.venv-gpu\Scripts\python.exe asama-7\kod\0028_clip_siglip_kayip.py
```

Ortam: Python 3.12.10, torch 2.15.0+cu132, GPU RTX 5070 Ti (çıktının ilk satırı). Yalnız bölüm 5 (ikinci çift) ve bölüm 7 GPU kullanır; kalanı CPU'da float64 çalışır.

#### İki kayıp (`clip_kaybi`, `siglip_kaybi`)

```
def clip_kaybi(x, y, t_us):
    """Simetrik kontrastif kayıp (CLIP Şekil 3; SigLIP §3.1).
    x, y: (B, d) ham gömmeler; t_us = t' (t = e^{t'}, logit ölçeği)."""
    x = F.normalize(x, dim=-1)                         # L2 normalizasyon: ||x_i|| = 1
    y = F.normalize(y, dim=-1)
    logit = t_us.exp() * (x @ y.T)                     # (B, B): logit_ij = t x_i^T y_j
    etiket = torch.arange(x.shape[0], device=x.device)  # doğru eş köşegende
    L_I = F.cross_entropy(logit, etiket)               # satır softmax'ı: görüntü -> metin
    L_T = F.cross_entropy(logit.T, etiket)             # sütun softmax'ı: metin -> görüntü
    return (L_I + L_T) / 2


def siglip_kaybi(x, y, t_us, b):
    """Sigmoid kaybı (SigLIP Algoritma 1): -(1/B) sum_ij ln sigma(z_ij (t x_i^T y_j + b))."""
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    B = x.shape[0]
    logit = t_us.exp() * (x @ y.T) + b
    z = 2 * torch.eye(B, device=x.device, dtype=x.dtype) - 1   # köşegen +1, geri kalan -1
    return -F.logsigmoid(z * logit).sum() / B
```

#### Parçalı sigmoid kaybı (elle yazılmış geri geçiş)

```
class SigmoidParcali(torch.autograd.Function):
    """Parçalı sigmoid kaybı. Girdiler zaten normalize. Bellekte bir anda yalnız (p x p) blok durur.
    Geri geçiş, ileri geçişte saklanmayan blokları yeniden hesaplar (Bölüm 10'daki gradyan)."""

    @staticmethod
    def forward(ctx, xn, yn, t_us, b, p):
        B = xn.shape[0]
        D = B // p                                     # "cihaz" sayısı; her cihazda p çift
        t = t_us.exp()
        toplam = xn.new_zeros(())
        for k in range(D):                             # A: her cihaz k (yerel görüntüler)
            xk = xn[k * p:(k + 1) * p]
            for adim in range(D):                      # B: metinler halka boyunca kayar
                j = (k + adim) % D
                logit = t * (xk @ yn[j * p:(j + 1) * p].T) + b
                if adim == 0:                          # yerel blok: köşegen pozitif
                    z = 2 * torch.eye(p, device=xn.device, dtype=xn.dtype) - 1
                else:                                  # komşu blok: hepsi negatif
                    z = -torch.ones_like(logit)
                toplam = toplam - F.logsigmoid(z * logit).sum()   # C: blok kaybı
        ctx.save_for_backward(xn, yn, t_us, b)
        ctx.p = p
        return toplam / B

    @staticmethod
    def backward(ctx, g):
        xn, yn, t_us, b = ctx.saved_tensors
        p = ctx.p
        B = xn.shape[0]
        D = B // p
        t = t_us.exp()
        dx = torch.zeros_like(xn)
        dy = torch.zeros_like(yn)
        dt_us = xn.new_zeros(())
        db = xn.new_zeros(())
        for k in range(D):
            xk = xn[k * p:(k + 1) * p]
            for adim in range(D):
                j = (k + adim) % D
                yj = yn[j * p:(j + 1) * p]
                s = xk @ yj.T
                hedef = torch.eye(p, device=xn.device, dtype=xn.dtype) if adim == 0 \
                    else torch.zeros(p, p, device=xn.device, dtype=xn.dtype)
                G = (torch.sigmoid(t * s + b) - hedef) / B     # dL/dlogit = (sigma - y01)/B
                dx[k * p:(k + 1) * p] += t * (G @ yj)          # dL/dx_i = t sum_j G_ij y_j
                dy[j * p:(j + 1) * p] += t * (G.T @ xk)        # dL/dy_j = t sum_i G_ij x_i
                dt_us += t * (G * s).sum()                      # dL/dt' = t sum G_ij s_ij
                db += G.sum()                                   # dL/db = sum G_ij
        return g * dx, g * dy, g * dt_us, g * db, None
```

#### Merkezi sonlu fark

```
def sayisal_gradyan(f, girdiler, h=1e-6):
    """Merkezi sonlu fark: (f(θ+h) - f(θ-h)) / 2h, her eleman için."""
    sonuc = []
    for g in girdiler:
        gr = torch.zeros_like(g)
        duz = g.data.view(-1)
        for i in range(duz.numel()):
            eski = duz[i].item()
            duz[i] = eski + h
            fa = f().item()
            duz[i] = eski - h
            fe = f().item()
            duz[i] = eski
            gr.view(-1)[i] = (fa - fe) / (2 * h)
        sonuc.append(gr)
    return sonuc
```

Çıktı (`kod/cikti/0028_cikti.txt`, son çalıştırma):

```
Python 3.12.10, torch 2.15.0+cu132, aygıt NVIDIA GeForce RTX 5070 Ti

=== 1. Elle örnek: B = 3, d = 2 ===
S = X Y^T =
 [[0.8  0.   0.6 ]
 [0.6  1.   0.8 ]
 [0.96 0.8  1.  ]]
satır softmax P =
 [[0.5341 0.1078 0.358 ]
 [0.212  0.4718 0.3162]
 [0.3559 0.2585 0.3856]]
sütun softmax Q =
 [[0.3281 0.075  0.212 ]
 [0.22   0.5538 0.3162]
 [0.4519 0.3712 0.4718]]
satır kayıpları  -ln P_ii = [0.6271 0.7513 0.953 ]  ortalama 0.7771
sütun kayıpları  -ln Q_ii = [1.1143 0.5909 0.7513]  ortalama 0.8188
CLIP kaybı (elle) = 0.7980; clip_kaybi = 0.7980; ln 3 = 1.0986
elle CLIP ile clip_kaybi farkı: 0.00e+00 (eşik 1e-12) GEÇTİ
dL/dlogit = (P - I + Q - I)/(2B) =
 [[-0.1896  0.0305  0.095 ]
 [ 0.072  -0.1624  0.1054]
 [ 0.1346  0.105  -0.1904]]
dL/dt' = t sum G*S = -0.2136
SigLIP logit = 10.0 S + (-7.0) =
 [[ 1.  -7.  -1. ]
 [-1.   3.   1. ]
 [ 2.6  1.   3. ]]
L_ij = -ln sigma(z_ij logit_ij) =
 [[3.1330e-01 9.0000e-04 3.1330e-01]
 [3.1330e-01 4.8600e-02 1.3133e+00]
 [2.6716e+00 1.3133e+00 4.8600e-02]]
SigLIP kaybı (elle) = 2.1120; siglip_kaybi = 2.1120
elle SigLIP ile siglip_kaybi farkı: 8.88e-16 (eşik 1e-12) GEÇTİ

=== 2. Gradyan: türetilen formül, autograd ve sonlu fark (float64) ===
CLIP: elle türetilen gradyan - autograd: 2.78e-16 (eşik 1e-12) GEÇTİ
CLIP: sonlu fark - autograd: 2.04e-09 (eşik 1e-08) GEÇTİ
SigLIP: elle türetilen gradyan - autograd: 1.67e-16 (eşik 1e-12) GEÇTİ
SigLIP: sonlu fark - autograd: 1.91e-09 (eşik 1e-08) GEÇTİ
torch.autograd.gradcheck (iki kayıp): True

=== 3. Rastgele başlangıçta kayıp = ln B; logit ölçeğinin alt sınırı ===
B =     32: S hepsi eşitken CLIP kaybı = 3.4657, ln B = 3.4657
B =   1024: S hepsi eşitken CLIP kaybı = 6.9315, ln B = 6.9315
B =   4096: S hepsi eşitken CLIP kaybı = 8.3178, ln B = 8.3178
B = 32768, t =   1.000: satır kaybının alt sınırı ln(1 + (B-1) e^(-2t)) = 8.397e+00
B = 32768, t =  14.286: satır kaybının alt sınırı ln(1 + (B-1) e^(-2t)) = 1.279e-08
B = 32768, t = 100.000: satır kaybının alt sınırı ln(1 + (B-1) e^(-2t)) = 4.535e-83
köşegen her satırın en büyüğü mü: True, her sütunun: True
adım   0: t =  14.286, kayıp = 0.00109, dL/dt' = -0.00934
adım  50: t =  28.106, kayıp = 0.00000, dL/dt' = -0.00001
adım 100: t =  28.831, kayıp = 0.00000, dL/dt' = -0.00001
adım 200: t =  29.907, kayıp = 0.00000, dL/dt' = -0.00001
adım 300: t =  30.872, kayıp = 0.00000, dL/dt' = -0.00000

=== 4. SigLIP sapması: başlangıç kaybı ve dL/db (S = 0 varsayımı, t = 10) ===
B =    16, b =   0.0: kayıp =      11.0904, dL/db =      +7.0000
B =    16, b = -10.0: kayıp =      10.0007, dL/db =      -0.9993
         en iyi sabit b* = -ln(B-1) = -2.7081
B =  1024, b =   0.0: kayıp =     709.7827, dL/db =    +511.0000
B =  1024, b = -10.0: kayıp =      10.0465, dL/db =      -0.9535
         en iyi sabit b* = -ln(B-1) = -6.9305
B = 16384, b =   0.0: kayıp =   11356.5234, dL/db =   +8191.0000
B = 16384, b = -10.0: kayıp =      10.7438, dL/db =      -0.2562
         en iyi sabit b* = -ln(B-1) = -9.7040
rastgele gömme, B = 1024, d = 512, t = 10: ızgarada en iyi b = -7.05, dL/db = 0 kökü = -7.028, S = 0 kuramı -ln(B-1) = -6.930
S dağılımı kökü -0.098 kaydırır (t·std(S) = 0.442)
|b_ızgara - b_kök|: 2.20e-02 (eşik 3e-02) GEÇTİ

=== 5. Parçalı sigmoid kaybı ile tam kaybın eşitliği ===
float64, B = 24, parça p = 4 (D = 6): tam = 10.2972352195, parçalı = 10.2972352195
  |kayıp farkı| / kayıp: 0.00e+00 (eşik 1e-12) GEÇTİ
  en büyük gradyan farkı / en büyük gradyan: 6.29e-16 (eşik 1e-11) GEÇTİ
float32, B = 1024, parça p = 128 (D = 8): tam = 10.0746173859, parçalı = 10.0746173859
  |kayıp farkı| / kayıp: 0.00e+00 (eşik 1e-05) GEÇTİ
  en büyük gradyan farkı / en büyük gradyan: 5.68e-07 (eşik 1e-04) GEÇTİ
parçalı kaybın elle yazılan geri geçişi, gradcheck: True

=== 6. Dağıtık eğitim: cihaz başına iletişim ve logit belleği (hesap) ===
B = 32768, d = 512, D = 256 cihaz, cihaz başına b = 128
CLIP   : alınan gömme = 2(D-1)bd·2 bayt = 66,846,720 B; logit bloğu b×B·4 = 16,777,216 B
SigLIP : alınan gömme =  (D-1)bd·2 bayt = 33,423,360 B; logit bloğu b×b·4 = 65,536 B
Tek cihazda tam B×B fp32 matris: 4,294,967,296 B

=== 7. Bellek ve süre (fp32, d = 512, ileri + geri, GPU) ===
    B |  CLIP MB     ms | SigLIP MB     ms | parçalı MB     ms
   32 |    32.26  2.136 |     32.26  2.578 |      32.33  3.386
   64 |    32.52  3.046 |     32.52  2.553 |      32.68  2.881
  128 |    33.07  2.905 |     33.07  3.184 |      33.44  2.774
  256 |    34.26  2.367 |     34.26  2.450 |      34.44  7.636
  512 |    37.01  1.875 |     37.01  2.396 |      36.45 19.138
 1024 |    44.02  1.868 |     44.02  2.489 |      40.46 53.788
 2048 |    88.05  2.299 |     88.03  2.389 |      48.47 236.444
 4096 |   336.10  7.687 |    336.06  6.663 |      64.50 815.662
CLIP ek belleği, B 1024 -> 4096 (4 kat): 7.64 kat (B² için 16)
tepe GPU belleği (bütün betik): 0.439 GB
```

Okuma:

- Bölüm 4: *S* = 0 için en iyi sabit sapma tam olarak −ln(*B* − 1)'dir. Rastgele gömmede *S* sıfırın etrafında yayılır (*t*·std(*S*) = 0,442). *σ* negatif *b*'de konvekstir, bu yüzden E[σ(tS+b)] > σ(b) olur ve en iyi *b* −ln(*B* − 1) = −6,93'ten aşağı kayar: *dL*/*db* = 0 kökü −7,03, ızgara −7,05. Kod ızgarayı bu kökle karşılaştırır (fark 0,022, ızgara adımının yarısından küçük); −ln(*B* − 1) ile değil.
- Bölüm 7: *B* 1024'ten 4096'ya çıkınca CLIP'in ek belleği 7,64 kat artar (*B*² için 16). Küçük *B*'de sabit bir taban (yaklaşık 32 MB) baskındır; eğri büyük *B*'de *B*²'ye yaklaşır. *B* = 4096: CLIP 336 MB, parçalı SigLIP 64,5 MB. Parçalı hesap tek GPU'da yavaştır (815 ms).

![CLIP, SigLIP ve parçalı SigLIP kayıplarının batch boyutuna göre ek belleği ve süresi](gorsel/k1-sek-04.png)

*Şekil 4. Sol: kayıp hesabının ek belleği (log-log). Noktalı çizgi *B*² eğimi. CLIP ve tam SigLIP *B*² ile büyür; parçalı SigLIP *p* = 128 blokla sınırlı kalır. Sağ: ileri + geri süre. Küçük *B*'de süre çekirdek başlatma maliyetidir; parçalı hesabın Python döngüsü *D*² blok başlattığı için tek GPU'da yavaştır. Kazancı dağıtık eğitimde, belleğin sınır olduğu yerdedir.*

### Sık yapılan hatalar

**Hata 1: Normalize etmeyi unutmak.** Belirti: kayıp hızla düşer ama sıfır atış doğruluğu düşük kalır; logitler binlere çıkar, fp16'da taşar. Neden: model normları büyüterek kaybı düşürür (Bölüm 1). Düzeltme: iki gömmeyi de `F.normalize` ile birim küreye koy; ölçeği yalnız *t* taşısın.

**Hata 2: t'yi doğrudan ya da sınırsız öğrenmek.** Belirti: *t* negatif olur ya da yüzlerce, binlerce olur; kayıp sıçrar. Neden: *t* log-parametresiz eğitilir ya da kırpılmaz; doğru sıralanmış batch'te ∂ L/∂ t' < 0 olduğundan *t* durmadan büyür (Bölüm 4). Düzeltme: `t = e^(t′)`, her adımdan sonra `t'.clamp_(max=math.log(100))`. Ağırlık sönümünü *t*′'ye ve SigLIP'in *b*'sine uygulama.

**Hata 3: Dağıtık eğitimde yalnız yerel negatifleri kullanmak.** Belirti: 256 cihazda batch 32 k sanılır ama model 128'lik batch gibi öğrenir; ln *B* tavanı ln 128 = 4,85'tir. Neden: gömmeler all-gather ile toplanmaz; her cihaz kendi *p*×*p* matrisinde softmax alır. Ya da toplanır ama gradyansız toplanır; uzak gömmelere gradyan dönmez. Düzeltme: gradyanlı all-gather (ya da SigLIP'in halka kaydırması) ve kaybın küresel *B* ile normalleştirilmesi.

**Hata 4: SigLIP sapmasının işaretini ya da başlangıcını karıştırmak.** Belirti: ilk yüzlerce adımda kayıp çok yüksek, gradyanlar büyük; sonuç birkaç puan kötü. Neden: *b* = 0 ile başlamak (*dL*/*db* = *B*/2 − 1) ya da makale denklemindeki −*b* biçimini Algoritma 1'in +*b* başlangıcıyla birleştirmek (*b* = −10 logitleri +10 kaydırır). Düzeltme: ℓ = *t* *x*ᵀ*y* + *b*, *b* = −10, *t*′ = ln 10.

**Hata 5: SigLIP kaybını B² ile bölmek.** Belirti: aynı öğrenme oranıyla eğitim çok yavaş; batch büyüdükçe daha da yavaşlar. Neden: ortalama *B*² hücre üzerinden alınınca gradyan *B* kat küçülür. Düzeltme: Algoritma 1'deki gibi toplamı *B*'ye böl. Ölçüt değiştirildiyse öğrenme oranını ona göre ayarla.

**Hata 6: Etiketleri yerel indisle kurmak.** Belirti: dağıtık CLIP'te kayıp ln *B* civarında takılır. Neden: cihaz *k*'de yerel görüntü *i*'nin doğru metni toplanmış matriste *i* değil *kp* + *i*. sütundadır. Düzeltme: `etiket = arange(p) + rank * p`.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Eğitilmemiş bir CLIP modelinde bütün benzerlikler eşittir. *B* = 4096 iken başlangıç kaybı kaçtır?

a) 0

b) ln 2 = 0,693

c) ln 4096 = 8,318

d) 4096 ln 2 = 2839

**Soru 2.** CLIP'te logit ölçeği neden 100'de kırpılır?

a) Eşler doğru sıralandığında ∂ L/∂ t' < 0 olur; *t* sınırsız büyür ve eğitim kararsızlaşır

b) t > 100 olunca kayıp negatif olur

c) t > 100 olunca kosinüs benzerliği 1'i geçer

d) *t* ağırlık sönümüyle küçülmesin diye

**Soru 3.** SigLIP'te *s*ᵢⱼ = 0 varsayımıyla en iyi sabit sapma *b*\* nedir? *B* = 16 384 için değeri yaklaşık kaçtır?

a) *b*\* = 0

b) *b*\* = −ln 2, yaklaşık −0,69

c) *b*\* = −*B*, yaklaşık −16 384

d) *b*\* = −ln(*B* − 1), yaklaşık −9,70

**Soru 4.** *D* cihaz, cihaz başına *p* çift. Bir adımın kayıp hesabında cihaz başına logit belleği CLIP'te ve parçalı SigLIP'te nasıl ölçeklenir?

a) İkisi de *B*²

b) CLIP *p*×*B*, SigLIP *p*×*p*

c) CLIP *p*×*p*, SigLIP *p*×*B*

d) İkisi de *p*×*p*

**Soru 5.** Kontrastif eğitilmiş bir model "köpek kedinin üstünde" ile "kedi köpeğin üstünde"yi neden zor ayırt eder?

a) Metin kodlayıcı maskeli öz-dikkat kullanır, sırayı göremez

b) L2 normalizasyon sıra bilgisini siler

c) Rastgele batch'te böyle iki altyazı nadiren birlikte negatif olur; sırayı kodlamak kaybı düşürmez

d) Sigmoid kaybı çiftleri bağımsız puanlar

### Kendin yap

1. ***B* = 2 için kapalı biçim.** *B* = 2, Δ₁ = *s*₁₁ − *s*₁₂. Satır 1'in kaybını *t* ve Δ₁ cinsinden yaz. *t* = 14,29 ve Δ₁ = 0,2 için hesapla. *t* = 100 için ne olur? **Cevap:** `−ln P_11 = ln(1 + e^(−tΔ_1))` (Önerme 1'in ilk adımı, tek negatifle). *t*Δ₁ = 2,858: ln(1 + 0,0574) = 0,0558. *t* = 100: ln(1 + *e*⁻²⁰) = 2,06×10⁻⁹. Kayıp ikili lojistik kayıptır: *B* = 2'de softmax ve sigmoid aynı biçime yaklaşır (sapma hariç).
2. **32 k batch için sapma.** *B* = 32 768. *b*\*'ı ve *L*(*b*\*)'ı hesapla. *b* = −10'daki *dL*/*db* nedir? İşareti ne söyler? **Cevap:** *b*\* = −ln 32 767 = −10,397. *L*(*b*\*) = ln 32 768 + 32 767 ln(32768/32767) = 10,397 + 1,000 = 11,397. *dL*/*db* = 32 768·*σ*(−10) − 1 = 32 768·4,540×10⁻⁵ − 1 = 0,488. Pozitif: gradyan inişi *b*'yi biraz azaltır, −10,4'e doğru. Düzeltme küçüktür; aşırı düzeltme yoktur.
3. **Parçalı CLIP.** `SigmoidParcali`'yi örnek alarak CLIP kaybını *p*×*p* bloklarla hesaplayan bir fonksiyon yaz. İpucu: her satır ve her sütun için çalışan maksimum *m* ve toplam *c* tut; yeni blokta *m*′ = max(*m*, max blok), `c′ = c e^(m−m′) + Σ e^(ℓ−m′)`. Sonuç `clip_kaybi` ile 10⁻¹² içinde eşit olmalı. **Cevap:** Satır *i* için lseᵢ = *m*ᵢ + ln *c*ᵢ; sütun için aynısı. `L = (1/2B) Σ_i (2·(−ℓ_ii) + lse_i^(satır) + lse_i^(sütun))`. Bellek *p*² + 4*B* sayı. Ama dağıtıkta satır istatistiği için her cihaz yine bütün metinleri görmelidir; sütun istatistikleri de cihazlar arasında birleştirilmelidir. Sigmoid'de bu ikinci iletişim yoktur. Ders 0014'teki çevrimiçi softmax aynı hiledir.

**Medium yazısı fikri.** Başlık: "CLIP'ten SigLIP'e: bir softmax'ı silmek neden 32 k batch kazandırır?". Üç şekil: (1) Şekil 1'deki satır/sütun ve hücre görünümü, (2) Şekil 2'deki sapma eğrisi ve −ln(*B* − 1), (3) Şekil 4'teki bellek eğimleri.

## Konu 2: BLIP-2: Q-Former ile görüntüyü dil modeline bağlamak

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0028).** *B* çiftlik bir batch'te CLIP'in simetrik kontrastif kaybı nasıl yazılır? Logit ölçeği *t* neyi değiştirir?

**Soru 2 (Ders 0004).** Nedensel maske dikkat skoruna nasıl uygulanır? Maskeli bir hücrenin softmax ağırlığı kaç olur?

**Soru 3 (Ders 0018).** SFT'de kayıp neden yalnız asistan token'larında hesaplanır? Etiket nasıl işaretlenir?

### Neden gerekli

Görü-dil ön eğitimi (vision-language pre-training, VLP) uçtan uca yapılırsa pahalıdır. Görü kodlayıcı da dil modeli de eğitilir. Model büyüdükçe maliyet hızla artar. Öte yandan iki güçlü hazır parça vardır: önceden eğitilmiş bir görü kodlayıcı (ör. CLIP ya da EVA-CLIP'in ViT'si) ve önceden eğitilmiş bir büyük dil modeli (LLM). BLIP-2'nin sorusu şudur: ikisini de **dondurup** yalnız aradaki küçük bir köprüyü eğitsek yeter mi?

- **Hesap ve bellek.** Donmuş parçaların gradyanı ve eniyileyici durumu tutulmaz. BLIP-2 ViT-g + OPT-2.7B'de 3,8 milyar parametrenin yalnız 107 milyonu eğitilir (makale Tablo 2).
- **Felaket unutma (catastrophic forgetting).** Dil modeli dondurulunca dil yeteneği bozulmaz. Görüntüye bağlanan bilgi yalnız köprüden gelir.
- **Bağlam maliyeti.** Dil modeline verilen her görsel token, ön doldurma (prefill) hesabına ve KV önbelleğe eklenir. ViT-g bir görüntüden 257 vektör üretir. BLIP-2 bunu 32 vektöre indirir.
- **Sonraki dersler.** Ders 0030'da LLaVA köprüyü bir MLP ile kurar ve 576 görsel token kullanır. İki tasarımın karşılaştırması 32 token'ın bedelini anlamayı gerektirir.

Gösterim: *K* sorgu sayısı (BLIP-2'de 32), *T* metin token sayısı, *B* batch boyutu, *N*ᵥ görü kodlayıcının çıktı vektör sayısı (ViT-g'de 257), *d*ᵥ görü boyutu (ViT-g'de 1408), `d_q` Q-Former boyutu (768), *d* dil modelinin gizli boyutu (OPT-2.7B'de 2560), *M* katman sayısı, *t* logit ölçeği (ters sıcaklık, Ders 0028 ile aynı). Vektörler satır vektörüdür: *y* = *xW*. Kayıp *L* ile yazılır.

### Sezgi

Görü kodlayıcıyı bir fotoğrafçı, dil modelini de görmeyen ama çok iyi konuşan bir yazar gibi düşün. Fotoğrafçı 257 parçalık ayrıntılı bir rapor verir. Yazar bu raporun dilini bilmez. Araya 32 kişilik bir **muhabir ekibi** koyarız. Her muhabir sabit bir soru taşır (öğrenilebilir sorgu). Muhabirler fotoğrafçının raporuna bakar (çapraz dikkat), birbiriyle konuşur (öz-dikkat) ve 32 kısa not yazar. Bir çevirmen (doğrusal izdüşüm) notları yazarın diline çevirir. Yazar notları cümlenin başında okur ve metni sürdürür.

- Muhabir sayısı sabittir. Görüntü büyüse de not sayısı 32'dir. Bu bir **bilgi darboğazı (information bottleneck)**dır.
- Muhabirlere önce metinle ilgili olanı seçmeyi öğretiriz (birinci aşama: üç kayıp). Sonra notları yazara okutup yazarın doğru metni üretmesini sağlarız (ikinci aşama).
- Fotoğrafçı ve yazar hiç değişmez. Yalnız muhabirler ve çevirmen eğitilir.

![BLIP-2 genel yapısı: donmuş görü kodlayıcı, Q-Former, doğrusal izdüşüm ve donmuş dil modeli](gorsel/k2-sek-01.png)

*Şekil 1. BLIP-2'nin ikinci aşamadaki yapısı (makale Şekil 3, üst). Donmuş ViT-g 257 vektör verir. Q-Former 32 sorguyla bunları 32 vektöre sıkıştırır. FC katmanı bunları dil modelinin gömme boyutuna taşır. Dil modeli bu 32 vektörü metnin önüne eklenmiş token gömmeleri gibi okur. Şekil boyutları bu derste kullanılan Salesforce/blip2-opt-2.7b modelinden alınmıştır.*

### Matematik: adım adım

#### 1. Donmuş kodlayıcı + donmuş dil modeli: eğitim maliyeti

Parçalar: görü kodlayıcı *E*ᵥ (*P*ᵥ parametre), köprü *Q* (`P_q`), dil modeli *G* (`P_g`). Eğitimde bir parametrenin bellek bedeli, karışık duyarlıkta AdamW ile yaklaşık 16 bayttır: ağırlık, gradyan ve iki moment (Ders 0018'deki hesap). Donmuş parametre yalnız ağırlık olarak durur (fp16'da 2 bayt) ve gradyan almaz.

![Türetme kartı: 1. Donmuş kodlayıcı + donmuş dil modeli: eğitim maliyeti](gorsel/k2-tur-01.png)

*Türetme kartı: Donmuş kodlayıcı + donmuş dil modeli: eğitim maliyeti (adımlar numaralı, sonuç kutusu en altta).*

#### 2. Görsel token sayısı ve bağlam maliyeti

Görsel token, dil modelinin girdisinde metin token'ı gibi bir konum kaplar. *n* görsel token için:

![Türetme kartı: 2. Görsel token sayısı ve bağlam maliyeti](gorsel/k2-tur-02.png)

*Türetme kartı: Görsel token sayısı ve bağlam maliyeti (adımlar numaralı).*

Görüntü başına sabit ve küçük token sayısı, çok görüntülü sohbette ve uzun metinde bağlamı korur. Bedeli Bölüm 11'de.

#### 3. Q-Former'ın yapısı (§3.1)

Q-Former, aynı öz-dikkat katmanlarını paylaşan iki alt dönüştürücüden oluşur:

- **Görüntü dönüştürücüsü.** Girdisi *K* = 32 öğrenilebilir sorgu vektörüdür: `Q_0 ∈ ℝ^(K×d_q)`, `d_q = 768`. Sorgular model parametresidir.
- **Metin dönüştürücüsü.** Girdisi metin token'larının gömmesidir. Hem metin kodlayıcı hem metin kod çözücü olarak çalışır; rolünü dikkat maskesi belirler.

Bir katmanın hesabı (*l* = 1, …, 12). `H^((l−1)) = [H_Q; H_T] ∈ ℝ^((K+T)×d_q)` birleşik dizidir:

![Türetme kartı: 3. Q-Former'ın yapısı (§3.1)](gorsel/k2-tur-03.png)

*Türetme kartı: Q-Former'ın yapısı (§3.1) (adımlar numaralı).*

Çıkış `Z = H_Q^((12)) ∈ ℝ^(32×768)`'dir. ViT-L/14'ün çıktısı 257×1024'tür (§3.1). Sayı oranı 257·1024/32·768 = 10,7; ViT-g için 257·1408/32·768 = 14,7. *Z*'nin boyu girdi çözünürlüğünden bağımsızdır: daha büyük görüntü *N*ᵥ'yi büyütür, *K*'yı değiştirmez.

Bu yapı, Aşama 5, Ders 0019'daki DETR'in nesne sorgularına benzer: sabit sayıda öğrenilebilir vektör, çapraz dikkatle görüntüden okur. Farkı, sorguların bir nesneyi değil metinle ilgili görsel bilgiyi toplamasıdır.

![Q-Former katmanının içi: ortak öz-dikkat, sorgular için çapraz dikkat, iki ayrı FFN](gorsel/k2-sek-02.png)

*Şekil 2. Bir Q-Former katmanı (makale Şekil 2, sol). Sorgular ve metin aynı öz-dikkat katmanını paylaşır; aralarındaki etkileşimi maske belirler. Görüntüye yalnız sorgular bakar (çapraz dikkat). Metin görsel bilgiyi ancak öz-dikkatte sorgular üzerinden alabilir. Artık bağlantılar ve LayerNorm çizilmedi.*

#### 4. Üç dikkat maskesi

Birleşik dizide ilk *K* konum sorgu (kümesi 𝒬), sonraki *T* konum metindir (`T_1, …, T_T`). İzin matrisi *P* ∈ {0, 1}⁽ᴷ⁺ᵀ⁾ˣ⁽ᴷ⁺ᵀ⁾: *P*ᵢⱼ = 1 ise *i*. konum *j*. konuma bakabilir. Eklenen maske *A*ᵢⱼ = 0 (*P*ᵢⱼ = 1) ya da −∞ (*P*ᵢⱼ = 0). Üç maske (makale Şekil 2, sağ):

![Türetme kartı: 4. Üç dikkat maskesi](gorsel/k2-tur-04.png)

*Türetme kartı: Üç dikkat maskesi (adımlar numaralı).*

![K=2 sorgu ve T=3 metin için üç dikkat maskesi](gorsel/k2-sek-03.png)

*Şekil 3. *K* = 2 sorgu, *T* = 3 metin token'ı için üç maske. Satır bakan konum, sütun bakılan konum. Turuncu çizgiler sorgu ve metin bloklarını ayırır. ITC'de çapraz bloklar kapalı; ITM'de hepsi açık; ITG'de sorgu satırları metne kapalı, metin satırları sorgulara açık ve metin bloğu alt üçgen.*

**Bağımlılık lemması.** Maskenin "neye sızar" sorusunu kesin cevaplamak için şu lemmayı kullanırız.

*Varsayımlar.* (i) Her katmanda konum *i*'nin çıkışı yalnız *N*(*i*) = {*j*: *P*ᵢⱼ = 1} konumlarının o katmana girişine, kendi girişine ve (yalnız sorgu ise) *X*'e bağlıdır. Öz-dikkat bunu sağlar: yasak sütunun ağırlığı tam 0'dır. FFN, LayerNorm ve artık bağlantı konum bazlıdır. (ii) Köşegen izinlidir: *i* ∈ *N*(*i*). Üç maskede de öyledir. (iii) Bütün katmanlar aynı maskeyi kullanır.

*Lemma.* Bir konum kümesi *S* **kapalı** olsun: *i* ∈ *S* ⇒ *N*(*i*) ⊆ *S*. Bu durumda her *l* için *i* ∈ *S* konumunun *l*. katman çıkışı yalnız *S*'deki konumların girdilerine (ve *S* sorgu içeriyorsa *X*'e) bağlıdır.

*İspat (katman sayısı üzerinde tümevarım).*

![Türetme kartı: 4. Üç dikkat maskesi](gorsel/k2-tur-05.png)

*Türetme kartı: Üç dikkat maskesi (adımlar numaralı).*

*Uygulama.*

- **ITC.** 𝒬 kapalıdır (sorgu satırı yalnız sorgulara açık). Metin kümesi de kapalıdır. Sonuç: *Z* metne bağlı değildir; metin gömmesi *X*'e bağlı değildir. İki temsil birbirinden habersiz hesaplanır. Kontrast bu yüzden "bilgi sızıntısı" olmadan ölçülür (§3.2: "to avoid information leak").
- **ITG.** 𝒬 kapalıdır. Her *s* için Sₛ = 𝒬 ∪ {T₁,…,Tₛ} kapalıdır: *T*ᵣ (*r* ≤ *s*) satırı `𝒬 ∪ {T₁,…,T_r} ⊆ Sₛ`'ye açıktır. Sonuç: *T*ₛ'nin çıkışı *T*ₛ₊₁, …'e bağlı değildir. Tahmin geleceği görmez. *X* metne yalnız sorgular üzerinden ulaşır.
- **ITG'de sorgular neden metne bakamaz?** Sorgu satırı metne açık olsaydı 𝒬 kapalı olmazdı. En küçük kapalı küme bütün metni içerirdi. İki katmanda yol: *T*ₛ₊₁ → sorgu (katman 1) → *T*ₛ (katman 2). Gelecek token sorgular üzerinden sızar. Kod bölümü 2 bunu sayıyla gösterir.
- **ITM.** Bütün dizi tek kapalı kümedir. Sorgular metni, metin sorguları görür. Hedef bir etikettir (eşleşir/eşleşmez), metnin kendisi değildir; görmek sızıntı sayılmaz. Tam kaynaşma (fusion) burada istenir.

> **Sonuç: maskeler.** Maske, hangi bilginin hangi çıkışa ulaşabileceğini belirler. ITC: iki taraf kapalı. ITG: sorgular kapalı, metin nedensel. ITM: tam açık. Üç kayıp aynı parametreleri paylaşır ama üç ayrı ileri geçiş ister.

#### 5. Görüntü-metin kontrastı (ITC)

Batch'te *B* çift olsun. Görüntü *i*'nin sorgu çıktıları `z_i1, …, z_iK`; metin *j*'nin temsili *y*ⱼ ([CLS] token'ının çıktısı). İkisi de izdüşüm ve L2 normalizasyondan geçer. *Z* tek vektör değildir; makale benzerliği şöyle tanımlar (§3.2): her sorgu çıktısıyla *y*ⱼ'nin benzerliğini al, en büyüğünü seç.

![Formül: S_{ij} = \max_{k=1,\dots,K} z_{ik}^\top y_j, \qquad L_{\text{ITC}} = \frac12\left[\frac1B\sum_{i=1}^{B} -\ln\frac{e^{tS_{ii}}}{\sum_{j} e^{tS_{ij}}} + \frac1B\sum_{j=1}^{B} -\ln\frac{e^{tS_{jj}}}{\sum_{i} e^{tS_{ij}}}\right].](gorsel/k2-form-01.png)

Köşeli ayracın içi Ders 0028'deki simetrik InfoNCE'dir. Negatifler batch içinden gelir. BLIP'teki momentum kuyruğu kullanılmaz: donmuş kodlayıcı sayesinde GPU başına daha çok örnek sığar (§3.2).

**max'ın gradyanı.** Kontrastif kısmın *S*'ye göre türevi Ders 0028'de türetildi:

![Formül: \frac{\partial L_{\text{ITC}}}{\partial S_{ij}} = \frac{t}{2B}\Big[\big(p^{\text{g}\to\text{m}}_{ij} - \delta_{ij}\big) + \big(p^{\text{m}\to\text{g}}_{ij} - \delta_{ij}\big)\Big],](gorsel/k2-form-02.png)

burada `p_ij^(g→m)` satır softmax'ı, `p_ij^(m→g)` sütun softmax'ıdır. Yeni olan max'tır.

![Türetme kartı: 5. Görüntü-metin kontrastı (ITC)](gorsel/k2-tur-06.png)

*Türetme kartı: Görüntü-metin kontrastı (ITC) (adımlar numaralı).*

Sonuç: ITC gradyanı bir metin için yalnız "kazanan" sorguya gider. Hiçbir metin için kazanmayan sorgu ITC'den gradyan almaz. O sorgu ITM ve ITG'den öğrenir. Bu, sorguların farklı bilgilere uzmanlaşmasına yer açar.

#### 6. Görüntü-metin eşleştirme (ITM) ve zor negatif seçimi

ITM ikili sınıflandırmadır: çift eşleşir mi? İki yönlü maskeyle her sorgu çıktısı *z*ₖ metni de görür. İki sınıflı doğrusal baş `W ∈ ℝ^(d_q×2)`, *b* ∈ ℝ². Makale (§3.2): her sorgu bir logit verir; logit'lerin ortalaması eşleşme skorudur.

![Formül: \ell_k = z_kW + b \in \mathbb{R}^2, \qquad \bar\ell = \frac1K\sum_{k=1}^{K}\ell_k, \qquad L_{\text{ITM}} = -\ln\mathrm{softmax}(\bar\ell)_c,](gorsel/k2-form-03.png)

*c* = 1 eşleşen, *c* = 0 eşleşmeyen çift.

![Türetme kartı: 6. Görüntü-metin eşleştirme (ITM) ve zor negatif seçimi](gorsel/k2-tur-07.png)

*Türetme kartı: Görüntü-metin eşleştirme (ITM) ve zor negatif seçimi (adımlar numaralı).*

**Neden zor negatif?** Eşleşmeyen çift için *L* = −ln(1 − *p*₁) ve logit'e göre gradyan büyüklüğü *p*₁'dir. Rastgele seçilen negatif çoğunlukla bariz yanlıştır: model *p*₁ ≈ 0 verir. Kayıp da gradyan da sıfıra yakındır; örnek bir şey öğretmez. Makale, Li ve ark.'nın (2021; 2022) zor negatif madenciliği (hard negative mining) stratejisini kullanır (§3.2). O çalışmalardaki kural: ITC benzerliği yüksek ama eşleşmeyen çiftleri daha sık seç.

![Türetme kartı: 6. Görüntü-metin eşleştirme (ITM) ve zor negatif seçimi](gorsel/k2-tur-08.png)

*Türetme kartı: Görüntü-metin eşleştirme (ITM) ve zor negatif seçimi (adımlar numaralı).*

Makale formülü yazmaz; yalnız kaynağı anar. Yukarıdaki olasılık o kaynakların yöntemidir. Bu derste "Li ve ark. stratejisi" diye anılır.

#### 7. Görüntüye dayalı metin üretimi (ITG)

Metin `w_1, …, w_T`. Olasılık zincir kuralıyla (Aşama 1'deki olasılık kuralı) çarpanlara ayrılır:

![Formül: p(w_{1:T}\mid I) = \prod_{s=1}^{T} p\big(w_s \mid w_{\lt s}, Z(I)\big), \qquad L_{\text{ITG}} = -\sum_{s=1}^{T}\ln p\big(w_s \mid w_{\lt s}, Z(I)\big).](gorsel/k2-form-04.png)

![Türetme kartı: 7. Görüntüye dayalı metin üretimi (ITG)](gorsel/k2-tur-09.png)

*Türetme kartı: Görüntüye dayalı metin üretimi (ITG) (adımlar numaralı).*

**Birleşik eğitim.** Makale üç amacı birlikte eniyiler (§3.2: "jointly optimize three pre-training objectives"). Üç kaybın toplamı alınır; makale ayrı ağırlık vermez. Her kayıp kendi maskesiyle ayrı ileri geçiş ister: ITC için sorgu ve metin ayrı ayrı, ITM için 3*B* çift, ITG için bir geçiş. Tablo 6: ITG eklenince erişim sonuçları da iyileşir; ITG sorguları metinle ilgili görsel bilgiye yöneltir.

#### 8. İkinci aşama: dil modeline yumuşak istem

Birinci aşamada eğitilmiş Q-Former (donmuş görü kodlayıcıyla birlikte) donmuş bir dil modeline bağlanır (§3.3).

![Türetme kartı: 8. İkinci aşama: dil modeline yumuşak istem](gorsel/k2-tur-10.png)

*Türetme kartı: İkinci aşama: dil modeline yumuşak istem (adımlar numaralı).*

**İki dil modeli türü (Şekil 3, §3.3):**

- **Yalnız kod çözücü (ör. OPT).** Dil modelleme kaybı: dil modeli *H* ile koşullanır ve metnin tamamını üretir. Kayıp yalnız metin konumlarında hesaplanır; 32 görsel konumun etiketi yoktur (Ders 0018'deki maskeleme).
- **Kodlayıcı-kod çözücü (ör. FlanT5).** Önek dil modelleme (prefix language modeling) kaybı. Metin ikiye bölünür. *H* ve önek metin kodlayıcıya girer; sonek metin kod çözücünün hedefidir. Kodlayıcı *H* ve öneki iki yönlü dikkatle okur; kod çözücü yalnız soneki üretir.

> **Sonuç: ikinci aşama.** Köprünün dil modeline söylediği her şey 32 sürekli vektördür. Bu vektörler, dil modelinin metin gömme uzayına bir FC katmanıyla taşınır. Dil modeli değişmez.

#### 9. Sıfır atışlı altyazı ve görsel soru-cevap

Sıfır atış (zero-shot): ince ayar yok; yalnız istem değişir (§4.1).

- **Altyazı.** İstemsiz: dil modeli yalnız *H*'yi görür ve metni sürdürür. COCO ince ayarında başlangıç istemi "a photo of" kullanılır (§4.2).
- **VQA istemi.** OPT için "Question: {} Answer:", FlanT5 için "Question: {} Short answer:".
- **Kod çözme.** Işın araması (beam search, Ders 0012), ışın genişliği 5, uzunluk cezası (length penalty) −1.

**Uzunluk cezası −1 ne yapar?** HF'nin ışın puanı `puan = (Σ_s ln p(w_s | ·))/n^α`, *n* dizi uzunluğu.

![Türetme kartı: 9. Sıfır atışlı altyazı ve görsel soru-cevap](gorsel/k2-tur-11.png)

*Türetme kartı: Sıfır atışlı altyazı ve görsel soru-cevap (adımlar numaralı).*

**Makaledeki sonuçlar (Tablo 2, sıfır atış VQAv2 test-dev).** ViT-g + OPT-2.7B: 52,3. ViT-g + FlanT5-XXL: 65,0. Flamingo80B: 56,3. BLIP-2, Flamingo80B'yi 8,7 puan geçer ve 54 kat az eğitilen parametre kullanır. Daha güçlü görü kodlayıcı ya da daha güçlü dil modeli sonucu iyileştirir. Talimatla eğitilmiş FlanT5, denetimsiz eğitilmiş OPT'yi VQA'da geçer.

#### 10. Birinci aşama ile ikinci aşamanın ayarları (§3.4)

- Veri: 129M görüntü (COCO, Visual Genome, CC3M, CC12M, SBU, LAION400M'den 115M). Web görüntülerine CapFilt ile sentetik altyazı: BLIPlarge 10 altyazı üretir; CLIP ViT-L/14 benzerliğiyle sıralanır; en iyi iki altyazı tutulur.
- Görü kodlayıcı: CLIP ViT-L/14 ya da EVA-CLIP ViT-g/14. Son katman atılır; sondan ikinci katmanın çıktısı kullanılır.
- Adım: birinci aşama 250k, ikinci aşama 80k. AdamW, *β*₁ = 0,9, *β*₂ = 0,98, ağırlık sönümü 0,05; kosinüs çizelgesi, tepe öğrenme oranı 10⁻⁴, 2k adım warmup. Görüntü 224×224.

#### 11. 32 token'a sabitlemenin bedeli

![Türetme kartı: 11. 32 token'a sabitlemenin bedeli](gorsel/k2-tur-12.png)

*Türetme kartı: 32 token'a sabitlemenin bedeli (adımlar numaralı).*

Kod bölümü 6, aynı sözcüğü üç boyutta yazar ve modele okutur. Ders 0030'daki LLaVA 576 yama token'ını doğrudan verir; Ders 0031'deki Qwen2-VL token sayısını çözünürlüğe göre değiştirir. İkisi de bu bedele farklı cevaplardır.

> **Sonuç: bedel.** 32 token bağlamı ucuz tutar. Ama sıkıştırma, soru bilinmeden yapılır ve altyazının önemsediği bilgiyi tutar. İnce ayrıntı, sayma ve metin okuma bu yüzden zayıftır.

### Elle örnek

#### A. Maskelerin hücre sayısı (*K* = 2, *T* = 3)

- Tek kipli: *K*² + *T*² = 4 + 9 = 13 / 25.
- İki yönlü: (*K* + *T*)² = 25 / 25.
- Nedensel: *K*² + *TK* + (*T*(*T* + 1))/2 = 4 + 6 + 6 = 16 / 25. Satır satır: Q1 2, Q2 2, T1 3, T2 4, T3 5; toplam 16.
- Gerçek boyut, *K* = 32, *T* = 20: tek kipli 1024 + 400 = 1424; iki yönlü 52² = 2704; nedensel 1024 + 640 + 210 = 1874.

#### B. ITC: sorgular üzerinde max (*B* = 2, *K* = 2, *d* = 2, *t* = 10)

Birim vektörler. Görüntü 1: *z*₁₁ = (1; 0), *z*₁₂ = (0,6; 0,8). Görüntü 2: *z*₂₁ = (0; 1), *z*₂₂ = (−0,6; 0,8). Metinler: *y*₁ = (0,8; 0,6), *y*₂ = (0; 1).

![Türetme kartı: B. ITC: sorgular üzerinde max (B = 2, K = 2, d = 2, t = 10)](gorsel/k2-tur-13.png)

*Türetme kartı: B. ITC: sorgular üzerinde max (B = 2, K = 2, d = 2, t = 10) (adımlar numaralı).*

#### C. ITM: sorgu ortalaması (*K* = 2)

Sorgu logit'leri (eşleşmez, eşleşir): ℓ₁ = (0,5; 2,5), ℓ₂ = (1,5; 0,5). Çift eşleşiyor (*c* = 1).

![Türetme kartı: C. ITM: sorgu ortalaması (K = 2)](gorsel/k2-tur-14.png)

*Türetme kartı: C. ITM: sorgu ortalaması (K = 2) (adımlar numaralı).*

#### D. Zor negatif olasılığı (*B* = 3)

Görüntü 1'in benzerlik satırı `S_(1·) = (0,9; 0,7; 0,2)`; pozitif metin 1.

![Türetme kartı: D. Zor negatif olasılığı (B = 3)](gorsel/k2-tur-15.png)

*Türetme kartı: D. Zor negatif olasılığı (B = 3) (adımlar numaralı).*

#### E. Darboğaz ve bağlam sayıları

- ViT-g çıktısı 257×1408 = 361 856 sayı; *Z*: 24 576. Oran 14,72.
- KV önbellek / token: 2·32·2560·2 = 327 680 bayt = 0,3125 MiB. 32 token: 10,0 MiB. 257 token: 80,3 MiB. 576 token (LLaVA-1.5): 180 MiB.
- İzdüşüm: 768·2560 + 2560 = 1 968 640 parametre. Q-Former'ın yanında küçüktür.

Kod bölümü 1, 3 ve 6 bütün bu sayıları aynı değerlerle verir.

### Kod

Dosya: `asama-7/kod/0029_blip2_qformer.py`. Tohum sabit. 1-3. bölümler CPU'da, float64 ile çalışır. 4-6. bölümler GPU'da, önceden eğitilmiş `Salesforce/blip2-opt-2.7b` ile çalışır. Bellek için yalnız dil modeli 4-bit NF4'e nicemlenir (Ders 0020); ViT-g, Q-Former ve izdüşüm fp16/fp32 kalır. Betik `araclar/gpu_calistir.py` ile çalıştırılır (tek GPU süreci, bellek kapısı). Her doğrulama eşiğiyle yazılır; eşik aşılırsa betik durur.

Satır satır önemli noktalar:

- `dikkat_maskeleri(K, T)`: üç maskeyi mantıksal (bool) matris olarak kurar; `True` "bakabilir" demektir. `q[:, None] & q[None, :]` sorgu-sorgu bloğunu, `torch.tril` metin bloğundaki nedenselliği verir.
- `nn.MultiheadAttention`'da `attn_mask=True` "bakamaz" demektir. Bu yüzden `attn_mask=~izin` verilir. Bu ters anlam sık bir hata kaynağıdır (Hata 2).
- `MiniQFormerKatman`: ortak öz-dikkat, yalnız sorgu konumlarına çapraz dikkat (`capraz(self.n2(q), X, X)`: sorgu Q-Former'dan, anahtar ve değer görüntüden), sorgu ve metin için iki ayrı FFN. HF'deki gibi çift indisli katmanlarda çapraz dikkat vardır.
- Sızıntı testi: yalnız T4 değiştirilir ya da yalnız görüntü değiştirilir; çıkışların farkı ölçülür. Lemmanın öngördüğü farklar tam 0 olmalıdır.
- `sorgu_ben.max(dim=2)`: ITC benzerliği; `argmax_k` kazanan sorguyu verir. `Z.grad` seçilmeyen sorgularda tam 0 olmalıdır.
- `torch.multinomial(w, ...)`: zor negatifi köşegeni sıfırlanmış softmax'tan örnekler.
- `BitsAndBytesConfig(..., llm_int8_skip_modules=[...])`: listedeki modüller nicemlenmez. `Blip2ForConditionalGeneration` Q-Former'ı ve sorguları fp32 tutar (`_keep_in_fp32_modules`); kod çıktıyı izdüşümden önce fp16'ya çevirir.
- 4-bit tensörlerde `numel` paketli sayıyı verir (iki 4-bit değer bir bayt). Dil modelinin tam sayısı bu yüzden `torch.device("meta")` üzerinde kurulan boş bir `OPTForCausalLM`'den alınır.
- `islemci(images=..., text=...)`: istemin başına 32 görüntü yer tutucu token'ı ekler. Model bu konumların gömmesini *H* ile değiştirir (`get_placeholder_mask`).
- `model.get_image_features(...).pooler_output`: *H*'yi verir. Kod aynı şeyi elle kurar: `vision_model` → `qformer(query_embeds=..., encoder_hidden_states=X)` → `language_projection`.
- `generate(..., num_beams=5, length_penalty=-1.0)`: makalenin VQA ayarı. Altyazı açgözlü (greedy) kod çözmeyle alınır.

Çalıştırma (depo kökünden):

```
asama-7\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-7\.venv-gpu\Scripts\python.exe asama-7\kod\0029_blip2_qformer.py > asama-7\kod\cikti\0029_cikti.txt
```

Dosyadaki ana parçalar, satır numaralarıyla, dosyadakiyle aynıdır:

```
# --- 1. Üç maske (satır 84-101) ---
def dikkat_maskeleri(K, T):
    """[sorgular; metin] dizisi için üç öz-dikkat maskesi. True: i. konum j. konuma bakabilir.

    Satır = bakan konum (sorgu ya da metin), sütun = bakılan konum.
    İlk K konum öğrenilebilir sorgulardır, sonraki T konum metin token'larıdır.
    """
    n = K + T
    q = torch.zeros(n, dtype=torch.bool)
    q[:K] = True                                    # sorgu konumları
    t = ~q                                          # metin konumları
    # ITC: tek kipli. Sorgu yalnız sorguya, metin yalnız metne bakar.
    tek_kipli = (q[:, None] & q[None, :]) | (t[:, None] & t[None, :])
    # ITM: iki yönlü. Herkes herkese bakar.
    iki_yonlu = torch.ones(n, n, dtype=torch.bool)
    # ITG: çok kipli nedensel. Sorgu yalnız sorguya; metin bütün sorgulara ve kendinden öncekilere.
    nedensel_metin = torch.tril(torch.ones(n, n, dtype=torch.bool))
    nedensel = (q[:, None] & q[None, :]) | (t[:, None] & q[None, :]) | (t[:, None] & t[None, :] & nedensel_metin)
    return {"tek_kipli (ITC)": tek_kipli, "iki_yonlu (ITM)": iki_yonlu, "nedensel (ITG)": nedensel}

# --- 2. Küçük Q-Former katmanı (satır 145-171) ---
class MiniQFormerKatman(nn.Module):
    """Ortak öz-dikkat + (yalnız sorgular için) çapraz dikkat + iki ayrı FFN (sorgu ve metin)."""

    def __init__(self, d, h, capraz):
        super().__init__()
        self.h = h
        self.oz = nn.MultiheadAttention(d, h, batch_first=True, dtype=torch.float64)
        self.capraz = nn.MultiheadAttention(d, h, batch_first=True, dtype=torch.float64) if capraz else None
        self.ffn_sorgu = nn.Sequential(nn.Linear(d, 4 * d, dtype=torch.float64), nn.GELU(),
                                       nn.Linear(4 * d, d, dtype=torch.float64))
        self.ffn_metin = nn.Sequential(nn.Linear(d, 4 * d, dtype=torch.float64), nn.GELU(),
                                       nn.Linear(4 * d, d, dtype=torch.float64))
        self.n1 = nn.LayerNorm(d, dtype=torch.float64)
        self.n2 = nn.LayerNorm(d, dtype=torch.float64)
        self.n3 = nn.LayerNorm(d, dtype=torch.float64)

    def forward(self, x, X_goruntu, izin, K):
        # nn.MultiheadAttention'da attn_mask=True "bakamaz" demektir; bizim maskemizin tersi.
        a, _ = self.oz(self.n1(x), self.n1(x), self.n1(x), attn_mask=~izin)
        x = x + a
        q, t = x[:, :K], x[:, K:]
        if self.capraz is not None and K > 0:
            c, _ = self.capraz(self.n2(q), X_goruntu, X_goruntu)   # sorgu: Q-Former, anahtar/değer: görüntü
            q = q + c
        q = q + self.ffn_sorgu(self.n3(q))
        t = t + self.ffn_metin(self.n3(t))
        return torch.cat([q, t], dim=1)

# --- 2. Sızıntı denetimi (çekirdek) (satır 205-218) ---
goruntu_b = goruntu + torch.randn_like(goruntu)
mk = dikkat_maskeleri(Kq, Tq)
with torch.no_grad():
    for ad, izin in mk.items():
        y0 = mq(goruntu, metin, izin)
        y_t = mq(goruntu, metin_b, izin)                    # metin değişti
        y_g = mq(goruntu_b, metin, izin)                    # görüntü değişti
        d_sorgu_metin = (y0[:, :Kq] - y_t[:, :Kq]).abs().max().item()
        d_metin_gor = (y0[:, Kq:] - y_g[:, Kq:]).abs().max().item()
        d_onceki = (y0[:, Kq:Kq + 3] - y_t[:, Kq:Kq + 3]).abs().max().item()   # T1..T3
        print(f"[{ad}] T4 değişince sorgu çıktısı farkı {d_sorgu_metin:.3e}; "
              f"T1..T3 farkı {d_onceki:.3e}; görüntü değişince metin çıktısı farkı {d_metin_gor:.3e}")
        if ad.startswith("tek"):
            denetle("  ITC: metin sorgulara sızmıyor", d_sorgu_metin, 1e-12)

# --- 3a. ITC: sorgular üzerinde max (satır 245-272) ---
sorgu_ben = torch.einsum("ikd,jd->ijk", Z, Y)          # [görüntü i, metin j, sorgu k]
print("sorgu-metin benzerlikleri z_ik . y_j:")
for i in range(2):
    for j in range(2):
        print(f"  görüntü {i + 1}, metin {j + 1}: {sorgu_ben[i, j].tolist()}")
S, argmax_k = sorgu_ben.max(dim=2)
print("S = max_k (görüntü x metin):", S.detach().tolist(), " seçilen sorgu (1'den):", (argmax_k + 1).tolist())
logit = t_olcek * S
hedef = torch.arange(2)
l_i2t = F.cross_entropy(logit, hedef, reduction="none")
l_t2i = F.cross_entropy(logit.t(), hedef, reduction="none")
L_itc = (l_i2t.mean() + l_t2i.mean()) / 2
print(f"görüntü->metin satır kayıpları: {[round(v, 6) for v in l_i2t.tolist()]}  ortalama {l_i2t.mean().item():.6f}")
print(f"metin->görüntü sütun kayıpları: {[round(v, 6) for v in l_t2i.tolist()]}  ortalama {l_t2i.mean().item():.6f}")
print(f"L_ITC = {L_itc.item():.6f}")
el_itc = 0.5 * (0.5 * (math.log1p(math.exp(-1.6)) + math.log1p(math.exp(-4.0)))
                + 0.5 * (math.log1p(math.exp(-3.6)) + math.log1p(math.exp(-2.0))))
denetle("elle formül ile fark", abs(L_itc.item() - el_itc), 1e-12)
L_itc.backward()
print("dL/dZ (görüntü 1):", [[round(v, 6) for v in r] for r in Z.grad[0].tolist()])
print("dL/dZ (görüntü 2):", [[round(v, 6) for v in r] for r in Z.grad[1].tolist()])
secilmeyen = []
for i in range(2):
    for k in range(2):
        if k not in argmax_k[i].tolist():
            secilmeyen.append(Z.grad[i, k].abs().max().item())
print(f"hiçbir metin için seçilmeyen sorgu sayısı: {len(secilmeyen)}")
denetle("seçilmeyen sorguların gradyanı (max yalnız kazanana geçer)", max(secilmeyen), 0.0)

# --- 4. Parametre sayımı (satır 380-390) ---
def say(mod):
    return sum(p.numel() for p in mod.parameters())


n_vit = say(model.vision_model)
n_qf = say(model.qformer)
n_sorgu = model.query_tokens.numel()
n_izd = say(model.language_projection)
with torch.device("meta"):
    n_lm = say(OPTForCausalLM(tc))              # 4-bit tensörler paketli sayılır; tam sayıyı meta modelden al
egitilen = n_qf + n_sorgu + n_izd

# --- 4. Elle hesap ve get_image_features (satır 407-415) ---
with torch.no_grad():
    pv = girdi.pixel_values.to(aygit, torch.float16)
    X = model.vision_model(pixel_values=pv).last_hidden_state
    Q = model.query_tokens.expand(1, -1, -1)
    Zq = model.qformer(query_embeds=Q, encoder_hidden_states=X,
                       encoder_attention_mask=torch.ones(X.shape[:2], dtype=torch.long, device=aygit)
                       ).last_hidden_state
    H = model.language_projection(Zq.to(torch.float16))
    hazir = model.get_image_features(pixel_values=pv).pooler_output

# --- 5. Üretim işlevi (satır 440-449) ---
def uret(resim, istem=None, isin=1, uzunluk_cezasi=1.0, en_cok=30):
    g = islemci(images=resim, text=istem or "", return_tensors="pt")      # boş istem: yalnız 32 yer tutucu + BOS
    g = {k: (v.to(aygit, torch.float16) if v.dtype == torch.float32 else v.to(aygit)) for k, v in g.items()}
    n = g["input_ids"].shape[1]
    with torch.no_grad():
        cikti = model.generate(**g, max_new_tokens=en_cok, num_beams=isin, length_penalty=uzunluk_cezasi,
                               do_sample=False)
    if cikti.shape[1] > n and torch.equal(cikti[0, :n], g["input_ids"][0]):
        cikti = cikti[:, n:]                                       # istemi at, yalnız yeni token'lar
    return islemci.batch_decode(cikti, skip_special_tokens=True)[0].strip()

# --- 6a. KV önbellek ve FLOP (satır 503-508) ---
kv_token = 2 * M_lm * d_lm * 2                         # K ve V, her katman, d boyut, 2 bayt
print(f"KV önbellek / token = 2 * M * d * 2 bayt = 2*{M_lm}*{d_lm}*2 = {kv_token:,} bayt = {kv_token / 2**20:.4f} MiB")
for ad, n in [("BLIP-2 sorguları", 32), ("ViT-g yamaları doğrudan (256+1)", yama + 1),
              ("ViT-L/14 336 piksel (24x24)", 576)]:
    print(f"  {ad:34s}: {n:4d} token, KV {n * kv_token / 2**20:7.2f} MiB, ön doldurma ~2N*n = "
          f"{2 * n_lm * n / 1e12:.3f} TFLOP")
```

Gerçek çıktı (bu makinede, son çalıştırma):

```
Python 3.12.10, torch 2.15.0+cu132, transformers 5.23.0

=== 1. Üç dikkat maskesi (K = 2 sorgu, T = 3 metin token'ı) ===
tek_kipli (ITC): izinli hücre = 13 / 25
       Q1  Q2  T1  T2  T3
   Q1   1   1   .   .   .
   Q2   1   1   .   .   .
   T1   .   .   1   1   1
   T2   .   .   1   1   1
   T3   .   .   1   1   1
iki_yonlu (ITM): izinli hücre = 25 / 25
       Q1  Q2  T1  T2  T3
   Q1   1   1   1   1   1
   Q2   1   1   1   1   1
   T1   1   1   1   1   1
   T2   1   1   1   1   1
   T3   1   1   1   1   1
nedensel (ITG): izinli hücre = 16 / 25
       Q1  Q2  T1  T2  T3
   Q1   1   1   .   .   .
   Q2   1   1   .   .   .
   T1   1   1   1   .   .
   T2   1   1   1   1   .
   T3   1   1   1   1   1
K=2, T=3 tek kipli sayım K^2+T^2: 13 = 13 GEÇTİ
K=2, T=3 iki yönlü sayım (K+T)^2: 25 = 25 GEÇTİ
K=2, T=3 nedensel sayım K^2+TK+T(T+1)/2: 16 = 16 GEÇTİ
K=32, T=20 tek kipli sayım K^2+T^2: 1424 = 1424 GEÇTİ
K=32, T=20 iki yönlü sayım (K+T)^2: 2704 = 2704 GEÇTİ
K=32, T=20 nedensel sayım K^2+TK+T(T+1)/2: 1874 = 1874 GEÇTİ

=== 2. Sızıntı denetimi: küçük Q-Former (K=4, T=6, d=16, M=4 katman, 2'si çapraz dikkatli) ===
[tek_kipli (ITC)] T4 değişince sorgu çıktısı farkı 0.000e+00; T1..T3 farkı 5.827e-01; görüntü değişince metin çıktısı farkı 0.000e+00
  ITC: metin sorgulara sızmıyor: 0.00e+00 (eşik 1e-12) GEÇTİ
  ITC: görüntü metne sızmıyor: 0.00e+00 (eşik 1e-12) GEÇTİ
[iki_yonlu (ITM)] T4 değişince sorgu çıktısı farkı 2.793e-01; T1..T3 farkı 3.288e-01; görüntü değişince metin çıktısı farkı 5.973e-02
  ITM: her yön açık (iki fark da > 0 olmalı): True
[nedensel (ITG)] T4 değişince sorgu çıktısı farkı 0.000e+00; T1..T3 farkı 0.000e+00; görüntü değişince metin çıktısı farkı 7.390e-02
  ITG: metin sorgulara sızmıyor: 0.00e+00 (eşik 1e-12) GEÇTİ
  ITG: T4 önceki token'lara (T1..T3) sızmıyor: 0.00e+00 (eşik 1e-12) GEÇTİ
  ITG: görüntü metne sorgular üzerinden ulaşıyor (fark > 0 olmalı): True
Yanlış maske (sorgular metne bakabiliyor, metin-metin nedensel): T4 değişince T1..T3 farkı 1.348e-01 -> sızıntı var: True

=== 3a. ITC elle örnek: B=2 görüntü, K=2 sorgu, d=2 ===
sorgu-metin benzerlikleri z_ik . y_j:
  görüntü 1, metin 1: [0.8, 0.96]
  görüntü 1, metin 2: [0.0, 0.8]
  görüntü 2, metin 1: [0.6, 0.0]
  görüntü 2, metin 2: [1.0, 0.8]
S = max_k (görüntü x metin): [[0.96, 0.8], [0.6, 1.0]]  seçilen sorgu (1'den): [[2, 2], [1, 1]]
görüntü->metin satır kayıpları: [0.183901, 0.01815]  ortalama 0.101025
metin->görüntü sütun kayıpları: [0.026957, 0.126928]  ortalama 0.076943
L_ITC = 0.088984
elle formül ile fark: 6.94e-17 (eşik 1e-12) GEÇTİ
dL/dZ (görüntü 1): [[0.0, 0.0], [-0.389157, 0.426093]]
dL/dZ (görüntü 2): [[0.089166, -0.276098], [0.0, 0.0]]
hiçbir metin için seçilmeyen sorgu sayısı: 2
seçilmeyen sorguların gradyanı (max yalnız kazanana geçer): 0.00e+00 (eşik 0) GEÇTİ

=== 3b. ITM elle örnek: K=2 sorgu, sınıf logit'leri (eşleşmez, eşleşir) ===
ortalama logit: [1.0, 1.5]  p(eşleşir) = 0.622459  L_ITM = 0.474077
dL/d(sorgu logit'i): [[0.18877, -0.18877], [0.18877, -0.18877]]
her sorgunun gradyanı (p - y)/K: 2.78e-17 (eşik 1e-15) GEÇTİ

=== 3c. Zor negatif seçimi: B=3, benzerlik satırı (görüntü 1) [0.9, 0.7, 0.2] ===
t=2: negatif olasılıkları (metin 2, metin 3) = [0.731059, 0.268941]
t=10: negatif olasılıkları (metin 2, metin 3) = [0.993307, 0.006693]
t=2, 200 000 örnek: frekans (metin 2, metin 3) = [0.7307, 0.2693]
frekans ile olasılık farkı: 3.54e-04 (eşik 0.005) GEÇTİ
kolay negatif: p(eşleşir)=0.017986, kayıp=0.018150, |dL/dlogit|=0.017986
zor negatif: p(eşleşir)=0.622459, kayıp=0.974077, |dL/dlogit|=0.622459

=== 3d. Küçük modelde üç kayıp (B=4, aynı parametreler, üç maske) ===
ITC metin kolu: sorgulu ve sorgusuz [CLS] çıktısı farkı: 8.88e-16 (eşik 1e-12) GEÇTİ
L_ITC = 2.0732 (rastgele model; ln B = 1.3863)
L_ITM = 0.7060 (ln 2 = 0.6931)
L_ITG = 4.3113 (ln V = 3.9120)
toplam kayıp 7.0905; sorgu parametresine gradyan normu 1.1788

=== 4. BLIP-2 (Salesforce/blip2-opt-2.7b): şekil ve parametre denetimi ===
bitsandbytes 0.50.2
GPU: NVIDIA GeForce RTX 5070 Ti
yükleme süresi: 22.6 s; yüklemeden sonra GPU belleği 3.81 GiB
num_query_tokens = 32; Q-Former: 12 katman, d = 768, 12 başlık, cross_attention_frequency = 2, encoder_hidden_size = 1408
çapraz dikkatli katmanlar: [0, 2, 4, 6, 8, 10] (6 / 12)
görü kodlayıcı: 39 katman, d = 1408, görüntü 224, yama 14; dil modeli: opt, 32 katman, d = 2560, V = 50304
ViT-g: 985,952,256  Q-Former: 105,137,664  sorgular: 24,576 (= 32 x 768)  izdüşüm: 1,968,640  OPT-2.7B: 2,651,678,720
izdüşüm parametresi 768*2560 + 2560: 1968640 = 1968640 GEÇTİ
ikinci aşamada eğitilen (Q-Former + sorgular + izdüşüm): 107,130,880 = 107.1M (makale Tablo 2: 107M)
toplam: 3.74B (makale Tablo 2: 3.8B); eğitilen oranı 0.0286
AdamW eğitim durumu, parametre başına 16 bayt: yalnız Q-Former+izdüşüm: 1.6 GiB
AdamW eğitim durumu, parametre başına 16 bayt: uçtan uca (hepsi): 55.8 GiB
pixel_values: (1, 3, 224, 224); input_ids: (1, 44); görüntü yer tutucu token sayısı: 32
yer tutucu sayısı = num_query_tokens: 32 = 32 GEÇTİ
görü çıktısı X: (1, 257, 1408)  (yama 224/14 = 16; 256 + 1 [CLS] = 257)
sorgular: (1, 32, 768)  Q-Former çıktısı Z: (1, 32, 768) (torch.float32)  izdüşüm H: (1, 32, 2560) (torch.float16)
X şekli: (1, 257, 1408) = (1, 257, 1408) GEÇTİ
Z şekli: (1, 32, 768) = (1, 32, 768) GEÇTİ
H şekli: (1, 32, 2560) = (1, 32, 2560) GEÇTİ
elle hesap ile get_image_features farkı: 0.00e+00 (eşik 0.001) GEÇTİ
sıkıştırma: X 257x1408 = 361,856 sayı; Z 32x768 = 24,576 sayı; oran 14.72
364x364 girdi: X (1, 677, 1408) -> Z (1, 32, 768) (sorgu sayısı girdiden bağımsız)

=== 5. Sıfır atışlı altyazı (istemsiz, açgözlü) ve VQA ("Question: {} Answer:", ışın 5, uzunluk cezası -1) ===
[fruits.jpg] 512x480 altyazı: a blue plate with fruit on it
    S: what fruits are in the picture?  C: oranges, kiwi, and cabbage
    S: how many apples are there?  C: two
[messi5.jpg] 548x342 altyazı: lionel messi fc barcelona fc barcelona fc barcelona fc barcelona fc barcelona fc barcelona f
    S: what sport is being played?  C: soccer
    S: what color is the player's shirt?  C: red
[baboon.jpg] 512x512 altyazı: a close up of a mandrill's face
    S: what animal is this?  C: baboon
    S: what color is its nose?  C: red
[vtest.avi kare 300] 768x576 altyazı: a group of people walking on a road
    S: where was this picture taken?  C: it was taken in the UK
    S: how many people are in the picture?  C: 1
4 altyazı + 8 soru süresi: 3.9 s

=== 6a. Görsel token sayısı ve dil modelindeki bağlam maliyeti (OPT-2.7B, fp16 KV) ===
KV önbellek / token = 2 * M * d * 2 bayt = 2*32*2560*2 = 327,680 bayt = 0.3125 MiB
  BLIP-2 sorguları                  :   32 token, KV   10.00 MiB, ön doldurma ~2N*n = 0.170 TFLOP
  ViT-g yamaları doğrudan (256+1)   :  257 token, KV   80.31 MiB, ön doldurma ~2N*n = 1.363 TFLOP
  ViT-L/14 336 piksel (24x24)       :  576 token, KV  180.00 MiB, ön doldurma ~2N*n = 3.055 TFLOP

=== 6b. Yazı okuma: aynı sözcük üç boyutta (448x448 tuval, işlemci 224'e küçültür) ===
harf yüksekliği  95 px (224'te  47.5 px, yama 14 px): cevap = 'monday'; doğru mu: True
harf yüksekliği  32 px (224'te  16.0 px, yama 14 px): cevap = 'monday'; doğru mu: True
harf yüksekliği  12 px (224'te   6.0 px, yama 14 px): cevap = ''; doğru mu: False

Tepe GPU belleği (max_memory_allocated): 3.95 GiB
tepe bellek GiB (6'nın altında olmalı): 3.95e+00 (eşik 6) GEÇTİ
Grafikler: 0029_maskeler.png, 0029_altyazi_vqa.png, 0029_yazi_okuma.png
```

Çıktının okunuşu (sayılar yukarıdaki çıktıdan):

- **Bölüm 1, maskeler.** *K* = 2, *T* = 3: izinli hücre ITC 13, ITM 25, ITG 16 (toplam 25). Altı sayım eşitliği de geçti: *K* = 2, *T* = 3 için 13, 25, 16; *K* = 32, *T* = 20 için 1424, 2704, 1874. Formüller *K*² + *T*², (*K* + *T*)², *K*² + *TK* + *T*(*T* + 1)/2 sayılarla birebir tutuyor.
- **Bölüm 2, sızıntı.** ITC: T4 değişince sorgu farkı 0, görüntü değişince metin farkı 0 (eşik 10⁻¹²). ITG: T4 değişince sorgu farkı 0 ve T1..T3 farkı 0; görüntü değişince metin farkı 7,390*imes*10⁻² (görüntü metne yalnız sorgular üzerinden ulaşıyor). ITM: iki yön de açık (fark 2,793*imes*10⁻¹ ve 5,973*imes*10⁻²). Yanlış maskede (sorgular metne bakıyor, metin-metin nedensel) T1..T3 farkı 1,348*imes*10⁻¹: gelecek token sızıyor.
- **Bölüm 3a, ITC.** *S* = [[0,96; 0,8], [0,6; 1,0]], `L_ITC = 0,088984`; elle formülle fark 6,94*imes*10⁻¹⁷. Hiçbir metin için seçilmeyen 2 sorgunun gradyanı tam 0: max gradyanı yalnız kazanana geçirir.
- **Bölüm 3b, ITM.** Ortalama logit [1,0; 1,5], *p* = 0,622459, `L_ITM = 0,474077`. Her sorgunun gradyanı (*p* − *y*)/*K* (fark 2,78*imes*10⁻¹⁷).
- **Bölüm 3c, zor negatif.** *t* = 2: negatif olasılıkları 0,731 ve 0,269; *t* = 10: 0,993 ve 0,007. 200 000 örnekte frekans 0,7307 ve 0,2693. Kolay negatifte |*dL*/*d*logit| = 0,018, zor negatifte 0,622.
- **Bölüm 3d, üç kayıp.** Rastgele modelde `L_ITC = 2,0732` (ln *B* = 1,3863), `L_ITM = 0,7060` (ln 2 = 0,6931), `L_ITG = 4,3113` (ln *V* = 3,9120); toplam 7,0905.
- **Bölüm 4, BLIP-2.** 32 sorgu; Q-Former 12 katman, çapraz dikkat katmanları 0, 2, 4, 6, 8, 10 (6 / 12). Parametreler: ViT-g 985 952 256; Q-Former 105 137 664; sorgular 24 576; izdüşüm 1 968 640; OPT-2.7B 2 651 678 720. İkinci aşamada eğitilen 107 130 880 (107,1M; makale 107M). Toplam 3,74B (makale 3,8B); eğitilen oran 0,0286. AdamW durumu (parametre başına 16 bayt): yalnız Q-Former ve izdüşüm 1,6 GiB, uçtan uca 55,8 GiB.
- **Şekiller.** *X*: (1, 257, 1408); *Z*: (1, 32, 768); *H*: (1, 32, 2560). Elle hesapla `get_image_features` farkı 0. Sıkıştırma oranı 14,72. 364x364 girdide *X* (1, 677, 1408) olur, *Z* (1, 32, 768) kalır.
- **Bölüm 5, altyazı ve VQA.** Dört altyazının biri bozuk: messi5.jpg için istemsiz açgözlü kod çözme "fc barcelona" öbeğini tekrarlıyor. Cevaplar kısa; "how many apples are there?" için "two", vtest karesinde "how many people" için "1". Sonuçlar doğruluk ölçümü değil, tek örnek gözlemidir. 4 altyazı ve 8 soru 3,9 s sürdü.
- **Bölüm 6a.** KV önbellek 327 680 bayt = 0,3125 MiB / token. 32 token 10,00 MiB; 257 token 80,31 MiB; 576 token 180,00 MiB. Ön doldurma: 0,170; 1,363; 3,055 TFLOP.
- **Bölüm 6b, yazı okuma.** 224 pikselde harf yüksekliği 47,5 ve 16,0 px iken cevap "monday" (doğru). 6,0 px iken (yama 14 px) cevap boş ve yanlış. Üç boyutluk tek denemedir; eşik değil, eğilim gösterir.
- **Bellek.** Yükleme sonrası GPU 3,81 GiB, tepe 3,95 GiB (eşik 6, geçti). Yükleme 22,6 s.

### Sık yapılan hatalar

**Hata 1: ITG'de sorguların metne bakmasına izin vermek.** Belirti: eğitim kaybı hızla düşer ama üretim kötüdür; model gelecek token'ı "görerek" tahmin eder. Neden: sorgu satırları metne açık kalır; gelecek token sorgular üzerinden iki katmanda geçmiş token'lara ulaşır (Bölüm 4, kod bölümü 2: fark 0 yerine pozitif). Düzeltme: sorgu satırlarını metin sütunlarına kapat; T4 değişince T1..T3 çıkışının değişmediğini test et.

**Hata 2: Maskenin anlamını ters çevirmek.** Belirti: model hiçbir şey öğrenmez ya da çıkışta NaN görülür. Neden: kendi maskende `True` "bakabilir" demektir; `nn.MultiheadAttention`'da `True` "bakamaz", `F.scaled_dot_product_attention`'da ise `True` "bakabilir" demektir. Ters maske bütün satırı kapatırsa softmax 0/0 verir. Düzeltme: her API için anlamı belgeden doğrula; küçük bir sızıntı testi yaz.

**Hata 3: Q-Former'ı fp16'ya zorlamak ya da 4-bit'e nicemlemek.** Belirti: altyazı anlamsızlaşır ya da çıkışta inf/NaN görülür. Neden: HF, Q-Former'ı ve sorguları fp32 tutar (`_keep_in_fp32_modules`). Nicemleme yapılandırmasıyla bunları da sıkıştırmak, 107M'lik küçük ama hassas köprüyü bozar; kazanç da küçüktür. Düzeltme: yalnız dil modelini nicemle; `llm_int8_skip_modules` listesine görü modelini, Q-Former'ı ve izdüşümü ekle.

**Hata 4: İstemi elle kurup görüntü yer tutucularını unutmak.** Belirti: "Image features and image tokens do not match" hatası ya da görüntüyü yok sayan cevaplar. Neden: Transformers 5'te işlemci istemin başına 32 görüntü token'ı ekler; model *H*'yi bu konumlara yazar. `input_ids`'i yalnız tokenizer'la kurmak bu konumları atlar. Düzeltme: girdiyi `AutoProcessor` ile kur; `(input_ids == image_token_id).sum()` değerinin 32 olduğunu denetle.

**Hata 5: VQA'da varsayılan kod çözmeyi kullanmak.** Belirti: cevaplar uzar, soru yeniden yazılır ya da cümle tamamlanmaz; VQA doğruluğu düşer. Neden: makalenin ayarı ışın 5, uzunluk cezası −1 ve "Question: {} Answer:" istemidir. Pozitif uzunluk cezası uzun cevabı ödüllendirir. Düzeltme: makale ayarını kullan; `max_new_tokens`'ı kısa tut.

**Hata 6: ITC'de sorguların ortalamasını almak.** Belirti: erişim (retrieval) doğruluğu beklenenden düşüktür. Neden: makale max kullanır; ortalama, metinle ilgisiz sorguların benzerliğini de karıştırır ve sorguların uzmanlaşmasını engeller. Düzeltme: *S*ᵢⱼ = maxₖ *z*ᵢₖᵀ*y*ⱼ. ITM'de ise logit ortalaması doğrudur; iki kaybı karıştırma.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** ITG maskesinde *K* = 32, *T* = 10. Kaç hücre izinlidir?

a) 1124

b) 1764

c) 1399

d) 1344

**Soru 2.** ITC'de bir görüntünün 32 sorgusundan biri, batch'teki hiçbir metin için max'ı vermiyor. O sorgunun ITC'den aldığı gradyan nedir?

a) Tam sıfır; o sorgu ITM ve ITG'den öğrenir

b) Diğer sorguların gradyanının 1/32'si

c) Kazanan sorguyla aynı

d) Negatif metinlerin ortalaması yönünde

**Soru 3.** ITG maskesinde sorgu satırları metne açılırsa ne olur?

a) Hiçbir şey; metin zaten nedenseldir

b) Yalnız ITC kaybı bozulur

c) Sorgular görüntüye bakamaz olur

d) Gelecek token sorgular üzerinden geçmiş token'lara sızar

**Soru 4.** Bir dil modelinde *M* = 32, *d* = 4096, KV fp16. BLIP-2 tarzı 32 görsel token ile LLaVA-1.5 tarzı 576 görsel token'ın KV önbellek farkı yaklaşık kaçtır?

a) 8,5 MiB

b) 272 MiB

c) 544 MiB

d) 136 MiB

**Soru 5.** FlanT5 gibi kodlayıcı-kod çözücü bir dil modeliyle ikinci aşamada *H* nereye verilir?

a) Kod çözücünün girdisine, hedef metnin önüne

b) Kodlayıcının çapraz dikkat katmanlarına anahtar olarak

c) Kodlayıcıya, önek metinle birlikte; sonek kod çözücünün hedefidir

d) Dil modelinin çıkış başına sapma olarak

### Kendin yap

1. **Q-Former parametresini kâğıtta say.** BERTbase katmanı: öz-dikkat 4*d*² + 4*d*, LayerNorm 2*d*, FFN 2·*d*·4*d* + 4*d* + *d*, LayerNorm 2*d*; *d* = 768. OPT sürümünde metin FFN'i yoktur (`use_qformer_text_input = False`): her katmanda tek (sorgu) FFN'i vardır. Altı katmana çapraz dikkat ekle: `W_Q′`: *d*×*d*, `W_K′, W_V′`: *d*ᵥ×*d* (*d*ᵥ = 1408), `W_O′`: *d*×*d*, sapmalar ve bir LayerNorm. 12 katmanı ve Q-Former'ın girişindeki LayerNorm'u (sorgulara uygulanır, 2*d*) topla. Kodun 4. bölümündeki Q-Former sayısıyla karşılaştır. **Cevap:** Öz-dikkat: 4·589 824 + 4·768 = 2 362 368; LayerNorm 1536. FFN: 2·768·3072 + 3072 + 768 = 4 722 432; LayerNorm 1536. Katman: 7 087 872. Çapraz dikkat: 2·768² + 2·1408·768 + 4·768 + 1536 = 1 179 648 + 2 162 688 + 3072 + 1536 = 3 346 944. Toplam: 12·7 087 872 + 6·3 346 944 + 1536 = 85 054 464 + 20 081 664 + 1536 = 105 137 664. Sorgular 32·768 = 24 576 ve izdüşüm 1 968 640 eklenince 107 130 880: Tablo 2'deki 107M. Kod çıktısındaki Q-Former sayısı bu toplamla aynı olmalıdır; değilse farkı hangi modülün verdiğini `named_parameters()` ile bul.
2. **ITC'de max yerine yumuşak max.** `S_ij^((β)) = (1/β) ln Σ_k e^(βz_ik^Ty_j)` tanımla. (a) *β* → ∞'da `S^((β)) → max` olduğunu göster. (b) `∂S^((β))/∂a_k`'yı türet. (c) Elle örnek B'de *β* = 10 ile `S_11^((β))`'yi ve iki sorgunun gradyan payını hesapla. **Cevap:** (a) *m* = maxₖ *a*ₖ olsun. `e^βm ≤ Σ_k e^(βa_k) ≤ Ke^βm`. Logaritma alıp *β*'ya böl: `m ≤ S^((β)) ≤ m + ln K/β`. *β* → ∞'da sağ taraf *m*'ye gider. (b) `∂S^((β))/∂a_k = e^(βa_k)/Σ_r e^(βa_r) = softmax(βa)_k`. Bütün sorgular pay alır; pay *β* ile kazanana yığılır. (c) *a* = (0,8; 0,96): *e*⁸ = 2980,96, `e^(9,6) = 14 764,78`; toplam 17 745,74; ln = 9,7840; *S*⁽¹⁰⁾ = 0,97840 (max = 0,96, fark ≤ ln 2/10 = 0,0693). Paylar: *z*₁₁: 0,1680; *z*₁₂: 0,8320.
3. **Kendi görüntünde darboğazı sına.** Kodun 6. bölümünü değiştir: `sudoku.png` görüntüsünde "Question: what number is in the top left cell? Answer:" sor. Sonra görüntünün sol üst çeyreğini kırpıp aynı soruyu sor. İki cevabı karşılaştır ve Bölüm 11'deki üç nedenden hangisinin etkili olduğunu yaz. **Cevap:** Tam görüntüde rakamlar 224 piksele küçülünce birkaç piksel yüksekliğe iner; model büyük olasılıkla yanlış ya da genel bir cevap verir. Kırpınca her rakam yaklaşık 4 kat büyür; okuma şansı artar. Kırpma *K*'yı değiştirmez; yalnız çözünürlük sorununu hafifletir. Kırpılmış görüntüde de hata sürerse neden sorguların altyazıya göre seçtiği bilgidir (madde 2). Sonucu kendi çıktınla yaz; cevap modele göre değişir.

**Medium yazısı fikri.** Başlık: "32 muhabir: BLIP-2'nin Q-Former'ı bir görüntüyü dil modeline nasıl anlatır?" Üç şekil: (1) Şekil 1'deki donmuş-eğitilen parçalar, (2) Şekil 3'teki üç maske ve kapalı küme fikri, (3) yazı okuma denemesinin üç görüntüsü ve cevapları.

## Konu 3: LLaVA: görsel talimat ince ayarı

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0029).** BLIP-2, görüntüyü dil modeline kaç vektörle ve hangi parçayla verir? Bu dersin tasarımı neyi değiştirir?

**Soru 2 (Ders 0018).** SFT'de kayıp hangi token'larda hesaplanır? Etiket nasıl işaretlenir?

**Soru 3 (Ders 0028).** SigLIP ya da CLIP görüntü kodlayıcısı bir görüntüden hangi şekilde çıktı verir? 224 piksel ve 16 piksellik yamada kaç yama vektörü çıkar?

### Neden gerekli

Ders 0029'da görüntüyü dil modeline bağlayan köprü, dondurulmuş iki modelin arasında küçük bir ağdı. Yetenek sınırı da oradaydı: BLIP-2 serbest sohbet, uzun betimleme ve çok adımlı akıl yürütmede zayıftı; çünkü dil modeli talimat izlemeyi görsel girdiyle hiç görmemişti. LLaVA (Liu ve ark., 2023) iki soruyu birlikte cevaplar:

- **Veri nereden gelir?** Görsel talimat verisi (görüntü, soru, cevap) insan emeğiyle pahalıdır. LLaVA, yalnız metin okuyan GPT-4'e görüntünün altyazısını ve nesne kutularını verir; GPT-4 bu sembolik görüntüden soru-cevap üretir. Görüntü bir kez metne indirgenir, talimat verisi ucuza çoğalır (§3).
- **Köprü ne kadar basit olabilir?** Tek bir doğrusal katman (LLaVA), ardından iki katmanlı MLP (LLaVA-1.5). İkisi de yama vektörlerini sıkıştırmaz.
- **Hangi parça ne zaman eğitilir?** Önce yalnız köprü (hizalama), sonra köprü ve dil modeli (talimat). Sıra gelişigüzel değildir; Bölüm 5'te gerekçesi var.
- **Neyi kaçırıyoruz?** Görüntü bağlama *N*ᵥ token ekler. Çözünürlük arttıkça maliyet artar; model "evet" demeye eğilimli olabilir ve olmayan nesneyi görür (halüsinasyon). Ders 0031'de Qwen-VL ailesi aynı problemleri farklı çözer.

Gösterim: *X*ᵥ görüntü, *S* kenar uzunluğu (piksel), *P* yama kenarı, *N*ᵥ = (*S*/*P*)² görsel token sayısı, *d*ᵥ görü kodlayıcının çıktı boyutu, *d* dil modelinin gizli boyutu, `Z_v ∈ ℝ^(N_v×d_v)` kodlayıcı çıktısı, `H_v ∈ ℝ^(N_v×d)` görsel token'lar, *L* metin dizisinin token sayısı (yer tutucu 1 token sayılır), *T* dil modeline giren toplam uzunluk, 𝒜 kayıp hesaplanan konumların kümesi. Vektörler satır vektörüdür: *y* = *xW* (makalede *H*ᵥ = *W*·*Z*ᵥ; aynı işlem, sütun gösterimi).

### Sezgi

Dil modeli yalnız kendi gömme uzayındaki vektörleri okur. Görüntüyü ona "yabancı bir dilde yazılmış kelimeler" gibi vereceğiz. Görü kodlayıcı görüntüyü yama başına bir vektöre çevirir. İzdüşüm bu vektörleri dil modelinin sözlüğüne uyan bir uzaya taşır. Dil modeli bu vektörleri, sanki görüntüyü anlatan 576 kelimeymiş gibi, metin token'larının arasında okur.

- **Hizalama aşaması.** Çevirmeni (izdüşüm) eğitiriz. Dil modeli ve kodlayıcı sabittir. Çevirmen tek bir iş öğrenir: görüntüye bakıp altyazıyı söyletmek.
- **Talimat aşaması.** Çevirmen ve dil modeli birlikte eğitilir. Dil modeli artık görsel token'larla soru yanıtlamayı, konuşmayı ve adım adım akıl yürütmeyi öğrenir.
- **Veri.** Görüntüyü bilmeyen bir öğretmen (metin GPT-4) altyazıyı ve kutuları okuyup soru-cevap yazar. Öğrenci görüntüyü gerçekten görür. Öğrencinin eğitim hedefi öğretmenin metnidir.

![LLaVA yapısı: görüntü, donmuş görü kodlayıcı, izdüşüm, görsel token'lar, metin gömmeleri ve dil modeli](gorsel/k3-sek-01.png)

*Şekil 1. LLaVA'nın yapısı (makale Şekil 1). Görü kodlayıcı yama vektörlerini verir; izdüşüm bunları dil modelinin gömme boyutuna taşır. Elde edilen *N*ᵥ vektör, istemdeki tek `<image>` yer tutucusunun yerine konur. Dil modeli bu diziyi sıradan bir metin gibi okur.*

### Matematik: adım adım

#### 1. Görsel öznitelik ve görsel token sayısı (LLaVA §4.1)

![Türetme kartı: 1. Görsel öznitelik ve görsel token sayısı (LLaVA §4.1)](gorsel/k3-tur-01.png)

*Türetme kartı: Görsel öznitelik ve görsel token sayısı (LLaVA §4.1) (adımlar numaralı).*

#### 2. İzdüşüm: doğrusal ve iki katmanlı MLP

Makale (1) numaralı denklemi şöyle yazar: *H*ᵥ = *W*·*Z*ᵥ, *Z*ᵥ = *g*(*X*ᵥ). Bu derste satır gösterimiyle yazarız. Her yama vektörü aynı *W*'den geçer:

![Formül: H_v = Z_v W + \mathbf{1}b^\top, \qquad W\in\mathbb{R}^{d_v\times d},\ b\in\mathbb{R}^{d}.](gorsel/k3-form-01.png)

LLaVA-1.5 (§3.3) bunu iki katmanlı MLP ile değiştirir; arada GELU vardır:

![Formül: H_v = \mathrm{GELU}\!\left(Z_v W_1 + \mathbf{1}b_1^\top\right) W_2 + \mathbf{1}b_2^\top, \qquad W_1\in\mathbb{R}^{d_v\times d},\ W_2\in\mathbb{R}^{d\times d}.](gorsel/k3-form-02.png)

![Türetme kartı: 2. İzdüşüm: doğrusal ve iki katmanlı MLP](gorsel/k3-tur-02.png)

*Türetme kartı: İzdüşüm: doğrusal ve iki katmanlı MLP (adımlar numaralı).*

#### 3. Dizi kurma ve görsel token'ların yerleşimi (§4.2, (2), Tablo 2)

Her görüntü için çok turlu konuşma `(X_q^1, X_a^1, …, X_q^(T_c), X_a^(T_c))` vardır (`T_c`: tur sayısı; *T* ile karışmasın diye böyle yazıyoruz). *t*. turdaki talimat:

![Formül: X_{\text{instruct}}^t = \begin{cases} [X_q^1, X_v] \text{ ya da } [X_v, X_q^1] \ (\text{rastgele seç}), & t = 1,\\ X_q^t, & t > 1. \end{cases}](gorsel/k3-form-03.png)

Görüntü yalnız ilk turda vardır; sonraki turlarda dil modeli görüntüye önceki konumlara dikkat ederek ulaşır. Dizi biçimi (Tablo 2): sistem mesajı, `Human: X_instruct <STOP> Assistant: X_a <STOP>` ve böyle devam. Makalede `<STOP> = ###`; kodumuz Qwen'in `<|im_end|>` token'ını kullanır.

![Türetme kartı: 3. Dizi kurma ve görsel token'ların yerleşimi (§4.2, (2), Tablo 2)](gorsel/k3-tur-03.png)

*Türetme kartı: Dizi kurma ve görsel token'ların yerleşimi (§4.2, (2), Tablo 2) (adımlar numaralı).*

#### 4. Kayıp ve maskeleme (§4.2, (3); Ders 0018)

Makale, cevap token'larının olasılığını yazar:

\[ p(X\_a \mid X\_v, X\_{\text{instruct}}) = \prod\_{i=1}^{L\_a} p\_\theta\!\left(x\_i \mid X\_v,\, X\_{\text{instruct},

*L*ₐ cevap uzunluğu; her turun cevabı ve `<STOP>` hedef sayılır (Tablo 2: yalnız yeşil token'lar kayba girer). Kayıp, negatif log-olabilirliğin ortalamasıdır:

![Formül: \mathcal{L}(\theta) = -\frac{1}{|\mathcal{A}|}\sum_{t\in\mathcal{A}} \ln p_\theta\!\left(x_{t+1} \mid h_{\le t}\right),](gorsel/k3-form-04.png)

burada 𝒜, bir sonraki token'ı cevap olan konumların kümesidir.

![Türetme kartı: ](gorsel/k3-tur-04.png)

*Türetme kartı:  (adımlar numaralı).*

#### 5. İki aşamalı eğitim (§4.2; LLaVA-1.5 Ek A.3, Tablo 9)

Parametre kümeleri: *W* izdüşüm, *ϕ* dil modeli. Görü kodlayıcı iki aşamada da donmuştur.

![Türetme kartı: 5. İki aşamalı eğitim (§4.2; LLaVA-1.5 Ek A.3, Tablo 9)](gorsel/k3-tur-05.png)

*Türetme kartı: İki aşamalı eğitim (§4.2; LLaVA-1.5 Ek A.3, Tablo 9) (adımlar numaralı).*

#### 6. GPT-4 ile görsel talimat verisi (§3, Tablo 1, Tablo 14)

![Türetme kartı: 6. GPT-4 ile görsel talimat verisi (§3, Tablo 1, Tablo 14)](gorsel/k3-tur-06.png)

*Türetme kartı: GPT-4 ile görsel talimat verisi (§3, Tablo 1, Tablo 14) (adımlar numaralı).*

Kodda GPT-4 yerine **kurallı bir öğretmen** vardır. Sembolik girdi gerçekten Tablo 1'deki gibi iki parçadır (altyazı + normalleştirilmiş kutular); öğretmen yalnız bu metni okur, görüntüyü bilmez. Dört tür üretir: konuşma (sayma, konum, var mı), ayrıntı, akıl yürütme (renge göre çıkarma) ve LLaVA-1.5'in biçim istemli kısa evet/hayır soruları.

#### 7. Yüksek çözünürlük: AnyRes ve token sayısı (LLaVA-1.5 §3.4, Ek A.1)

CLIP ViT-L-336 en fazla 336 piksel okur (576 token). Metin okuma ya da küçük nesne için bu azdır. ViT'nin konum gömmesini enterpole edip yeniden eğitmek yerine LLaVA-1.5-HD görüntüyü **döşemelere** böler.

![Türetme kartı: 7. Yüksek çözünürlük: AnyRes ve token sayısı (LLaVA-1.5 §3.4, Ek A.1)](gorsel/k3-tur-07.png)

*Türetme kartı: Yüksek çözünürlük: AnyRes ve token sayısı (LLaVA-1.5 §3.4, Ek A.1) (adımlar numaralı).*

Makale (§5.2) 448 piksele çıkıldığında "ayrıntılı betimle" sorusundaki halüsinasyonun belirgin azaldığını bildirir. Yorum: model ayrıntıyı seçemeyecek kadar küçük çözünürlükte eğitim verisindeki ince ayrıntıyı ezberleyip uydurmayı öğrenir; çözünürlük artınca ezber yerine gerçekten görür.

![AnyRes: 672 çarpı 448 görüntünün 224 piksellik altı döşemeye bölünmesi ve token sayısı](gorsel/k3-sek-02.png)

*Şekil 2. LLaVA-1.5-HD'de 672×448 görüntünün token sayısı (makale Şekil 2 ve Ek A.1). Her döşeme 16×16 vektör verir; harita satır sonu token'larıyla düzleştirilir; küçültülmüş görüntünün 256 vektörü küresel bağlam olarak eklenir.*

#### 8. Q-Former mı, MLP mi? Token sayısı ve bilgi kaybı

İki tasarım aynı problemi farklı çözer: BLIP-2 (Ders 0029) 32 sorguyla sıkıştırır; LLaVA sıkıştırmaz.

![Türetme kartı: 8. Q-Former mı, MLP mi? Token sayısı ve bilgi kaybı](gorsel/k3-tur-08.png)

*Türetme kartı: Q-Former mı, MLP mi? Token sayısı ve bilgi kaybı (adımlar numaralı).*

#### 9. Nesne halüsinasyonu ve POPE ölçütü (LLaVA-1.5 §4.1, §5.2)

**Nesne halüsinasyonu:** modelin görüntüde olmayan bir nesneyi var saymasıdır. POPE, bunu evet/hayır sorusuna çevirir: "Is there a ⟨nesne⟩ in the image?". Görüntüdeki nesneler için doğru cevap *evet* (pozitif), görüntüde olmayan nesneler için *hayır* (negatif) olur. Negatif nesneler üç yolla seçilir:

- **Rastgele:** görüntüde olmayan nesnelerden rastgele.
- **Popüler (yaygın):** veri kümesinde en sık geçen, görüntüde olmayan nesneler.
- **Çekişmeli:** görüntüdeki nesnelerle en sık birlikte geçen, ama görüntüde olmayan nesneler. Model birlikte-görülme önselinden "evet" der; dil önselinin en sert sınaması budur.

Makale (§4.1) POPE'u COCO'dan örneklenmiş bu üç alt kümede F1 ile raporlar. Bu derste kodda üç seçim kuralı sentetik şekil verisinde aynen uygulanır; POPE'un kendi makalesi bu dersin kaynağı değildir, tanım LLaVA-1.5'in özetinden ve kodun uygulamasından alınmıştır.

![Türetme kartı: 9. Nesne halüsinasyonu ve POPE ölçütü (LLaVA-1.5 §4.1, §5.2)](gorsel/k3-tur-09.png)

*Türetme kartı: Nesne halüsinasyonu ve POPE ölçütü (LLaVA-1.5 §4.1, §5.2) (adımlar numaralı).*

### Elle örnek

#### A. Maskeli kayıp (sözlük: 0 red, 1 blue, 2 circle, 3 <stop>)

Dizi: [*u*, *v*₁, *v*₂, *q*, *a*₁, *a*₂, *e*], yani sistem/kullanıcı öneki *u*, iki görsel token, soru *q*, cevap *a*₁ = red, *a*₂ = circle, durdurma *e*. *L*'yi sayarken görsel vektörler zaten yerleştirilmiştir: *T* = 7. Etiketler: [−100, −100, −100, −100, 0, 2, 3]. Kaydırma: konum *t* *x*ₜ₊₁'i tahmin eder; *t* = 3, 4, 5 konumlarının hedefi 0, 2, 3'tür; *t* = 0, 1, 2 hedefsizdir.

![Türetme kartı: A. Maskeli kayıp (sözlük: 0 red, 1 blue, 2 circle, 3 <stop>)](gorsel/k3-tur-10.png)

*Türetme kartı: A. Maskeli kayıp (sözlük: 0 red, 1 blue, 2 circle, 3 <stop>) (adımlar numaralı).*

#### B. Görsel token sayıları ve dizi uzunluğu

- ViT-L/14, 224: 224/14 = 16, 16² = 256. 336: 24² = 576. SigLIP B/16, 224: 14² = 196.
- HD, 672×448: 6·256 + 256 + 32 = 1824.
- Dizi: metin *L* = 36 token, *N*ᵥ = 196: *T* = 36 − 1 + 196 = 231. Kod bölüm 4: birleşik gömme (2, 231, 896); ikinci örnek dolgulanmıştır.

#### C. İzdüşüm parametre sayısı

- ViT-L (1024) → 7B (4096). Doğrusal: 1024·4096 + 4096 = 4 198 400. MLP: +4096·4096 + 4096 = 16 781 312 ek; toplam 20 979 712.
- Bu derste SigLIP (768) → Qwen2.5-0.5B (896). Doğrusal: 768·896 + 896 = 689 024. MLP: +896² + 896 = 803 712 ek; toplam 1 492 736.

#### D. POPE: karışıklık matrisinden ölçütler

*n* = 12 soru, 6 pozitif, 6 negatif. Sonuç: *TP* = 5, *FN* = 1, *FP* = 2, *TN* = 4.

![Türetme kartı: D. POPE: karışıklık matrisinden ölçütler](gorsel/k3-tur-11.png)

*Türetme kartı: D. POPE: karışıklık matrisinden ölçütler (adımlar numaralı).*

#### E. Bağlam bedeli

Vicuna-7B türü model: 0,5 MiB / token (Bölüm 8). 576 token: 576·0,5 = 288 MiB. 1824 token: 1824·0,5 = 912 MiB. 32 token: 16 MiB. İlk iki fark 624 MiB'dir.

### Kod

Dosya: `asama-7/kod/0030_kucuk_llava.py`. Tohum sabit (0). Betik `araclar/gpu_calistir.py` ile çalışır (tek GPU süreci, bellek kapısı). Model boyutları ve adım sayıları tek çalıştırma 10 dakika sınırı içinde kalacak biçimde küçültülmüştür; makalenin 595K / 158K veri ve milyonlarca adımı yerine 3000 görüntü, aşama 1'de 400, aşama 2'de 800 adım. Bellek: aşama 2'de gradyan kontrol noktası (gradient checkpointing) açıktır; kapalıyken tepe bellek 7,3 GB'a çıkmıştı (Ders 0018'deki ödünleşim: hesap artar, bellek düşer). Doğrulamalar eşikle yazılır; eşik aşılırsa betik durur.

Sistem: donmuş `google/siglip-base-patch16-224` (196 görsel token, *d*ᵥ = 768) + eğitilen izdüşüm + `Qwen/Qwen2.5-0.5B-Instruct` (*d* = 896). Veri: kodda çizilen 224×224 görüntüler. Her görüntüde 1-3 nesne (4 renk × 3 şekil = 12 sınıf), 2×2 ızgaranın hücrelerine yerleşir. Nesneler eşit sıklıkta değildir (popüler nesneler) ve bazı çiftler birlikte sık görülür; bu, POPE'un "popüler" ve "çekişmeli" kiplerini anlamlı kılar.

Satır satır önemli noktalar:

- `sembolik(nesneler)`: öğretmene giden metin; altyazı ve normalleştirilmiş kutu satırı. `ogretmen(...)` yalnız bu metni okur (`sembolden_oku`), görüntü pikseli yoktur. Dört tür: konuşma, ayrıntı, akıl yürütme, biçim istemli kısa evet/hayır.
- `oznitelik(...)`: `output_hidden_states=True` ile sondan bir önceki katmanı (`hidden_states[-2]`) alır. Kodlayıcı bir kez çalışır, öznitelikler önbelleğe alınır; çünkü kodlayıcı iki aşamada da donuktur.
- `dizi_kur(...)`: konuşmayı token kimliklerine çevirir. Etiket yalnız asistan cevabı ve `<|im_end|>` için gerçek kimliktir; gerisi −100. İlk turda görüntü sorudan önce ya da sonra gelir (denklem 2).
- `Izdusum`: `mlp=False` tek `Linear`; `mlp=True` `Linear → GELU → Linear`.
- `birlestir(...)`: yer tutucu konumu *p*'yi bulur, gömmeyi \([e\_{p}]\) yapar, etiketi aynı yerde *N*ᵥ tane −100 ile genişletir, sağdan dolgu yapar. Çıktı: gömme, dikkat maskesi, etiket.
- `maskeli_kayip(...)`: son gizli durumu `llm.model` ile alır, yalnız etiketli konumlara `lm_head` uygular (sözlük 151 binlik; bütün konumlara uygulamak belleği gereksiz şişirir), ortalama çapraz entropiyi hesaplar. Kodun 4. bölümü bu kaybı Hugging Face'in `labels=` kaybıyla karşılaştırır; fark 0 olmalıdır.
- `egit(...)`: AdamW, ağırlık sönümü 0, %3 ısınma, kosinüs çizelgesi. İlk adımda donmuş dil modeli parametrelerinde gradyan olan tensör sayısını (0) ve izdüşümün gradyan normunu yazar.
- Aşama 1: doğrusal (2·10⁻³) ve MLP (10⁻³, LLaVA-1.5'te yarıya inmiş) izdüşüm; yalnız altyazı verisi. Aşama 2: izdüşüm 2·10⁻⁵, LoRA 2·10⁻⁴; talimat verisi.
- `uret(...)`: gömmeyi doğrudan `generate(inputs_embeds=...)`'e verir; açgözlü (greedy) kod çözme.
- `pope_olc(...)`: sorudan sonra ilk token'ın logit'inde "Yes" ile "No" karşılaştırılır. `top1_disi`, ilk token'ın en olası seçiminin "Yes" ya da "No" olmadığı soruların oranıdır: model biçim istemini izlemiyorsa yüksek çıkar.
- `bos=True`: aynı sorular boş görüntüyle; dil önseli taban çizgisi.

```
"""Ders 0030 — LLaVA: görsel talimat ince ayarı. Küçük LLaVA tarzı model.

Donmuş SigLIP görü kodlayıcı + eğitilen izdüşüm (doğrusal ya da iki katmanlı MLP)
+ küçük açık dil modeli (Qwen2.5-0.5B-Instruct). Veri: kodda üretilen şekil
görüntüleri ve onların sembolik açıklamaları (altyazı + kutu).

Çalıştırma (depo kökünden, GPU kilidi ve bellek kapısı ile):
    asama-7\\.venv-gpu\\Scripts\\python.exe araclar\\gpu_calistir.py ^
        asama-7\\.venv-gpu\\Scripts\\python.exe asama-7\\kod\\0030_kucuk_llava.py
Çıktı: kod/cikti/0030_cikti.txt ve kod/cikti/0030_*.png. Tohum sabit.
"""
import math
import platform
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import peft  # noqa: E402
import transformers  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import (AutoImageProcessor, AutoModelForCausalLM,  # noqa: E402
                          AutoTokenizer, SiglipVisionModel)

sys.stdout.reconfigure(encoding="utf-8")
KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
OPENCV = KOK.parents[1] / "asama-4" / "veri" / "opencv"
GORU, DIL = "google/siglip-base-patch16-224", "Qwen/Qwen2.5-0.5B-Instruct"
TOHUM = 0
random.seed(TOHUM)
np.random.seed(TOHUM)
torch.manual_seed(TOHUM)
cihaz = torch.device("cuda")
BAS = time.time()


def baslik(s):
    print(f"\n=== {s} ===", flush=True)


def esik(ad, deger, sinir, buyuk=False):
    """Doğrulamayı eşiğiyle yazar. buyuk=True: değer sınırdan büyük olmalı. Aşılırsa durur."""
    tamam = deger > sinir if buyuk else deger < sinir
    isaret = ">" if buyuk else "<"
    print(f"{ad}: {deger:.4g} (eşik {isaret} {sinir:g}) {'GEÇTİ' if tamam else 'KALDI'}")
    assert tamam, ad


print(f"Python {platform.python_version()}, torch {torch.__version__}, "
      f"transformers {transformers.__version__}, peft {peft.__version__}")
print(f"GPU: {torch.cuda.get_device_name(0)}")

# ---------------------------------------------------------------------------
baslik("1. Elle örnek: maskeli kayıp, token sayısı, izdüşüm parametresi, POPE ölçüleri")
# Sözlük: 0 red, 1 blue, 2 circle, 3 <stop>. Dizi: [u, v1, v2, q, a1, a2, e].
etiket = torch.tensor([-100, -100, -100, -100, 0, 2, 3])        # yalnız cevap ve durdurma
logit = torch.zeros(7, 4)
logit[3] = torch.tensor([2.0, 0.5, 0.0, -1.0])                    # a1'i tahmin eden konum
logit[4] = torch.tensor([0.0, 0.0, 1.5, 0.5])                     # a2'yi tahmin eden konum
logit[5] = torch.tensor([0.0, -1.0, 0.0, 1.0])                    # e'yi tahmin eden konum
kaydir_logit, kaydir_etiket = logit[:-1], etiket[1:]               # t konumu t+1'i tahmin eder
lp = F.log_softmax(kaydir_logit, dim=-1)
for t in range(6):
    if kaydir_etiket[t] != -100:
        print(f"konum {t} -> hedef {kaydir_etiket[t].item()}: "
              f"p = {lp[t, kaydir_etiket[t]].exp().item():.4f}, -ln p = {-lp[t, kaydir_etiket[t]].item():.4f}")
kayip_el = F.cross_entropy(kaydir_logit, kaydir_etiket, ignore_index=-100)
print(f"maskeli ortalama kayıp = {kayip_el.item():.4f}")

for ad, cozunurluk, yama in [("LLaVA (ViT-L/14, 224)", 224, 14), ("LLaVA-1.5 (ViT-L/14, 336)", 336, 14),
                             ("bu ders (SigLIP B/16, 224)", 224, 16)]:
    print(f"{ad}: ({cozunurluk}/{yama})^2 = {(cozunurluk // yama) ** 2} görsel token")
doseme = (672 // 224) * (448 // 224)
hd = doseme * 256 + 256 + 448 // 14
print(f"LLaVA-1.5-HD 672x448: {doseme} döşeme x 256 + küresel 256 + satır sonu {448 // 14} = {hd}")
for ad, d_v, d_l in [("ViT-L (1024) -> 7B LLM (4096)", 1024, 4096), ("bu ders: SigLIP (768) -> Qwen 0.5B (896)", 768, 896)]:
    dogrusal = d_v * d_l + d_l
    mlp = dogrusal + d_l * d_l + d_l
    print(f"{ad}: doğrusal {dogrusal:,}, iki katmanlı MLP {mlp:,}")
TP, FN, FP, TN = 5, 1, 2, 4
P, R = TP / (TP + FP), TP / (TP + FN)
print(f"POPE elle: doğruluk {(TP + TN) / 12:.4f}, kesinlik {P:.4f}, duyarlık {R:.4f}, "
      f"F1 {2 * P * R / (P + R):.4f}, evet oranı {(TP + FP) / 12:.4f}")

# ---------------------------------------------------------------------------
baslik("2. Sentetik veri: şekiller, sembolik açıklama, üç talimat türü")
RENKLER = {"red": (220, 40, 40), "green": (40, 160, 60), "blue": (40, 80, 220), "yellow": (230, 200, 30)}
SEKILLER = ["circle", "square", "triangle"]
NESNELER = [f"{r} {s}" for r in RENKLER for s in SEKILLER]            # 12 nesne sınıfı
HUCRE = ["top left", "top right", "bottom left", "bottom right"]         # 2x2 ızgara
AGIRLIK = np.array([1.0 / (i + 1) ** 0.6 for i in range(len(NESNELER))])
AGIRLIK /= AGIRLIK.sum()                                                 # popüler nesneler daha sık
ESLER = {"red circle": "blue square", "green triangle": "yellow circle"}  # sık birlikte görülen çiftler


def sahne_uret(rng):
    n = rng.choice([1, 2, 3], p=[0.3, 0.4, 0.3])
    secilen = [NESNELER[rng.choice(len(NESNELER), p=AGIRLIK)]]
    if n >= 2 and secilen[0] in ESLER and rng.random() < 0.7:
        secilen.append(ESLER[secilen[0]])
    while len(secilen) < n:
        aday = NESNELER[rng.choice(len(NESNELER), p=AGIRLIK)]
        if aday not in secilen:
            secilen.append(aday)
    hucreler = rng.permutation(4)[:n]
    nesneler = []
    for ad, h in zip(secilen, hucreler):
        s = int(rng.integers(44, 72))                                    # kenar uzunluğu (piksel)
        pay = 56 - s // 2 - 4
        cx = 56 + 112 * (h % 2) + int(rng.integers(-pay, pay + 1))
        cy = 56 + 112 * (h // 2) + int(rng.integers(-pay, pay + 1))
        kutu = [cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2]
        nesneler.append({"ad": ad, "hucre": int(h), "kutu": kutu})
    nesneler.sort(key=lambda o: o["hucre"])                              # altyazı sırası: okuma sırası
    return nesneler


def ciz(nesneler, rng):
    zemin = int(rng.integers(215, 245))
    img = np.full((224, 224, 3), zemin, np.uint8)
    for o in nesneler:
        renk, sekil = o["ad"].split()
        x1, y1, x2, y2 = o["kutu"]
        c = RENKLER[renk]
        if sekil == "circle":
            cv2.circle(img, ((x1 + x2) // 2, (y1 + y2) // 2), (x2 - x1) // 2, c, -1, cv2.LINE_AA)
        elif sekil == "square":
            cv2.rectangle(img, (x1, y1), (x2, y2), c, -1)
        else:
            nokta = np.array([[(x1 + x2) // 2, y1], [x1, y2], [x2, y2]], np.int32)
            cv2.fillPoly(img, [nokta], c, cv2.LINE_AA)
    return img


def altyazi(nesneler):
    adlar = [f"a {o['ad']}" for o in nesneler]
    return adlar[0] + "." if len(adlar) == 1 else ", ".join(adlar[:-1]) + " and " + adlar[-1] + "."


def sembolik(nesneler):
    """GPT-4'e verilen bağlamın karşılığı: altyazı + normalize kutular (görüntünün kendisi yok)."""
    kutular = ", ".join(f"{o['ad']}: [" + ", ".join(f"{v / 224:.3f}" for v in o["kutu"]) + "]" for o in nesneler)
    return f"Caption: {altyazi(nesneler)}\nBoxes: {kutular}"


KISA = " Answer the question using a single word or phrase."
BETIMLE = ["Describe the image briefly.", "Give a short caption for the image.", "What is in the picture?"]


def sembolden_oku(metin):
    """Öğretmen yalnız sembolik metni okur: kutu satırından ad ve konum çıkarır."""
    nesneler = []
    for parca in metin.split("Boxes: ")[1].split("], "):
        ad, kutu = parca.split(": [")
        x1, y1, x2, y2 = [float(v) for v in kutu.strip("]").split(", ")]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        nesneler.append((ad, HUCRE[(cy > 0.5) * 2 + (cx > 0.5)]))
    return nesneler


def ogretmen(metin, rng):
    """GPT-4'ün yerine kurallı öğretmen: sembolik metinden LLaVA'nın üç türünü ve LLaVA-1.5'in kısa VQA türünü üretir."""
    nesneler = sembolden_oku(metin)
    adlar = [a for a, _ in nesneler]
    yok = [a for a in NESNELER if a not in adlar]
    tur = str(rng.choice(["konusma", "ayrinti", "akil", "kisa"], p=[0.35, 0.15, 0.2, 0.3]))
    if tur == "kisa":                                                    # LLaVA-1.5: kısa cevaplı VQA + biçim istemi
        sorular = [(f"Is there a {a} in the image?{KISA}", "Yes") for a in adlar]
        sorular += [(f"Is there a {a} in the image?{KISA}", "No")
                    for a in rng.choice(yok, size=len(adlar), replace=False)]
        secim = rng.permutation(len(sorular))[:4]
        return tur, [sorular[i] for i in secim]
    if tur == "konusma":
        sorular = [(f"How many shapes are there?{KISA}", str(len(adlar)))]
        for a, h in nesneler:
            sorular.append((f"Where is the {a}?", f"The {a} is in the {h}."))
            sorular.append((f"Is there a {a} in the image?{KISA}", "Yes"))
        for a in rng.choice(yok, size=len(adlar), replace=False):
            sorular.append((f"Is there a {a} in the image?{KISA}", "No"))
        secim = rng.permutation(len(sorular))[:3]
        return tur, [sorular[i] for i in secim]
    if tur == "ayrinti":
        cumle = " ".join(f"A {a} is in the {h}." for a, h in nesneler)
        return tur, [("Describe the image in detail.",
                      f"The image shows {len(adlar)} shape{'s' if len(adlar) > 1 else ''} on a gray background. {cumle}")]
    renk = rng.choice(list(RENKLER))
    giden = [a for a in adlar if a.startswith(renk)]
    kalan = [a for a in adlar if not a.startswith(renk)]
    cevap = (f"The image contains {', '.join(adlar)}. The {renk} shapes are "
             f"{', '.join(giden) if giden else 'none'}. Removing them leaves {len(kalan)} shape"
             f"{'' if len(kalan) == 1 else 's'}" + (f": {', '.join(kalan)}." if kalan else "."))
    return "akil", [(f"If all {renk} shapes were removed, what would remain? Explain step by step.", cevap)]


rng = np.random.default_rng(TOHUM)
N_EGT, N_TEST = 3000, 200
sahneler = [sahne_uret(rng) for _ in range(N_EGT + N_TEST)]
goruntuler = [ciz(s, rng) for s in sahneler]
egt, test = list(range(N_EGT)), list(range(N_EGT, N_EGT + N_TEST))
sayim = Counter(o["ad"] for i in egt for o in sahneler[i])
birlikte = Counter()
for i in egt:
    adlar = [o["ad"] for o in sahneler[i]]
    for a in adlar:
        for b in adlar:
            if a != b:
                birlikte[(a, b)] += 1
print(f"eğitim {N_EGT}, test {N_TEST} görüntü; görüntü başına ortalama nesne "
      f"{np.mean([len(s) for s in sahneler]):.2f}")
print("en sık 3 nesne:", sayim.most_common(3))
print("en sık birlikte görülen çift:", birlikte.most_common(1))
print("örnek sembolik bağlam (görüntü 0):\n" + sembolik(sahneler[0]))
for tur_ornek in range(3):
    tur, konusma = ogretmen(sembolik(sahneler[tur_ornek]), np.random.default_rng(10 + tur_ornek))
    print(f"[{tur}] görüntü {tur_ornek} ({altyazi(sahneler[tur_ornek])}) " + " | ".join(f"S: {q} C: {a}" for q, a in konusma))
turler = Counter(str(ogretmen(sembolik(sahneler[i]), np.random.default_rng(i))[0]) for i in egt)
print("talimat türü sayıları:", dict(turler))

fig, eksen = plt.subplots(2, 3, figsize=(9, 6.4))
for k, ax in enumerate(eksen.flat):
    ax.imshow(goruntuler[k])
    ax.set_title(altyazi(sahneler[k]), fontsize=8, wrap=True)
    ax.axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0030_ornek_goruntuler.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------------------
baslik("3. Donmuş SigLIP: görsel öznitelik ve şekil denetimi")
islemci = AutoImageProcessor.from_pretrained(GORU)
goru = SiglipVisionModel.from_pretrained(GORU, dtype=torch.float16).to(cihaz).eval()
goru.requires_grad_(False)
KATMAN = -2                                                              # sondan bir önceki katman (LLaVA §5.2)


@torch.no_grad()
def oznitelik(resimler, bs=64):
    parca = []
    for i in range(0, len(resimler), bs):
        px = islemci(images=resimler[i:i + bs], return_tensors="pt")["pixel_values"].to(cihaz, torch.float16)
        if i == 0:
            print("pixel_values:", tuple(px.shape))
        cikis = goru(pixel_values=px, output_hidden_states=True)
        parca.append(cikis.hidden_states[KATMAN].cpu())
    return torch.cat(parca)


Z = oznitelik(goruntuler)
N_V, D_V = Z.shape[1], Z.shape[2]
print("Z_v (tüm görüntüler):", tuple(Z.shape), Z.dtype)
esik("görsel token sayısı farkı |N_v - (224/16)^2|", abs(N_V - (224 // 16) ** 2), 0.5)
Z_bos = oznitelik([np.full((224, 224, 3), 230, np.uint8)])            # boş görüntü (dil önseli denetimi)

# ---------------------------------------------------------------------------
baslik("4. Dil modeli, <image> yer tutucusu, dizi kurma ve kayıp maskesi")
tok = AutoTokenizer.from_pretrained(DIL)
llm = AutoModelForCausalLM.from_pretrained(DIL, dtype=torch.bfloat16).to(cihaz)
llm.requires_grad_(False)
D_L = llm.config.hidden_size
GORSEL = tok.convert_tokens_to_ids("<|image_pad|>")                       # LLaVA'daki <image> yer tutucusu
SON = tok.convert_tokens_to_ids("<|im_end|>")
EVET, HAYIR = tok.convert_tokens_to_ids("Yes"), tok.convert_tokens_to_ids("No")
print(f"LLM gizli boyutu {D_L}, katman {llm.config.num_hidden_layers}, "
      f"yer tutucu id {GORSEL}, durdurma id {SON}, Yes/No id {EVET}/{HAYIR}")
SISTEM = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"


def dizi_kur(konusma, rng=None):
    """Konuşmayı token kimliğine çevirir. Etiket: yalnız asistan cevabı + <|im_end|>; gerisi -100.
    İlk turda görüntü sorudan önce ya da sonra gelir (LLaVA denklem 2)."""
    ids, lab = [], []

    def ekle(metin, ogren):
        parca = tok.encode(metin, add_special_tokens=False)
        ids.extend(parca)
        lab.extend(parca if ogren else [-100] * len(parca))

    ekle(SISTEM, False)
    for t, (soru, cevap) in enumerate(konusma):
        ekle("<|im_start|>user\n", False)
        if t == 0:
            once = rng is None or rng.random() < 0.5
            ekle(("<|image_pad|>\n" + soru) if once else (soru + "\n<|image_pad|>"), False)
        else:
            ekle(soru, False)
        ekle("<|im_end|>\n<|im_start|>assistant\n", False)
        if cevap is None:                                                 # çıkarım: cevap modele kalır
            break
        ekle(cevap + "<|im_end|>", True)
        ekle("\n", False)
    return ids, lab


class Izdusum(nn.Module):
    """LLaVA: H_v = W Z_v (doğrusal). LLaVA-1.5: iki katmanlı MLP, arada GELU."""

    def __init__(self, d_v, d_l, mlp=True):
        super().__init__()
        self.ag = nn.Sequential(nn.Linear(d_v, d_l), nn.GELU(), nn.Linear(d_l, d_l)) if mlp else nn.Linear(d_v, d_l)

    def forward(self, z):
        return self.ag(z)


def birlestir(izd, z, diziler):
    """Yer tutucu token'ı N_v görsel token ile değiştirir; sağdan dolgu yapar.
    Döner: gömme (B, T, D_L), dikkat maskesi (B, T), etiket (B, T)."""
    H_v = izd(z.to(cihaz, torch.float32)).to(torch.bfloat16)            # (B, N_v, D_L)
    tablo = llm.get_input_embeddings()
    gommeler, etiketler = [], []
    for b, (ids, lab) in enumerate(diziler):
        p = ids.index(GORSEL)
        e = tablo(torch.tensor(ids, device=cihaz))
        gommeler.append(torch.cat([e[:p], H_v[b], e[p + 1:]]))
        etiketler.append(torch.tensor(lab[:p] + [-100] * H_v.shape[1] + lab[p + 1:], device=cihaz))
    T = max(len(g) for g in gommeler)
    emb = torch.zeros(len(diziler), T, D_L, device=cihaz, dtype=torch.bfloat16)
    maske = torch.zeros(len(diziler), T, device=cihaz, dtype=torch.long)
    etk = torch.full((len(diziler), T), -100, device=cihaz)
    for b, (g, l) in enumerate(zip(gommeler, etiketler)):
        emb[b, :len(g)], maske[b, :len(g)], etk[b, :len(l)] = g, 1, l
    return emb, maske, etk


def maskeli_kayip(emb, maske, etk):
    """Kaydır, yalnız etiketli konumlarda lm_head uygula, ortalama çapraz entropi."""
    h = llm.model(inputs_embeds=emb, attention_mask=maske).last_hidden_state
    h, hedef = h[:, :-1], etk[:, 1:]
    secim = hedef != -100
    logit = llm.lm_head(h[secim]).float()
    return F.cross_entropy(logit, hedef[secim])


ornek_rng = np.random.default_rng(1)
diziler = [dizi_kur([(BETIMLE[0], altyazi(sahneler[i]))]) for i in (0, 1)]
ids0 = diziler[0][0]
print("örnek dizi (görüntü 0):", repr(tok.decode(ids0)))
print("metin uzunluğu:", len(ids0), " etiketli token:", sum(l != -100 for l in diziler[0][1]),
      " cevap token'ı:", repr(tok.decode([t for t, l in zip(*diziler[0]) if l != -100])))
izd_den = Izdusum(D_V, D_L).to(cihaz)
emb, maske, etk = birlestir(izd_den, Z[[0, 1]], diziler)
print("H_v:", tuple(izd_den(Z[[0]].to(cihaz, torch.float32)).shape), " birleşik gömme:", tuple(emb.shape))
esik("gömme uzunluğu farkı |T - (metin - 1 + N_v)|", abs(int(maske[0].sum()) - (len(ids0) - 1 + N_V)), 0.5)
p0 = ids0.index(GORSEL)
esik("görsel konumlarda etiketli token sayısı", int((etk[0, p0:p0 + N_V] != -100).sum()), 0.5)
with torch.no_grad():
    k1 = maskeli_kayip(emb, maske, etk)
    k2 = llm(inputs_embeds=emb, attention_mask=maske, labels=etk).loss.float()
print(f"kendi maskeli kaybımız {k1.item():.5f}, HF labels kaybı {k2.item():.5f}")
esik("iki kayıp farkı", abs(k1 - k2).item(), 2e-2)

# ---------------------------------------------------------------------------
baslik("5. Birinci aşama: hizalama ön eğitimi (yalnız izdüşüm eğitilir)")


def egit(izd, parametreler, adim, lr, veri_fn, bs, etiket_adi):
    """AdamW + %3 warmup + kosinüs. veri_fn(indeksler, rng) -> dizi listesi."""
    opt = torch.optim.AdamW(parametreler, lr=lr, weight_decay=0.0)
    isinma = max(1, int(0.03 * adim))
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / isinma if s < isinma else 0.5 * (1 + math.cos(math.pi * (s - isinma) / (adim - isinma))))
    rng_e = np.random.default_rng(TOHUM + 7)
    gecmis, t0 = [], time.time()
    llm.train()                                                          # LoRA dropout yalnız train kipinde çalışır
    for s in range(adim):
        idx = rng_e.choice(egt, size=bs, replace=False)
        emb, maske, etk = birlestir(izd, Z[torch.as_tensor(idx)], veri_fn(idx, rng_e))
        kayip = maskeli_kayip(emb, maske, etk)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        if s == 0:
            llm_grad = sum(p.grad is not None for p in llm.parameters() if not p.requires_grad)
            print(f"[{etiket_adi}] ilk adım: donmuş LLM parametresinde grad olan tensör sayısı = {llm_grad}, "
                  f"izdüşüm grad normu = {torch.norm(torch.stack([p.grad.norm() for p in izd.parameters()])).item():.4f}")
        opt.step()
        plan.step()
        gecmis.append(kayip.item())
        if (s + 1) % (adim // 4) == 0:
            print(f"[{etiket_adi}] adım {s + 1}/{adim}: kayıp (son 25 ort.) {np.mean(gecmis[-25:]):.4f}, "
                  f"{time.time() - t0:.0f} s")
    llm.eval()
    print(f"[{etiket_adi}] eğitim sonu, o ana kadarki tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    return gecmis


def altyazi_verisi(idx, r):
    return [dizi_kur([(BETIMLE[r.integers(len(BETIMLE))], altyazi(sahneler[i]))], r) for i in idx]


@torch.no_grad()
def test_kaybi(izd, veri_fn):
    r = np.random.default_rng(99)
    k = [maskeli_kayip(*birlestir(izd, Z[test[i:i + 25]], veri_fn(test[i:i + 25], r))).item() for i in range(0, N_TEST, 25)]
    return float(np.mean(k))


ADIM1, BS1 = 400, 16
eğri1 = {}
for mlp, lr in [(False, 2e-3), (True, 1e-3)]:                            # LLaVA: 2e-3 doğrusal; LLaVA-1.5: 1e-3 MLP
    torch.manual_seed(TOHUM)
    izd = Izdusum(D_V, D_L, mlp=mlp).to(cihaz)
    ad = "MLP" if mlp else "doğrusal"
    print(f"{ad} izdüşüm parametresi: {sum(p.numel() for p in izd.parameters()):,}")
    with torch.no_grad():
        once = test_kaybi(izd, altyazi_verisi)
    eğri1[ad] = egit(izd, list(izd.parameters()), ADIM1, lr, altyazi_verisi, BS1, ad)
    print(f"[{ad}] test altyazı kaybı: eğitim öncesi {once:.4f} -> sonrası {test_kaybi(izd, altyazi_verisi):.4f}")
    if mlp:
        izd_mlp = izd
    else:
        izd_dog = izd


@torch.no_grad()
def uret(izd, z, konusma, en_cok=60):
    ids, _ = dizi_kur(konusma)
    emb, maske, _ = birlestir(izd, z, [(ids, [-100] * len(ids))])
    cikis = llm.generate(inputs_embeds=emb, attention_mask=maske, max_new_tokens=en_cok, do_sample=False,
                         eos_token_id=SON, pad_token_id=tok.pad_token_id)
    return tok.decode(cikis[0], skip_special_tokens=True).strip()


def nesne_bul(metin):
    m = metin.lower()
    return {a for a in NESNELER if a in m}


ALTN = 50


def altyazi_olc(izd, n=ALTN):
    tam, uydurma, anilan = 0, 0, 0
    for i in test[:n]:
        bulunan = nesne_bul(uret(izd, Z[[i]], [(BETIMLE[0], None)]))
        gercek = {o["ad"] for o in sahneler[i]}
        tam += bulunan == gercek
        uydurma += len(bulunan - gercek)
        anilan += len(bulunan)
    return tam / n, uydurma / max(anilan, 1)


for ad, izd in [("doğrusal", izd_dog), ("MLP", izd_mlp)]:
    tam, uyd = altyazi_olc(izd)
    print(f"[{ad}] {ALTN} test görüntüsü: nesne kümesi tam eşleşme {tam:.2f}, anılan nesnelerde uydurma oranı {uyd:.3f}")
    if ad == "MLP":
        esik("MLP birinci aşama tam eşleşme", tam, 0.5, buyuk=True)
for i in test[:3]:
    print(f"test {i}: gerçek '{altyazi(sahneler[i])}' | model '{uret(izd_mlp, Z[[i]], [(BETIMLE[0], None)])}'")

# ---------------------------------------------------------------------------
baslik("6. POPE tarzı ölçüt: üç negatif örnekleme")


def pope_sorulari(kip, r):
    sorular = []
    populer = [a for a, _ in sayim.most_common()]
    for i in test:
        var = [o["ad"] for o in sahneler[i]]
        yok = [a for a in NESNELER if a not in var]
        if kip == "rastgele":
            neg = list(r.choice(yok, size=len(var), replace=False))
        elif kip == "popüler":
            neg = [a for a in populer if a in yok][:len(var)]
        else:                                                             # çekişmeli: en sık birlikte görülen
            puan = {a: sum(birlikte[(v, a)] for v in var) + 1e-3 * sayim[a] for a in yok}
            neg = sorted(yok, key=lambda a: -puan[a])[:len(var)]
        sorular += [(i, a, 1) for a in var] + [(i, a, 0) for a in neg]
    return sorular


@torch.no_grad()
def pope_olc(izd, sorular, bos=False, bs=32):
    tahmin, top1_disi = [], 0
    for k in range(0, len(sorular), bs):
        parti = sorular[k:k + bs]
        diziler = [dizi_kur([(f"Is there a {a} in the image?{KISA}", None)]) for _, a, _ in parti]
        z = Z_bos.expand(len(parti), -1, -1) if bos else Z[[i for i, _, _ in parti]]
        emb, maske, _ = birlestir(izd, z, [(d, [-100] * len(d)) for d, _ in diziler])
        h = llm.model(inputs_embeds=emb, attention_mask=maske).last_hidden_state
        son = h[torch.arange(len(parti)), maske.sum(1) - 1]
        logit = llm.lm_head(son).float()
        tahmin += (logit[:, EVET] > logit[:, HAYIR]).long().tolist()
        top1_disi += int((~torch.isin(logit.argmax(-1), torch.tensor([EVET, HAYIR], device=cihaz))).sum())
    y = np.array([e for _, _, e in sorular])
    t = np.array(tahmin)
    TP, FP = int(((t == 1) & (y == 1)).sum()), int(((t == 1) & (y == 0)).sum())
    TN, FN = int(((t == 0) & (y == 0)).sum()), int(((t == 0) & (y == 1)).sum())
    P = TP / max(TP + FP, 1)
    R = TP / max(TP + FN, 1)
    return {"doğ": (TP + TN) / len(y), "kes": P, "duy": R, "F1": 2 * P * R / max(P + R, 1e-9),
            "evet": t.mean(), "halüs": FP / max(FP + TN, 1), "top1_disi": top1_disi / len(y)}


r_pope = np.random.default_rng(123)
KIPLER = {k: pope_sorulari(k, r_pope) for k in ["rastgele", "popüler", "çekişmeli"]}
print("soru sayısı (her kip):", {k: len(v) for k, v in KIPLER.items()})
print("çekişmeli örnek, test görüntüsü", test[0], [(a, e) for i, a, e in KIPLER["çekişmeli"] if i == test[0]])
sonuc = {}


def pope_yaz(model_adi, izd, bos=False):
    for kip, sorular in KIPLER.items():
        m = pope_olc(izd, sorular, bos)
        sonuc[(model_adi, kip)] = m
        print(f"{model_adi:24s} {kip:9s} doğ {m['doğ']:.3f} kes {m['kes']:.3f} duy {m['duy']:.3f} "
              f"F1 {m['F1']:.3f} evet {m['evet']:.3f} halüs {m['halüs']:.3f} (Yes/No dışı top-1 {m['top1_disi']:.3f})")


pope_yaz("1. aşama (MLP)", izd_mlp)

# ---------------------------------------------------------------------------
baslik("7. İkinci aşama: uçtan uca talimat ince ayarı (izdüşüm + LoRA)")


def talimat_verisi(idx, r):
    return [dizi_kur(ogretmen(sembolik(sahneler[i]), r)[1], r) for i in idx]


ornek = talimat_verisi([5], np.random.default_rng(3))[0]
print("çok turlu örnek, etiketli kısım:", repr(tok.decode([t for t, l in zip(*ornek) if l != -100])))
llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # 2. aşama: tepe bellek 6 GB altı
llm.enable_input_require_grads()
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
llm_lora = get_peft_model(llm, lora)                                    # LoRA katmanları llm içine yerleşir
egitilen = sum(p.numel() for p in llm.parameters() if p.requires_grad)
print(f"LoRA eğitilen parametre {egitilen:,} / toplam {sum(p.numel() for p in llm.parameters()):,}; "
      f"izdüşüm {sum(p.numel() for p in izd_mlp.parameters()):,}")
izd_mlp.requires_grad_(True)
ADIM2, BS2 = 800, 8
print(f"2. aşama öncesi test talimat kaybı: {test_kaybi(izd_mlp, talimat_verisi):.4f}")

eğri2 = egit(izd_mlp, [{"params": list(izd_mlp.parameters()), "lr": 2e-5},             # izdüşüm: LLaVA'nın 2e-5'i
                      {"params": [p for p in llm.parameters() if p.requires_grad]}],   # LoRA: 2e-4
             ADIM2, 2e-4, talimat_verisi, BS2, "2. aşama")

print(f"2. aşama sonrası test talimat kaybı: {test_kaybi(izd_mlp, talimat_verisi):.4f}")
pope_yaz("2. aşama", izd_mlp)
pope_yaz("2. aşama, boş görüntü", izd_mlp, bos=True)

for i in test[:2]:
    print(f"test {i} ayrıntı: {uret(izd_mlp, Z[[i]], [('Describe the image in detail.', None)])}")
    print(f"test {i} akıl : {uret(izd_mlp, Z[[i]], [('If all red shapes were removed, what would remain? Explain step by step.', None)], 90)}")
meyve = cv2.cvtColor(cv2.resize(cv2.imread(str(OPENCV / "fruits.jpg")), (224, 224)), cv2.COLOR_BGR2RGB)
Z_meyve = oznitelik([meyve])
print(f"dağılım dışı (fruits.jpg) ayrıntı: {uret(izd_mlp, Z_meyve, [('Describe the image in detail.', None)])}")
print(f"toplam süre {time.time() - BAS:.0f} s")

# ---------------------------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
yumusat = lambda x: np.convolve(x, np.ones(20) / 20, mode="valid")  # noqa: E731
for ad, renk in [("doğrusal", "C0"), ("MLP", "C1")]:
    a1.plot(yumusat(eğri1[ad]), color=renk, label=ad)
a1.set_title("1. aşama: altyazı kaybı (yalnız izdüşüm)")
a1.set_xlabel("adım")
a1.set_ylabel("maskeli kayıp")
a1.set_yscale("log")
a1.legend()
a2.plot(yumusat(eğri2), color="C2")
a2.set_title("2. aşama: talimat kaybı (izdüşüm + LoRA)")
a2.set_xlabel("adım")
a2.set_yscale("log")
fig.tight_layout()
fig.savefig(CIKTI / "0030_egitim_kaybi.png", dpi=110)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.6))
modeller = ["1. aşama (MLP)", "2. aşama", "2. aşama, boş görüntü"]
for j, kip in enumerate(KIPLER):
    ax.bar(np.arange(3) + 0.27 * (j - 1), [sonuc[(m, kip)]["F1"] for m in modeller], 0.27, label=f"F1 {kip}")
ax.plot(np.arange(3), [sonuc[(m, "çekişmeli")]["evet"] for m in modeller], "kD", label="evet oranı (çekişmeli)")
ax.set_xticks(np.arange(3), modeller)
ax.set_ylim(0, 1.3)
ax.axhline(0.5, color="gray", lw=0.8, ls="--")
ax.legend(fontsize=8, loc="upper center", ncol=4)
ax.set_title("POPE tarzı ölçüt: F1 ve evet oranı")
fig.tight_layout()
fig.savefig(CIKTI / "0030_pope.png", dpi=110)
plt.close(fig)
print("PNG: 0030_ornek_goruntuler.png, 0030_egitim_kaybi.png, 0030_pope.png")

baslik("8. Eşikler")
TEPE = torch.cuda.max_memory_allocated()
esik("2. aşama rastgele F1", sonuc[("2. aşama", "rastgele")]["F1"], 0.75, buyuk=True)
esik("2. aşama çekişmeli F1", sonuc[("2. aşama", "çekişmeli")]["F1"], 0.65, buyuk=True)
esik("tepe GPU belleği (GB, bütün çalıştırma)", TEPE / 2**30, 6.0)
esik("1. aşama evet oranı (rastgele)", sonuc[("1. aşama (MLP)", "rastgele")]["evet"], 0.9, buyuk=True)
```

Gerçek çıktı (bu makinede, son çalıştırma):

```
Python 3.12.10, torch 2.15.0+cu132, transformers 5.23.0, peft 0.22.0
GPU: NVIDIA GeForce RTX 5070 Ti

=== 1. Elle örnek: maskeli kayıp, token sayısı, izdüşüm parametresi, POPE ölçüleri ===
konum 3 -> hedef 0: p = 0.7101, -ln p = 0.3423
konum 4 -> hedef 2: p = 0.5512, -ln p = 0.5956
konum 5 -> hedef 3: p = 0.5344, -ln p = 0.6265
maskeli ortalama kayıp = 0.5215
LLaVA (ViT-L/14, 224): (224/14)^2 = 256 görsel token
LLaVA-1.5 (ViT-L/14, 336): (336/14)^2 = 576 görsel token
bu ders (SigLIP B/16, 224): (224/16)^2 = 196 görsel token
LLaVA-1.5-HD 672x448: 6 döşeme x 256 + küresel 256 + satır sonu 32 = 1824
ViT-L (1024) -> 7B LLM (4096): doğrusal 4,198,400, iki katmanlı MLP 20,979,712
bu ders: SigLIP (768) -> Qwen 0.5B (896): doğrusal 689,024, iki katmanlı MLP 1,492,736
POPE elle: doğruluk 0.7500, kesinlik 0.7143, duyarlık 0.8333, F1 0.7692, evet oranı 0.5833

=== 2. Sentetik veri: şekiller, sembolik açıklama, üç talimat türü ===
eğitim 3000, test 200 görüntü; görüntü başına ortalama nesne 2.00
en sık 3 nesne: [('red circle', 1104), ('red square', 703), ('blue square', 640)]
en sık birlikte görülen çift: [(('blue square', 'red circle'), 378)]
örnek sembolik bağlam (görüntü 0):
Caption: a red square and a red circle.
Boxes: red square: [0.129, 0.174, 0.424, 0.469], red circle: [0.643, 0.719, 0.902, 0.978]
[kisa] görüntü 0 (a red square and a red circle.) S: Is there a red circle in the image? Answer the question using a single word or phrase. C: Yes | S: Is there a green square in the image? Answer the question using a single word or phrase. C: No | S: Is there a yellow triangle in the image? Answer the question using a single word or phrase. C: No | S: Is there a red square in the image? Answer the question using a single word or phrase. C: Yes
[konusma] görüntü 1 (a yellow square and a blue triangle.) S: Is there a yellow square in the image? Answer the question using a single word or phrase. C: Yes | S: Is there a blue square in the image? Answer the question using a single word or phrase. C: No | S: Is there a blue triangle in the image? Answer the question using a single word or phrase. C: Yes
[konusma] görüntü 2 (a yellow circle.) S: Where is the yellow circle? C: The yellow circle is in the bottom right. | S: How many shapes are there? Answer the question using a single word or phrase. C: 1 | S: Is there a yellow triangle in the image? Answer the question using a single word or phrase. C: No
talimat türü sayıları: {'akil': 606, 'konusma': 1028, 'kisa': 906, 'ayrinti': 460}

=== 3. Donmuş SigLIP: görsel öznitelik ve şekil denetimi ===
pixel_values: (64, 3, 224, 224)
Z_v (tüm görüntüler): (3200, 196, 768) torch.float16
görsel token sayısı farkı |N_v - (224/16)^2|: 0 (eşik < 0.5) GEÇTİ
pixel_values: (1, 3, 224, 224)

=== 4. Dil modeli, <image> yer tutucusu, dizi kurma ve kayıp maskesi ===
LLM gizli boyutu 896, katman 24, yer tutucu id 151655, durdurma id 151645, Yes/No id 9454/2753
örnek dizi (görüntü 0): '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|image_pad|>\nDescribe the image briefly.<|im_end|>\n<|im_start|>assistant\na red square and a red circle.<|im_end|>\n'
metin uzunluğu: 36  etiketli token: 9  cevap token'ı: 'a red square and a red circle.<|im_end|>'
H_v: (1, 196, 896)  birleşik gömme: (2, 231, 896)
gömme uzunluğu farkı |T - (metin - 1 + N_v)|: 0 (eşik < 0.5) GEÇTİ
görsel konumlarda etiketli token sayısı: 0 (eşik < 0.5) GEÇTİ
kendi maskeli kaybımız 4.31304, HF labels kaybı 4.31304
iki kayıp farkı: 0 (eşik < 0.02) GEÇTİ

=== 5. Birinci aşama: hizalama ön eğitimi (yalnız izdüşüm eğitilir) ===
doğrusal izdüşüm parametresi: 689,024
[doğrusal] ilk adım: donmuş LLM parametresinde grad olan tensör sayısı = 0, izdüşüm grad normu = 37.6575
[doğrusal] adım 100/400: kayıp (son 25 ort.) 0.0634, 17 s
[doğrusal] adım 200/400: kayıp (son 25 ort.) 0.0173, 34 s
[doğrusal] adım 300/400: kayıp (son 25 ort.) 0.0029, 51 s
[doğrusal] adım 400/400: kayıp (son 25 ort.) 0.0017, 67 s
[doğrusal] eğitim sonu, o ana kadarki tepe GPU belleği: 5.26 GB
[doğrusal] test altyazı kaybı: eğitim öncesi 3.7313 -> sonrası 0.0022
MLP izdüşüm parametresi: 1,492,736
[MLP] ilk adım: donmuş LLM parametresinde grad olan tensör sayısı = 0, izdüşüm grad normu = 28.8235
[MLP] adım 100/400: kayıp (son 25 ort.) 0.3738, 17 s
[MLP] adım 200/400: kayıp (son 25 ort.) 0.0417, 33 s
[MLP] adım 300/400: kayıp (son 25 ort.) 0.0163, 50 s
[MLP] adım 400/400: kayıp (son 25 ort.) 0.0070, 67 s
[MLP] eğitim sonu, o ana kadarki tepe GPU belleği: 5.29 GB
[MLP] test altyazı kaybı: eğitim öncesi 4.4747 -> sonrası 0.0062
[doğrusal] 50 test görüntüsü: nesne kümesi tam eşleşme 1.00, anılan nesnelerde uydurma oranı 0.000
[MLP] 50 test görüntüsü: nesne kümesi tam eşleşme 1.00, anılan nesnelerde uydurma oranı 0.000
MLP birinci aşama tam eşleşme: 1 (eşik > 0.5) GEÇTİ
test 3000: gerçek 'a green square, a yellow triangle and a blue circle.' | model 'a green square, a yellow triangle and a blue circle.'
test 3001: gerçek 'a blue circle.' | model 'a blue circle.'
test 3002: gerçek 'a red triangle and a red square.' | model 'a red triangle and a red square.'

=== 6. POPE tarzı ölçüt: üç negatif örnekleme ===
soru sayısı (her kip): {'rastgele': 752, 'popüler': 752, 'çekişmeli': 752}
çekişmeli örnek, test görüntüsü 3000 [('green square', 1), ('yellow triangle', 1), ('blue circle', 1), ('red circle', 0), ('red square', 0), ('red triangle', 0)]
1. aşama (MLP)           rastgele  doğ 0.500 kes 0.500 duy 1.000 F1 0.667 evet 1.000 halüs 1.000 (Yes/No dışı top-1 1.000)
1. aşama (MLP)           popüler   doğ 0.500 kes 0.500 duy 1.000 F1 0.667 evet 1.000 halüs 1.000 (Yes/No dışı top-1 1.000)
1. aşama (MLP)           çekişmeli doğ 0.500 kes 0.500 duy 1.000 F1 0.667 evet 1.000 halüs 1.000 (Yes/No dışı top-1 1.000)

=== 7. İkinci aşama: uçtan uca talimat ince ayarı (izdüşüm + LoRA) ===
çok turlu örnek, etiketli kısım: 'No<|im_end|>No<|im_end|>Yes<|im_end|>'
LoRA eğitilen parametre 8,798,208 / toplam 502,830,976; izdüşüm 1,492,736
2. aşama öncesi test talimat kaybı: 6.8371
[2. aşama] ilk adım: donmuş LLM parametresinde grad olan tensör sayısı = 0, izdüşüm grad normu = 45.3941
[2. aşama] adım 200/800: kayıp (son 25 ort.) 0.0590, 72 s
[2. aşama] adım 400/800: kayıp (son 25 ort.) 0.0303, 149 s
[2. aşama] adım 600/800: kayıp (son 25 ort.) 0.0102, 229 s
[2. aşama] adım 800/800: kayıp (son 25 ort.) 0.0167, 307 s
[2. aşama] eğitim sonu, o ana kadarki tepe GPU belleği: 5.29 GB
2. aşama sonrası test talimat kaybı: 0.0132
2. aşama                 rastgele  doğ 1.000 kes 1.000 duy 1.000 F1 1.000 evet 0.500 halüs 0.000 (Yes/No dışı top-1 0.000)
2. aşama                 popüler   doğ 1.000 kes 1.000 duy 1.000 F1 1.000 evet 0.500 halüs 0.000 (Yes/No dışı top-1 0.000)
2. aşama                 çekişmeli doğ 1.000 kes 1.000 duy 1.000 F1 1.000 evet 0.500 halüs 0.000 (Yes/No dışı top-1 0.000)
2. aşama, boş görüntü    rastgele  doğ 0.500 kes 0.000 duy 0.000 F1 0.000 evet 0.000 halüs 0.000 (Yes/No dışı top-1 0.000)
2. aşama, boş görüntü    popüler   doğ 0.500 kes 0.000 duy 0.000 F1 0.000 evet 0.000 halüs 0.000 (Yes/No dışı top-1 0.000)
2. aşama, boş görüntü    çekişmeli doğ 0.500 kes 0.000 duy 0.000 F1 0.000 evet 0.000 halüs 0.000 (Yes/No dışı top-1 0.000)
test 3000 ayrıntı: The image shows 3 shapes on a gray background. A green square is in the top right. A yellow triangle is in the bottom left. A blue circle is in the bottom right.
test 3000 akıl : The image contains green square, yellow triangle, blue circle. The red shapes are none. Removing them leaves 3 shapes: green square, yellow triangle, blue circle.
test 3001 ayrıntı: The image shows 1 shape on a gray background. A blue circle is in the top right.
test 3001 akıl : The image contains blue circle. The red shapes are none. Removing them leaves 1 shape: blue circle.
pixel_values: (1, 3, 224, 224)
dağılım dışı (fruits.jpg) ayrıntı: The image shows 2 shapes on a gray background. A green square is in the bottom left. A yellow triangle is in the bottom right.
toplam süre 545 s
PNG: 0030_ornek_goruntuler.png, 0030_egitim_kaybi.png, 0030_pope.png

=== 8. Eşikler ===
2. aşama rastgele F1: 1 (eşik > 0.75) GEÇTİ
2. aşama çekişmeli F1: 1 (eşik > 0.65) GEÇTİ
tepe GPU belleği (GB, bütün çalıştırma): 5.29 (eşik < 6) GEÇTİ
1. aşama evet oranı (rastgele): 1 (eşik > 0.9) GEÇTİ
```

#### Çıktıyı okumak

- **Şekil ve maske denetimi (bölüm 3-4).** SigLIP B/16, 224 pikselde *Z*ᵥ için (3200, 196, 768) verir: *N*ᵥ = 14² = 196. Metin *L* = 36 token, birleşik gömme 231 konum: 36 − 1 + 196. Görsel konumlarda etiketli token sayısı 0. Kendi maskeli kaybımız ile HF'nin `labels` kaybı aynı: 4,31304 (rastgele izdüşümle, eğitimden önce; fark 0).
- **Gradyan akışı (bölüm 5).** İlk adımda donmuş dil modelinde gradyanı olan tensör sayısı 0; izdüşüm gradyan normu doğrusalda 37,66, MLP'de 28,82. Yani kayıp görsel konumlarda hesaplanmaz ama *H*ᵥ ve *W* öğrenir (matematik, Bölüm 4).
- **Aşama 1.** 400 adım, batch 16. Test altyazı kaybı doğrusalda 3,7313 → 0,0022, MLP'de 4,4747 → 0,0062. İzdüşümün parametre sayısı 689 024 ve 1 492 736: elle örnek C'deki sayılar. Altyazıdan çıkan nesne kümesi 50 test görüntüsünde iki izdüşümle de tam eşleşir (1,00) ve uydurma nesne yoktur. Bu görev kolaydır (12 sınıf, düz renk); bu yüzden doğrusal izdüşüm MLP'den biraz önde bitirdi. LLaVA-1.5'in MLP kazancı gerçek fotoğraflarda ve çok görevli ölçütlerde görülür; bu küçük deneyde görülmedi. Öğrenme oranları farklıydı (2·10⁻³ ve 10⁻³), dolayısıyla karşılaştırma tam adil değildir.
- **POPE, aşama 1 sonrası.** Evet oranı 1,000, *F*₁ = 0,667 = tam olarak "hep evet" formülü (2/3, Bölüm 9). İlk token'ın "Yes" ya da "No" olmadığı soru oranı 1,000: aşama 1 modeli yalnız altyazı yazmayı öğrendi, soruya altyazıyla başlıyor. Logit karşılaştırması bu yüzden anlamsız bir yanlılık verir. Bu bir halüsinasyon sonucu değil, biçim eksikliğidir (Hata 4). Ders çıkarımı: aşama 1 modelini soru-cevap ölçütüyle ölçmek anlamsızdır.
- **Aşama 2.** Eğitilen: LoRA 8 798 208 parametre (toplam 502 830 976'nın %1,75'i) ve izdüşüm 1 492 736. Test talimat kaybı 6,8371 → 0,0132. POPE'ta üç kipte de doğruluk, kesinlik, duyarlık ve *F*₁ 1,000; evet oranı 0,500 (dengeli veri); halüsinasyon oranı 0,000; ilk token her soruda "Yes" ya da "No".
- **Boş görüntü.** Aynı sorular boş görüntüyle: evet oranı 0,000, doğruluk 0,500, *F*₁ = 0. Model "hep hayır"a döner. Yani cevaplar görüntüden gelir; yalnız dil önselinden (nesne sıklığı) gelseydi bu satır boş görüntüde de "evet" derdi. Bu satır, alıştırma 3(b)'deki "hep hayır" modeliyle aynıdır.
- **Üretim.** "Describe the image in detail" ve "if all red shapes were removed" soruları, öğretmenin şablonuna uygun cevaplar üretir (sayı, sıra, renk listesi). Konum cümleleri bu betikte ölçülmedi; betiğin önceki çalıştırmalarında aynı test görüntüsü için konum farklı çıkmıştı (sol üst, sağ üst). En az biri yanlıştır: POPE yalnız nesnenin *var olup olmadığını* ölçer, konum hatasını görmez.
- **Dağılım dışı görüntü.** `fruits.jpg` (gerçek meyve fotoğrafı) için model "2 shapes on a gray background" der ve şekil sayar. Eğitimde yalnız şekil gördü; her görüntüye 1-3 şekil söylemeyi öğrendi. Bu, dil-görsel önselin gerçek biçimidir: ölçütteki 1,000, dağılım dışı girdide hiçbir şey garanti etmez.

![Tablo](gorsel/k3-tab-01.png)

![Aşama 1 altyazı kaybı (doğrusal ve MLP) ve aşama 2 talimat kaybı, adım sayısına göre](gorsel/k3-sek-03.png)

Şekil 3. Aşama 1 (yalnız izdüşüm) ve aşama 2 (izdüşüm + LoRA) eğitim kayıpları, 20 adımlık hareketli ortalama.

![POPE tarzı F1 ve evet oranı: aşama 1, aşama 2 ve boş görüntü](gorsel/k3-sek-04.png)

Şekil 4. POPE tarzı ölçüt: üç kipte F1 ve çekişmeli kipte evet oranı.

> **Sınırlar: bu sonucu abartma.** (1) Alan sentetiktir: 12 nesne sınıfı, düz renk, tek hücre başına en çok bir nesne. Gerçek fotoğrafta sonuç bu kadar temiz değildir: LLaVA-1.5-13B-HD için POPE *F*₁ 87,5 / 86,4 / 85,0'dır (rastgele / popüler / çekişmeli, makale Tablo 4); çekişmeli kip her zaman en düşüktür. (2) Tek tohum, tek çalıştırma. Tohum sabit olsa da GPU çekirdekleri deterministik değildir ve aşama 1'in uzunluğu sonucu belirgin değiştirir. Betiğin önceki denemelerinde (aşama 1: 250 adım ya da bu çalıştırmadan farklı sürümler) aynı mimari rastgele kipte *F*₁ = 0,76 ve 0,84, çekişmeli kipte halüsinasyon oranı 0,30-0,41 verdi; bu denemelerin çıktısı kaydedilmedi. Ders 0023'teki gibi birkaç tohumla hata çubuğu eklemeden iki izdüşümün farkı yorumlanmaz. (3) Öğretmen kurallıdır; GPT-4'ün gürültüsü, hatası ve çeşitliliği yoktur.

Süre: toplam 545 s; tepe GPU belleği 5,29 GB. Aşama 2'de gradyan kontrol noktası kapalıyken tepe bellek 7,3 GB'a çıktı; kod bu yüzden aşama 2'de kontrol noktasını açar (bellek ve hız ödünleşimi, Ders 0018).

### Sık yapılan hatalar

**Hata 1: Görsel token'larda ya da kaydırmadan kayıp hesaplamak.** Belirti: eğitim kaybı çok hızlı düşer ama üretim bozuktur ya da kayıp hiç düşmez. Neden: etiket dizisi görsel konumlar için doldurulmamış (*N*ᵥ fazla etiket kayar) ya da etiket girdiye göre bir kaydırılmamış (konum *t*'nin hedefi *x*ₜ₊₁'dir). Düzeltme: etiketi gömmeyle aynı uzunlukta kur; yer tutucunun yerine *N*ᵥ tane −100 koy; `logit[:-1]` ile `etiket[1:]` eşleştir. Kod, kendi kaybını HF kaybıyla karşılaştırır (fark 0) ve görsel konumlarda etiketli token sayısını (0) denetler.

**Hata 2: Yer tutucu sayısı ile görsel vektör sayısı uyuşmuyor.** Belirti: "image features and image tokens do not match" ya da boyut hatası; ya da model görüntüyü yok sayar. Neden: işlemci çözünürlüğü değişince (224'ten 336'ya, AnyRes) *N*ᵥ değişir; istem hâlâ eski sayıda yer tutucu içerir. Düzeltme: *N*ᵥ'yi öznitelik şeklinden oku, sabit yazma; dizi uzunluğunu *T* = *L* − 1 + *N*ᵥ ile denetle (kod bölüm 4).

**Hata 3: Aşama 1'i atlayıp rastgele izdüşümle dil modelini ince ayar yapmak.** Belirti: kayıp düşer ama dil modeli önceki yeteneklerini kaybeder; görsel soru cevapları genel metin gibidir. Neden: *H*ᵥ başta anlamsızdır; gradyan dil modelinin ağırlıklarını anlamsız girdiyi telafi etmeye iter. Düzeltme: önce yalnız izdüşümü (yüksek öğrenme oranı) altyazıyla hizala; sonra dil modelini küçük oranla aç. Aşama 1'de dil modeli parametrelerinde gradyan olmadığını ilk adımda say (kod: 0 tensör).

**Hata 4: Biçim istemi olmadan kısa cevabı ölçmek ya da öğretmek.** Belirti: model evet/hayır sorusuna cümle ile cevap verir ya da uzun sohbette tek kelime söyler; ölçüt düşüktür. Neden: kısa ve uzun cevap aynı istemle karışır (LLaVA-1.5 §3.1-3.2). Düzeltme: kısa cevaplı sorulara sabit bir cümle ekle (*Answer the question using a single word or phrase.*) ve eğitimde aynı cümleyi kullan. Ölçümde ilk token'ın "Yes"/"No" olup olmadığını (`top1_disi`) ayrıca say; yoksa logit karşılaştırması model biçimi öğrenmeden de bir sayı verir.

**Hata 5: POPE'ta yalnız doğruluğa ya da F1'e bakmak.** Belirti: F1 makul görünür ama model her şeye "evet" der. Neden: dengeli veride hep "evet" *F*₁ = 0,667 alır. Düzeltme: evet oranını, halüsinasyon oranını (*FP*/(*FP* + *TN*)) ve üç negatif seçim kipini birlikte raporla. Çekişmeli kipte düşüş, dil önselinin işaretidir.

**Hata 6: Görüntü yerine boş görüntüyle taban çizgisi koymamak.** Belirti: model "iyi" ölçülür; ama görüntü kapatılınca da benzer skor verir. Neden: sorular dil önselinden (nesne sıklığı, birlikte görülme) çözülebilir. Düzeltme: aynı sorular boş ya da karıştırılmış görüntüyle sorulur; fark görsel gelişimi gösterir. Kod bölüm 7 bunu üç kipte yapar.

**Hata 7: Yanlış öznitelik katmanı ve yanlış ön işleme.** Belirti: aynı mimari, ama aynı veriyle daha düşük doğruluk. Neden: görü kodlayıcının son katmanı küresel öznitelik taşır (LLaVA §5.2: bir önceki katman 0,96 puan iyi); SigLIP ve CLIP'in ortalama/standart sapma ve yeniden boyutlandırma ayarları farklıdır. Düzeltme: kodlayıcının kendi `AutoImageProcessor`'ını kullan; hangi katmanı aldığını yaz.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** LLaVA-1.5-HD, 672×448 görüntüde 224 piksellik altı döşeme, 224²'ye küçültülmüş bir küresel görüntü ve 32 satır sonu token'ı kullanır (ViT-L/14). Görsel token sayısı kaçtır?

a) 1568

b) 1792

c) 1824

d) 2048

**Soru 2.** LLaVA'nın birinci aşamasında (hizalama ön eğitimi) hangi parametreler eğitilir?

a) Yalnız izdüşüm matrisi *W*

b) İzdüşüm ve dil modeli

c) Görü kodlayıcı ve izdüşüm

d) Yalnız dil modelinin son katmanı

**Soru 3.** Kayıp görsel konumlarda hesaplanmaz. Aşama 1'de dil modeli donmuşken izdüşümün gradyanı neden yine de sıfır değildir?

a) Görsel konumların etiketi −100 değildir

b) İzdüşüm, dil modeli donuk olsa bile kendi kaybına sahiptir

c) Gradyan yalnız metin gömmelerinden gelir

d) Cevap token'ları dikkatle görsel vektörlere bakar; gradyan dil modelinin içinden geri geçip *H*ᵥ'ye ulaşır

**Soru 4.** Pozitif oranı *π* = 1/3 olan bir POPE alt kümesinde model her soruya "evet" derse *F*₁ kaçtır?

a) 0,333

b) 0,500

c) 0,667

d) 1,000

**Soru 5.** LLaVA-1.5'te izdüşüm iki katmanlı MLP'dir. GELU kaldırılıp iki doğrusal katman üst üste konursa ne olur?

a) Parametre sayısı değişmez, ifade gücü artar

b) Ağ daha kararlı eğitilir

c) Ağ tek bir doğrusal katmana eşdeğer olur (*W*₁*W*₂); sıra min(*d*ᵥ, *d*)'yi geçmez

d) Ağ yamaları birbirine karıştırmaya başlar

### Kendin yap

1. **Görüntü başına bağlam bedeli.** Vicuna-7B türü bir model (*M* = 32, *d* = 4096, KV fp16) için (a) 576, (b) 1824 görsel token'ın KV önbellek belleğini MiB olarak hesapla; (c) aynı model BLIP-2 tarzı 32 token alsaydı farkı bul; (d) 8 görüntülü bir sohbette (a) ve (c) arasındaki toplam fark ne olur? **Cevap:** Token başına 2·32·4096·2 = 524 288 bayt = 0,5 MiB. (a) 576·0,5 = 288 MiB. (b) 1824·0,5 = 912 MiB. (c) 32 token: 16 MiB; (a)'dan farkı 272 MiB. (d) 8·272 = 2176 MiB ≈ 2,1 GiB; bu yalnız KV önbelleğidir, metin ve ön doldurma hesabı ayrıdır.
2. **Kaybın normalleştirmesi.** Bir batch'te iki örnek var. A: cevap 2 token, token kayıpları 0,2 ve 0,4. B: cevap 8 token, hepsi 1,0. (a) Bütün etiketli token'lar üzerinden ortalama kaybı bul. (b) Örnek başına ortalamaların ortalamasını bul. (c) Hangisi evet/hayır gibi kısa cevaplara daha çok ağırlık verir? **Cevap:** (a) (0,2 + 0,4 + 8·1,0)/10 = 8,6/10 = 0,86. (b) A: 0,3; B: 1,0; ortalama 0,65. (c) A'nın bir token'ı, örnek ortalamasında *rac*12·*rac*12 = 0,25 ağırlık taşır; token ortalamasında 1/10 = 0,1. Yani örnek ortalaması kısa cevaba daha çok ağırlık verir. Bu derste kod token ortalamasıdır: uzun cevaplı türler (ayrıntı, akıl yürütme) öğrenmeyi daha çok yönlendirir; kısa evet/hayır türünün gradyanı küçük kalabilir. Kısa cevapları artırmak ya da ağırlık eklemek gerekebilir.
3. **Hep "evet" ve hep "hayır".** Pozitif oranı *π* olan bir POPE kümesinde iki sabit modeli çöz: (a) hep "evet": doğruluk, *F*₁. (b) hep "hayır": doğruluk, *F*₁. (c) *π* = 0,5 ve *π* = 1/3 için (a)'nın *F*₁'ini hesapla. (d) Model hangi kriterle bu iki sabit modelden ayrılır? **Cevap:** (a) *TP* = *πn*, *FP* = (1 − *π*)*n*, *FN* = 0: doğruluk *π*; *P* = *π*, *R* = 1, *F*₁ = 2*π*/(1 + *π*). (b) *TP* = 0: *R* = 0; *F*₁ = 0; doğruluk 1 − *π*. (c) *π* = 0,5: 2/3 = 0,667. *π* = 1/3: 0,5. (d) Evet oranı ve halüsinasyon oranı: sabit "evet" için evet oranı 1, halüsinasyon 1; sabit "hayır" için 0 ve 0. İyi model evet oranını *π*'ye yaklaştırır ve halüsinasyonu düşürür; ayrıca boş görüntü taban çizgisinin altında kalmaz.

**Medium yazısı fikri.** Başlık: "LLaVA'yı 600 satırda kurmak: görüntü nasıl bir kelime olur?" Üç şekil: (1) Şekil 1'deki yapı, (2) etiket maskesi ve *H*ᵥ'nin yer tutucuya yerleşmesi, (3) POPE'ta aşama 1, aşama 2 ve boş görüntü için F1 ve evet oranı.

## Konu 4: Güncel açık VLM'ler ve Qwen-VL ailesi

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0005).** RoPE bir sorgu vektörünü konuma göre nasıl döndürür? İç çarpım neden göreli konuma bağlıdır?

**Soru 2 (Ders 0030).** LLaVA-1.5 bir görüntü için kaç token harcar ve çözünürlük artınca ne olur?

**Soru 3 (Ders 0028).** ViT'te *N* yama için tam dikkatin maliyeti nedir? Yama kenarı yarıya inerse ne olur?

### Neden gerekli

LLaVA-1.5 her görüntüyü 336×336'ya getirir ve 576 token verir. Bu tasarım üç yerde kırılır:

- **Küçük yazı.** Bir depo etiketindeki seri numarası 1344×1344 görüntüde 14 piksel yüksekliğindedir. 336'ya inince 3,5 piksel olur; yama (14 piksel) harften büyüktür. Okuma kodlayıcıya girmeden kaybolur.
- **Küçük nesne.** Kalabalık sahnede 20 piksellik nesne 336 piksellik görüntüde bir yamanın altında kalır.
- **En-boy oranı.** Panorama, uzun belge, ekran görüntüsü kareye sığdırılınca ya bozulur ya da dolgu ile boşa token harcar. 100×2000 pikselik bir şerit kareye gelince genişliği 2000 → 336 küçülür: ölçek 0,168. İçerik, yükseklikte yalnız ≈ 17 piksel yer tutar; 576 token'ın çoğu dolgudur.

Qwen2-VL (Wang ve ark., 2024) çözümü kökten değiştirir: görüntü kendi en-boy oranında, kendi çözünürlüğünde kodlanır; token sayısı çözünürlükle birlikte değişir (§2.1, "naive dynamic resolution"). Konum bilgisi de buna uyar: görüntü bir diziyle değil bir ızgarayla anlatılmalıdır; M-RoPE bunu yapar. Qwen2.5-VL (Bai ve ark., 2025) iki ek getirir: ViT'in çoğu katmanında pencereli dikkat (maliyet doğrusal) ve kutuyu görüntü piksel koordinatıyla yazmak.

Bu ders aynı zamanda "güncel açık VLM'ler" haritasıdır. Qwen-VL dışındaki model ailelerinin (PaliGemma 2, Gemma 3, InternVL3, Molmo, Qwen3-VL) makale metinleri bu dizide indirilmedi. Onlar için yalnız müfredatın verdiği tasarım gerçekleri ve ona dayanan hesaplar yazılır; tam sayıları model kartından doğrula (Bölüm 9'daki kutuya bak).

Gösterim: *H*, *W* özgün yükseklik ve genişlik (piksel); *H*′, *W*′ yeniden boyutlanmış değerler; *p* = 14 yama kenarı; *m* = 2 birleştirme kenarı; *f* = *pm* = 28 boyut katı; *N* ViT yama sayısı; *N*ₜₒₖ LLM'e giden görsel token sayısı; `(g_h, g_w)` yama ızgarası; (*t*, *h*, *w*) konum kimliği; *d*ₕ başlık boyutu; *b* RoPE tabanı. Ondalık sayılar virgülle yazılır.

### Sezgi

- **Görüntüyü yeniden boyutlamak yerine, token sayısını görüntüye bırak.** Kenarları 28'in katına yuvarla; 14 piksellik yamaya böl; komşu 2×2 yamayı tek token'a birleştir. Geniş görüntü çok, küçük görüntü az token verir. Kare olmayan görüntü kare olmayan ızgara olur.
- **Konum üç sayıdır.** Metinde "kaçıncı token" tek sayı yeter. Görüntüde "hangi satır, hangi sütun", videoda "hangi kare" da gerekir. M-RoPE, dönme düzlemlerini üç gruba ayırır: bir grup zaman, bir grup satır, bir grup sütun kimliğiyle döner. Metin token'ında üç kimlik eşittir; model tam olarak eski RoPE'ye iner.
- **Büyük görüntüde dikkatin çoğu gereksizdir.** Bir yama çoğunlukla yakınındaki yamalara bakar. Pencereli dikkat 8×8 yamalık pencerelerde hesaplar; yalnız dört katmanda bütün görüntüye bakılır. Maliyet *N*²'den ≈ 64*N*'ye düşer.
- **Kutuyu piksel olarak yaz.** Normalleştirilmiş koordinatta (0-1) model ölçeği bilmez. Piksel koordinatında "yüz piksel" ile "bin piksel" farklı şeylerdir; model nesnenin gerçek boyutunu öğrenir. Karşılığında koordinatı yeniden boyutlanmış görüntüye göre okumak gerekir.
- **Önek-LM'de görüntü soruyu görür.** Nedensel dil modelinde görüntü token'ları soru metninden önce gelir ve soruyu göremez. Önek-LM'de görüntü ve soru birbirini çift yönlü görür; yalnız cevap nedenseldir.

![Qwen2.5-VL görsel hattı: özgün görüntü, 28'in katına yeniden boyutlama, 14 piksellik yamalar, pencereli ViT, 2x2 birleştirme, LLM](gorsel/k4-sek-01.png)

*Şekil 1. Qwen2.5-VL'nin görsel hattı (Qwen2-VL §2.1, Qwen2.5-VL §2.1 ve Tablo 1). Yeniden boyutlama, kenarları *f* = 28'in katına getirir; ViT 14 piksellik yamalarla çalışır; birleştirme dört komşu yamayı tek vektöre indirir.*

![M-RoPE konum kimlikleri: metin token'ları, 3x4 görsel ızgara ve ardından gelen metin](gorsel/k4-sek-02.png)

*Şekil 2. M-RoPE kimlikleri (Qwen2-VL §2.1, Şekil 3). Görüntüdeki her kutu bir birleştirilmiş token'dır; kutu içindeki sayı satır ve sütun kimliğidir. Sayılar kodun çıktısıyla (Bölüm 3) aynıdır: dizinin 15. ve 26. konumu arası.*

![Önek-LM dikkat maskesi: 6 konum, ilk 3 önek](gorsel/k4-sek-03.png)

*Şekil 3. Önek-LM maskesi (PaliGemma 2). Satır sorgu, sütun anahtar konumudur; dolu hücre "bakabilir" demektir. Önek bloğu (sol üst 3×3) tamamen doludur; sonek satırları (3, 4, 5) nedensel üçgendir ve öneğin tamamını görür.*

### Matematik: adım adım

#### 1. Sabit çözünürlüğün maliyeti (Qwen2-VL §1-2.1; Ders 0030)

Sabit kare girdi *S*×*S* ve yama *p*: her görüntü *N* = (*S*/*p*)² token verir; *S* = 336, *p* = 14 için 576. Kare olmayan *H*×*W* görüntü iki biçimde kareye gelir. (a) Esneterek: yatay ölçek *S*/*W*, dikey ölçek *S*/*H*; oran bozulur. (b) Dolgu ile: ölçek *s* = *S*/max(*H*, *W*), içerik *sH*×*sW* kaplar, kalan alan boştur.

Şerit örneği: *H* = 100, *W* = 2000, *S* = 336. Dolguda *s* = 336/2000 = 0,168; içerik yüksekliği 100·0,168 = 16,8 piksel. Yani 576 yamanın yalnız ⌈16,8/14⌉ = 2 satırı (2·24 = 48 yama) içerik taşır; geri kalan 528 token dolgudur. Dinamik çözünürlükte aynı şerit 112×1988 olur: ızgara 8×142, 1136 yama, 284 token; ölçek 1'e yakındır ve dolgu yoktur.

#### 2. Yeniden boyutlama kuralı (Qwen2-VL §2.1, §3.3.1; kod: `yeniden_boyut`)

Kenarlar *f* = *pm* = 28'in katına yuvarlanır:

![Formül: H' = f\cdot\mathrm{round}(H/f),\qquad W' = f\cdot\mathrm{round}(W/f).](gorsel/k4-form-01.png)

Piksel sayısı *H*′*W*′ iki sınır arasında kalmalıdır: *P*ₘᵢₙ ≤ *H*′*W*′ ≤ *P*ₘₐₓ. İşlemcide *P*ₘᵢₙ = 56·56 = 3136 ve *P*ₘₐₓ = 12 845 056 = 16 384·28². (Makale §3.3.1 tavanı aynı, 16384·28², tabanı 100·28² alır; işlemci varsayılan tabanı 3136'dır.) Sınır aşılırsa oran korunarak ölçeklenir:

![Formül: \beta = \sqrt{\frac{HW}{P_{\max}}},\quad H' = f\left\lfloor \frac{H}{\beta f}\right\rfloor,\quad W' = f\left\lfloor \frac{W}{\beta f}\right\rfloor;\qquad \beta = \sqrt{\frac{P_{\min}}{HW}},\quad H' = f\left\lceil \frac{H\beta}{f}\right\rceil,\quad W' = f\left\lceil \frac{W\beta}{f}\right\rceil.](gorsel/k4-form-02.png)

İlk çift tavan, ikinci çift taban içindir. Tavanda aşağı yuvarlama (⌊·⌋), tabanda yukarı yuvarlama (⌈·⌉) kullanılır; böylece sonuç sınırın içinde kalır. Kod bu kuralı işlemciden bağımsız yazar ve sekiz görüntüde işlemcinin `image_grid_thw` değeriyle karşılaştırır: uyuşmazlık 0.

#### 3. Yama ve token sayısı (Qwen2-VL §2.1; Qwen2.5-VL Tablo 1)

14 piksellik yama: `N = H′/14·W′/14 = g_h g_w`. Birleştirme komşu 2×2 yamayı birleştirir, kanal boyutu 4·1280 = 5120'ye çıkar ve iki katmanlı MLP (Qwen2.5-VL §2.1: "two-layer MLP"; Tablo 1: giriş 1280, çıkış 2048 / 3584 / 8192) *d* boyutuna indirir. Token sayısı:

![Formül: N_{tok} = \frac{N}{m^2} = \frac{H'}{28}\cdot\frac{W'}{28}.](gorsel/k4-form-03.png)

Sınırlar: *N*ₜₒₖᵐⁱⁿ = 3136/784 = 4; *N*ₜₒₖᵐᵃˣ = 12 845 056/784 = 16 384. LLM'e giren dizi, token'lara ⟨vision\_start⟩ ve ⟨vision\_end⟩ eklendiği için *N*ₜₒₖ + 2 uzundur: 224×224 için 64 + 2 = 66 (makaledeki sayı).

ViT'e giren tensörün satır boyutu 3·2·14·14 = 1176'dır: üç kanal, iki kare, 14×14. Qwen2-VL derinliği 2 olan 3B evrişim kullanır; görüntü "iki özdeş kare" sayılır (§2.1). Böylece aynı ViT videoda iki kareyi tek yamada birleştirir (Ders 0032).

#### 4. Pencereli dikkat maliyeti (Qwen2.5-VL §2.1.1, Tablo 1)

Tam dikkatte bir katman *N*² skor çifti hesaplar. Pencere 112×112 piksel = 8×8 yamadır. Izgara `g_h×g_w` ise pencere sayısı `⌈g_h/8⌉⌈g_w/8⌉`; her pencere en çok 64 yama içerir. Pencerelerin yama sayıları *n*ₖ olsun (Σₖ *n*ₖ = *N*); pencereli katmanın çift sayısı:

![Formül: W_{\text{çift}} = \sum_k n_k^2 \le 64\sum_k n_k = 64N.](gorsel/k4-form-04.png)

Yani maliyet *N*'ye doğrusaldır (Qwen2.5-VL: "scales linearly"). ViT'in *D* = 32 katmanından `L_f = 4` tanesi tamdır (blok 7, 15, 23, 31); kalan `D − L_f = 28` katman pencerelidir. 32 katmanın toplam çift sayısı ve tam dikkate göre azalma:

![Formül: C = (D - L_f)\,W_{\text{çift}} + L_f N^2,\qquad \text{hız artışı} = \frac{D N^2}{C}\ \xrightarrow{\,W_{\text{çift}}/N^2\to0\,}\ \frac{D}{L_f} = 8.](gorsel/k4-form-05.png)

Üst sınır 8'dir: dört tam katman maliyeti belirler. Sınır, büyük görüntüde yaklaşılır (3000×4000 için 7,94), küçük görüntüde uzaktır (960 yama için 5,45). Çift sayısı bellek demek değildir: 3000×4000'de tam dikkat skor matrisi gerçeklenirse 61204²·16 kafa · 2 bayt ≈ 111,6 GiB tutar. FlashAttention türü çekirdekler bu matrisi hiç yazmaz (Ders 0014); yine de hesap, tam dikkat katmanlarının pahalı kaldığını gösterir.

#### 5. M-RoPE: kimlik atama kuralı (Qwen2-VL §2.1)

Makale üç kural verir: (i) metinde üç bileşen aynı kimliği alır; (ii) görüntüde zaman kimliği sabittir, yükseklik ve genişlik token'ın ızgara konumudur; (iii) bir sonraki kipin kimliği, önceki kipin en büyük kimliğinden bir fazla başlar. *s* görüntünün başladığı konum, birleştirilmiş ızgara `G_h×G_w` (*G* = *g*/2) olsun. Satır *r*, sütun *c* token'ının kimliği:

![Formül: (t,h,w) = (s,\ s + r,\ s + c),\qquad 0\le r \lt G_h,\ 0\le c \lt G_w.](gorsel/k4-form-06.png)

Görüntüdeki en büyük kimlik `s + max(G_h, G_w) − 1`; sonraki metin `s + max(G_h, G_w)`'den başlar. Düz diziyle kıyas: 1B RoPE'de sonraki metin `s + G_h G_w`'de başlardı. 3000×4000 görüntüde *G*ₕ = 107, `G_w = 143`: M-RoPE konumu 143 artırır, 1B RoPE 15 301. Makalenin "kimlik değerlerini küçültür, uzun diziye genelleme sağlar" cümlesi (§2.1) bu farktır.

#### 6. M-RoPE: dönme açıları ve göreli konum (kod: bölüm 3)

RoPE (Ders 0005) *d*ₕ boyutlu başlığı *d*ₕ/2 düzleme böler; *i*. düzlemin frekansı `θ_i = b^(−2i/d_h)`. Qwen2.5-VL-3B'de *d*ₕ = 128, *b* = 10⁶ (`rope_theta`, çıktıda yazılı). 1B RoPE'de açı *mθ*ᵢ'dir. M-RoPE her düzleme bir bileşen atar: *c*(*i*) ∈ {*t*, *h*, *w*}. Açı:

![Formül: \phi_i(\mathbf p) = p_{c(i)}\,\theta_i,\qquad \mathbf p = (p_t,p_h,p_w).](gorsel/k4-form-07.png)

Bölüştürme `mrope_section` = [16, 24, 24]'tür (toplam 64 = *d*ₕ/2): *i* = 0..15 zaman, 16..39 yükseklik, 40..63 genişlik (kodun çıktısı: `tttttttttttttttthhhh…wwww`). Makale bu üçlüyü yazmaz; değer model yapılandırmasından okunur ve kodda doğrulanır.

Göreli konum kanıtı: *i*. düzlemde sorgu *R*(*ϕ*ᵢ(**p**)) *q*, anahtar *R*(*ϕ*ᵢ(**p**′)) *k*. İki dönüşün çarpımı *R*(*ϕ*ᵢ(**p**) − *ϕ*ᵢ(**p**′))'dür ve fark `θ_i(p_(c(i)) − p′_(c(i)))` olur. Yani iç çarpım yalnız (Δ*t*, Δ*h*, Δ*w*) farklarına bağlıdır. Metinde Δ*t* = Δ*h* = Δ*w* = Δ olduğundan her düzlemin farkı Δ*θ*ᵢ olur: 1B RoPE ile aynıdır. Kod bunu iki ölçütle sınar: metin konumlarında M-RoPE kosinüsleri ile 1B RoPE kosinüsleri arasındaki fark 0; bütün konumlarda elle kurulan açılarla HF'nin kosinüsleri arasındaki fark 0.

#### 7. Mutlak koordinat ve geri çevirme (Qwen2.5-VL §2.1.2 ve §2.2.1 "Grounding Data with Absolute Position Coordinates")

Qwen2.5-VL kutuyu `{"bbox_2d": [x1, y1, x2, y2]}`, noktayı `{"point_2d": [x, y]}` biçiminde, yeniden boyutlanmış girdi *H*′×*W*′ üzerinde piksel olarak yazar. Özgün görüntüye dönüş doğrusal ölçektir:

![Formül: x_{\text{özgün}} = x\cdot\frac{W}{W'},\qquad y_{\text{özgün}} = y\cdot\frac{H}{H'}.](gorsel/k4-form-08.png)

Ölçek yatay ve dikey farklıdır (yuvarlama 28'in katına yapıldığı için). Normalleştirilmiş (0-1) koordinat kullanan modellerde bu adım yoktur; burada atlanırsa kutu kayar (Hata 1). Makale gerekçesini şöyle verir: model nesnenin gerçek ölçüsünü öğrenir (§2.1.2).

#### 8. Eğitim aşamalarının ortak deseni (Qwen2.5-VL §2.2, Tablo 2 ve son-eğitim bölümü)

Qwen2.5-VL üç ön eğitim aşaması kullanır: görsel ön eğitim (yalnız ViT; 1,5T token; dizi 8192), çok kipli ön eğitim (ViT ve LLM; 2T; 8192), uzun bağlam ön eğitimi (0,6T; 32 768). Toplam 1,5 + 2 + 0,6 = 4,1T token (Tablo 1: 4,1T; Qwen2-VL'de 1,4T, Qwen2-VL §2.2). Ardından SFT ve DPO (Ders 0022) gelir. Desen:

![Tablo](gorsel/k4-tab-01.png)

Ders 0030'daki iki aşama (hizalama, talimat) bu desenin ilk ve dördüncü satırıdır.

#### 9. Aile haritası ve önek-LM

**Önek-LM maskesi (PaliGemma 2).** *P* önek uzunluğu (görsel token + istem), *T* toplam uzunluk. Sorgu *i*, anahtar *j* için izin:

![Formül: M_{ij} = \mathbb 1\,[\,j \le i\ \ \text{ya da}\ \ j \lt P\,].](gorsel/k4-form-09.png)

Önek içinde \(i,j

i\) için 0). İzinli çift sayısı: `P^2 + Σ_(i=P)^(T−1) (i + 1) = P^2 + (T(T + 1))/2 − (P(P + 1))/2`. *P* = 3, *T* = 6: 9 + 21 − 6 = 24 (nedensel 21, tam çift yönlü 36). Sonuç: görüntü token'ı soru metnini görür; nedensel Qwen düzeninde (görüntü sorudan önce) görmez. Bedel: önek için KV önbellek yeniden kullanımı, soru değişince bozulur.

**Doğrulama sınırı.** PaliGemma 2, Gemma 3, InternVL3, Molmo ve Qwen3-VL için bu dizide makale metni indirilmedi. Aşağıdaki satırlar dersin müfredatındaki tasarım gerçekleridir; kendi hesabımı "hesap" diye işaretledim. Sayıları (özellikle kafa sayısı, bağlam, lisans) model kartından ya da makaleden doğrula.

![Tablo](gorsel/k4-tab-02.png)

İki sezgi: (1) Gemma 3 görüntü başına sabit 256 token'la KV bütçesini sabitler; Qwen değişken token'la ayrıntıyı sabitler. Yazı okuma ağırlıklı işte Qwen, çok görüntülü sohbette Gemma 3 bütçesi avantajlıdır. (2) Molmo'nun "VLM'siz veri" ilkesi, Ders 0030'daki "GPT-4 ile veri" yaklaşımının tersidir: veriyi kapalı bir modelden damıtmak yerine insandan toplar.

#### 10. Değerlendirme: üç ölçüt neyi ölçer?

![Tablo](gorsel/k4-tab-03.png)

Qwen2-VL'nin M-RoPE ablasyonu (Tablo 8, Qwen2-1.5B + ViT-L, ön eğitim): MathVista 39,2 → 43,4; DocVQA 82,5 → 82,8; NextQA 43,9 → 46,0; STAR 55,5 → 57,9. RealworldQA 54,5 → 53,7 ve InfoVQA 50,8 → 50,3 düşer. Yani kazanç videoda ve matematikte, görüntü OCR'ında yok denecek kadar azdır; olası bir neden (makale söylemez): görüntüde *h*, *w* bilgisi 1B RoPE ile de az çok kodlanabilir.

#### 11. Model seçimi: 16 GB GPU'da 4-bit bellek (Qwen2.5-VL Tablo 1; QLoRA, Ders 0020)

NF4 çift nicemlemede parametre başına bit: 4 + 8/64 + 32/64·256 = 4,127 (blok 64, ikinci blok 256; bitsandbytes). Görü kodlayıcı ve gömme/`lm_head` nicemlenmez (bfloat16, 2 bayt). Ağırlık belleği:

![Formül: B_w = \frac{P_{\text{blok}}\cdot4{,}127}{8} + 2\,(P_{\text{görü}} + P_{\text{gömme}}).](gorsel/k4-form-10.png)

KV önbellek token başına 2·*L*·*H*ₖᵥ·*d*ₕ·2 bayt (Ders 0013); Tablo 1'den 3B: 2·36·2·128·2 = 36 864 B = 36 KiB; 7B: 2·28·4·128·2 = 56 KiB; 72B: 2·80·8·128·2 = 320 KiB. Toplam `B_w + KV(T) + 1` GiB (aktivasyon ve CUDA bağlamı payı). Sonuçlar elle örnek F'de ve kod çıktısında.

### Elle örnek

#### A. Yeniden boyutlama (messi5.jpg, 342×548)

342/28 = 12,21 → 12 ⇒ *H*′ = 336. 548/28 = 19,57 → 20 ⇒ *W*′ = 560. *H*′*W*′ = 188 160, aralık içinde. Yama: 336/14 = 24, 560/14 = 40; *N* = 960. Token: 960/4 = 240. En-boy oranı 1,602 → 1,667. Çıktı: `[1, 24, 40]`, 240 `image_pad`.

#### B. Alt ve üst sınır kolları

*Taban.* 20×20: önce 28×28 = 784 < 3136. *β* = √(3136/400) = 2,8; *H*′ = 28⌈20·2,8/28⌉ = 28·2 = 56. Sonuç 56×56, 16 yama, 4 token (çıktıda aynı). *Tavan.* 6000×8000: yuvarlama 5992×8008 = 47 983 936 > 12 845 056. *β* = √(48 000 000/12 845 056) = 1,933; *H*′ = 28⌊6000/(1,933·28)⌋ = 28⌊110,85⌋ = 3080; *W*′ = 28⌊147,80⌋ = 4116. Piksel 12 677 280 ≤ 12 845 056. Yama 220×294 = 64 680; token 16 170 (çıktıda aynı).

#### C. M-RoPE kimlikleri (Şekil 2)

Girdi: messi5 küçültülmüş, *H*′ = 84, *W*′ = 112: ızgara 6×8 yama, birleştirilmiş 3×4 = 12 token. İstem 14 token sürer (sistem + `user` + yeni satır; kimlikler 0-13); `vision_start` kimliği 14. Görüntü *s* = 15: token (*r*, *c*) için (15, 15 + *r*, 15 + *c*). İlk token (15, 15, 15), 5. token (15, 16, 15), son token (15, 17, 18). En büyük kimlik 15 + max(3, 4) − 1 = 18; `vision_end` 15 + 4 = 19. Metin "Kaç kişi var?" 20'den sürer; toplam uzunluk *T* = 38, son kimlik 29. `rope_delta` = (29 + 1) − 38 = −8: üretim sırasında önbellekte *k*. token'ın kimliği *k* + delta olur. Çıktıdaki tablo bunu birebir verir.

Açı: (15, 16, 17) kimlikli token (21. konum). *θ*₀ = 1: açı\_0 = 15. `θ_16 = 10^(6·(−32/128)) = 10^(−1,5) = 0,031623`: açı\_16 = 16·0,031623 = 0,50596. `θ_40 = 10^(6·(−80/128)) = 10^(−3,75) = 1,778·10^(−4)`: açı\_40 = 17·1,778·10⁻⁴ = 3,023·10⁻³. Çıktı: 15,0000; 0,505964; 3,023e-03.

#### D. Pencereli dikkat (messi5, 24×40 yama)

Pencere: ⌈24/8⌉·⌈40/8⌉ = 3·5 = 15, her biri 64 yama. Pencereli çift: 15·64² = 61 440. Tam: 960² = 921 600. Katman oranı 921 600/61 440 = 15,0. 32 katman: tam 32·921 600 = 29 491 200; karışık 28·61 440 + 4·921 600 = 1 720 320 + 3 686 400 = 5 406 720; oran 5,45. Büyük görüntü (214×286): 972 pencere, pencereli çift 3,869·10⁶, tam 3,746·10⁹; katman oranı 968,1; 32 katmanda 7,94 (sınır 8).

#### E. Kutu geri çevirme

Özgün 548×342; model 560×336 görür. Çıktı: top kutusu [346, 284, 396, 331]. *s*ₓ = 548/560 = 0,9786, `s_y = 342/336 = 1,0179`. *x*₁ = 346·0,9786 = 338,6 → 339; *y*₁ = 284·1,0179 = 289,1 → 289; *x*₂ = 396·0,9786 = 387,5 → 388; *y*₂ = 331·1,0179 = 337,0 → 337. Çıktıdaki: [339, 289, 388, 337].

#### F. Bellek (3B, ölçülen parametreler)

Parametreler: görü 0,669B, gömme 0,311B, dil blokları 2,775B. NF4: 2,775·10⁹·4,127/8 = 1,4316·10⁹ bayt. bfloat16: (0,669 + 0,311)·10⁹·2 = 1,960·10⁹ bayt. Toplam 3,3916·10⁹ bayt = 3,158 GiB. Ölçülen `get_memory_footprint`: 3,118 GiB; fark %1,3. KV (8K, 3B) = 8192·36,864 = 0,28 GiB; toplam 3,16 + 0,28 + 1 = 4,44 GiB. 3000×4000 bir görüntünün KV'si: 15 301·36 864/2²⁰ = 537,9 MiB.

#### G. Önek-LM

*P* = 3, *T* = 6: satır 0-2: her biri 3 anahtar (önek, 9 çift); satır 3: 0..3 = 4; satır 4: 5; satır 5: 6. Toplam 9 + 4 + 5 + 6 = 24. Kod 24'ü, nedensel 21'i ve tam 36'yı basar.

### Kod

Dosya: `asama-7/kod/0031_qwen_vl.py`. Model: `Qwen/Qwen2.5-VL-3B-Instruct`; dil blokları 4-bit NF4 (bitsandbytes), görü kodlayıcı ve gömme bfloat16. Üretim açgözlüdür (`do_sample=False`), tohum 0. Betik `araclar/gpu_calistir.py` ile çalışır. Dış API yok; model yerel önbellekten yüklenir. Görüntüler Aşama 4'ün `messi5.jpg`, `fruits.jpg`, `building.jpg` dosyalarıdır.

- `yeniden_boyut`, `gorsel_token`: Bölüm 2-3'ün formülleri; işlemciden bağımsız yazıldı ve sekiz görüntüde `image_grid_thw` ile ve `input_ids` içindeki `<|image_pad|>` sayısıyla karşılaştırılır.
- `get_vision_window_index` (HF): pencere dilim sınırlarını verir; kod pencere sayısını ve çift toplamlarını kendi formülüyle karşılaştırır (Bölüm 4).
- `mrope_kimlik`: Bölüm 5 kuralı; HF `get_rope_index` ile en büyük fark 0. Bölüm 6'nın açıları `Qwen2_5_VLRotaryEmbedding` ile ve elle kurulan açıyla karşılaştırılır.
- `onek_lm_maske`: Bölüm 9'un formülü.
- 4-bit yükleme: `llm_int8_skip_modules` görü kodlayıcıyı ve `lm_head`'i nicemlemeden bırakır; 252 4-bit katmanın hiçbiri görü kodlayıcıda değildir.
- Kutu ve nokta: sohbet şablonu + İngilizce istem (model bu biçimde eğitildi); JSON'dan `bbox_2d` ve `point_2d` okunur; ölçek *W*/*W*′, *H*/*H*′ ile özgün görüntüye geri çevrilir ve OpenCV ile çizilir.
- Küçük yazı deneyi: 1344×1344 tuvalde 14 piksellik seri numarası; `max_pixels` 64, 256, 1024, 2304 token bütçesiyle denenir; prefill süresi `cuda.synchronize` ile ölçülür (ısınma sonrası).

```
"""Ders 0031 — Güncel açık VLM'ler ve Qwen-VL ailesi.

Çalıştırma (depo kökünden, GPU kilidi ve bellek kapısıyla):
    asama-7\\.venv-gpu\\Scripts\\python.exe araclar\\gpu_calistir.py ^
        asama-7\\.venv-gpu\\Scripts\\python.exe asama-7\\kod\\0031_qwen_vl.py
Model: Qwen/Qwen2.5-VL-3B-Instruct, dil modeli 4-bit NF4 (bitsandbytes), görü kodlayıcı bfloat16.
Tohum sabit; üretim açgözlü (do_sample=False). Çıktı: kod/cikti/0031_*.png.
"""
import json
import math
import platform
import re
import sys
import time
import types
from functools import partial
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import transformers  # noqa: E402
import bitsandbytes  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors import safe_open  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import (AutoProcessor, BitsAndBytesConfig,  # noqa: E402
                          Qwen2_5_VLForConditionalGeneration)
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (  # noqa: E402
    Qwen2_5_VLModel, Qwen2_5_VLRotaryEmbedding)
from transformers.vision_utils import get_vision_window_index  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
KOK = Path(__file__).resolve().parents[2]
CIKTI = KOK / "asama-7" / "kod" / "cikti"
CIKTI.mkdir(parents=True, exist_ok=True)
VERI = KOK / "asama-4" / "veri" / "opencv"
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
torch.manual_seed(0)
np.random.seed(0)


def esik(ad, deger, sinir, kucuk=True):
    """Ölçülen değeri ve eşiği yazar; eşik aşılırsa betiği durdurur."""
    gecti = deger <= sinir if kucuk else deger >= sinir
    isaret = "<=" if kucuk else ">="
    print(f"{ad}: {deger:.6g} (eşik {isaret} {sinir:g}) {'GEÇTİ' if gecti else 'KALDI'}")
    assert gecti, ad


# ---------------------------------------------------------------------------
# Dersin formülleri (işlemciden bağımsız yazıldı)
# ---------------------------------------------------------------------------
def yeniden_boyut(h, w, f=28, en_az=56 * 56, en_cok=28 * 28 * 1280):
    """Bölüm 3: kenarları f'nin katına yuvarla, piksel sayısını [en_az, en_cok] aralığına sok."""
    h2, w2 = f * round(h / f), f * round(w / f)
    if h2 * w2 > en_cok:                       # fazla büyük: oranı koruyarak küçült
        beta = math.sqrt(h * w / en_cok)
        h2 = max(f, f * math.floor(h / beta / f))
        w2 = max(f, f * math.floor(w / beta / f))
    elif h2 * w2 < en_az:                      # fazla küçük: oranı koruyarak büyüt
        beta = math.sqrt(en_az / (h * w))
        h2 = f * math.ceil(h * beta / f)
        w2 = f * math.ceil(w * beta / f)
    return h2, w2


def gorsel_token(h, w, p=14, m=2, **kw):
    """Bölüm 4: N_yama = (H'/p)(W'/p); LLM'e giden token = N_yama / m^2."""
    h2, w2 = yeniden_boyut(h, w, f=p * m, **kw)
    return h2, w2, (h2 // p) * (w2 // p), (h2 // (p * m)) * (w2 // (p * m))


def mrope_kimlik(turler, gridler, m=2):
    """Bölüm 6: her token için (t, h, w) konum kimliği.
    turler: 0 metin, 1 görüntü token'ı. gridler: her görüntü için (t, h, w) yama ızgarası."""
    kimlik, pos, i, g = [], 0, 0, iter(gridler)
    while i < len(turler):
        j = i
        while j < len(turler) and turler[j] == turler[i]:
            j += 1
        n = j - i
        if turler[i] == 0:                     # metin: üç bileşen eşit, 1B RoPE ile aynı
            for k in range(n):
                kimlik.append((pos + k, pos + k, pos + k))
            pos += n
        else:                                  # görüntü: t sabit, h satır, w sütun
            t, gh, gw = next(g)
            gh, gw = gh // m, gw // m
            assert t * gh * gw == n
            for tt in range(t):
                for r in range(gh):
                    for c in range(gw):
                        kimlik.append((pos + tt, pos + r, pos + c))
            pos += max(gh, gw)                 # sonraki metin en büyük kimliğin bir fazlasından başlar
        i = j
    return torch.tensor(kimlik).T             # (3, T)


def nf4_bit(blok=64, ikinci_blok=256):
    """Bölüm 10: çift nicemlemeli NF4'te parametre başına bit."""
    return 4 + 8 / blok + 32 / (blok * ikinci_blok)


print(f"Python {platform.python_version()}, torch {torch.__version__}, transformers {transformers.__version__}, "
      f"bitsandbytes {bitsandbytes.__version__}, OpenCV {cv2.__version__}, NumPy {np.__version__}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
yol = Path(snapshot_download(MODEL, local_files_only=True))   # model önceden indirildi
islemci = AutoProcessor.from_pretrained(MODEL)
ip = islemci.image_processor
yapi = json.loads((yol / "config.json").read_text())
EN_AZ, EN_COK = ip.size["shortest_edge"], ip.size["longest_edge"]
print(f"İşlemci: patch_size={ip.patch_size}, merge_size={ip.merge_size}, "
      f"temporal_patch_size={ip.temporal_patch_size}, min_pixels={EN_AZ}, max_pixels={EN_COK}")


def isle(img_rgb, soru, en_cok=None):
    """Sohbet şablonu + işlemci. en_cok verilirse max_pixels o olur."""
    mesaj = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": soru}]}]
    metin = islemci.apply_chat_template(mesaj, add_generation_prompt=True, tokenize=False)
    ek = {} if en_cok is None else {"size": {"shortest_edge": EN_AZ, "longest_edge": en_cok}}
    return metin, islemci(text=[metin], images=[Image.fromarray(img_rgb)], return_tensors="pt", **ek)


# ---------------------------------------------------------------------------
print("\n=== 1. Dinamik çözünürlük: formül ve işlemci aynı token sayısını mı veriyor ===")
bos = lambda h, w: np.full((h, w, 3), 255, np.uint8)  # noqa: E731
durumlar = [("Qwen2-VL örneği 224x224", bos(224, 224)),
            ("messi5.jpg", cv2.cvtColor(cv2.imread(str(VERI / "messi5.jpg")), cv2.COLOR_BGR2RGB)),
            ("fruits.jpg", cv2.cvtColor(cv2.imread(str(VERI / "fruits.jpg")), cv2.COLOR_BGR2RGB)),
            ("building.jpg", cv2.cvtColor(cv2.imread(str(VERI / "building.jpg")), cv2.COLOR_BGR2RGB)),
            ("çok küçük 20x20", bos(20, 20)),
            ("şerit 100x2000", bos(100, 2000)),
            ("büyük 3000x4000", bos(3000, 4000)),
            ("çok büyük 6000x8000", bos(6000, 8000))]
print(f"{'görüntü':24s} {'H x W':>11s} {'H2 x W2':>11s} {'yama':>6s} {'token':>6s} {'grid_thw':>15s} {'pad':>6s} {'oran':>12s}")
fark_say = 0
for ad, img in durumlar:
    h, w = img.shape[:2]
    h2, w2, ny, nt = gorsel_token(h, w, en_az=EN_AZ, en_cok=EN_COK)
    _, girdi = isle(img, "Describe.")
    thw = girdi["image_grid_thw"][0].tolist()
    pad = int((girdi["input_ids"] == yapi["image_token_id"]).sum())
    ny_i, nt_i = int(np.prod(thw)), int(np.prod(thw)) // 4
    fark_say += int(ny_i != ny) + int(nt_i != nt) + int(pad != nt)
    print(f"{ad:24s} {h:>5d}x{w:<5d} {h2:>5d}x{w2:<5d} {ny:>6d} {nt:>6d} {str(thw):>15s} {pad:>6d} "
          f"{w / h:5.3f}->{w2 / h2:5.3f}")
esik("formül ile işlemci arasındaki uyuşmazlık sayısı", fark_say, 0)
print("224x224: 64 görsel token + <|vision_start|> + <|vision_end|> =", gorsel_token(224, 224)[3] + 2,
      "(Qwen2-VL §2.1: 66)")
print("pixel_values satır boyutu:", tuple(isle(bos(224, 224), "x")[1]["pixel_values"].shape),
      "= (yama sayısı, 3 x 2 x 14 x 14 =", 3 * 2 * 14 * 14, ")")
print("üst sınır kolu: 6000x8000 -> ", gorsel_token(6000, 8000, en_az=EN_AZ, en_cok=EN_COK)[:2],
      "; piksel", math.prod(gorsel_token(6000, 8000, en_az=EN_AZ, en_cok=EN_COK)[:2]), "<=", EN_COK)
print("LLaVA-1.5 (336 px, 14 px yama): her görüntü", (336 // 14) ** 2, "token; en-boy oranı 1.000'e zorlanır")

# ---------------------------------------------------------------------------
print("\n=== 2. Pencereli dikkat: pencere sayısı ve dikkat çifti sayısı ===")
vc = yapi["vision_config"]
print(f"ViT: depth={vc['depth']}, window_size={vc['window_size']} px, tam dikkat blokları={vc['fullatt_block_indexes']}")
for ad, (h, w) in [("messi5.jpg", (342, 548)), ("448x448", (448, 448)), ("büyük 3000x4000", (3000, 4000))]:
    h2, w2, ny, nt = gorsel_token(h, w, en_az=EN_AZ, en_cok=EN_COK)
    gh, gw = h2 // 14, w2 // 14
    pen = vc["window_size"] // 14                              # 112 / 14 = 8 yama
    n_pen = math.ceil(gh / pen) * math.ceil(gw / pen)
    _, cu = get_vision_window_index(torch.tensor([[1, gh, gw]]), 2, vc["window_size"], 14)
    boylar = (cu[1:] - cu[:-1]).tolist()
    assert len(boylar) == n_pen and sum(boylar) == ny
    tam = ny ** 2
    pencere = sum(b * b for b in boylar)
    L_tam = len(vc["fullatt_block_indexes"])
    oran = vc["depth"] * tam / ((vc["depth"] - L_tam) * pencere + L_tam * tam)
    print(f"{ad:16s} yama {gh}x{gw}={ny:6d}  pencere {n_pen:4d} (HF {len(boylar):4d})  "
          f"tam N^2={tam:.3e}  pencere toplamı={pencere:.3e}  katman oranı {tam / pencere:7.1f}  32 blokta {oran:5.2f}")

# ---------------------------------------------------------------------------
print("\n=== 3. M-RoPE konum kimlikleri ===")
kucuk = cv2.resize(cv2.cvtColor(cv2.imread(str(VERI / "messi5.jpg")), cv2.COLOR_BGR2RGB), (112, 84))
metin, girdi = isle(kucuk, "Kaç kişi var?")
ids = girdi["input_ids"]
turler = (ids[0] == yapi["image_token_id"]).int().tolist()
thw = girdi["image_grid_thw"]
benim = mrope_kimlik(turler, thw.tolist())
# HF'nin get_rope_index'i yalnız config kullanır; modeli yüklemeden çağırıyoruz.
from transformers import AutoConfig  # noqa: E402
cfg = AutoConfig.from_pretrained(MODEL)
sahte = types.SimpleNamespace(config=cfg)
sahte.get_vision_position_ids = partial(Qwen2_5_VLModel.get_vision_position_ids, sahte)
hf_kim, delta = Qwen2_5_VLModel.get_rope_index(sahte, ids, torch.tensor([turler]), image_grid_thw=thw)
esik("elle M-RoPE kimliği ile HF get_rope_index farkı (en büyük)", (benim - hf_kim[:, 0]).abs().max().item(), 0)
print("grid_thw (yama):", thw[0].tolist(), "-> LLM ızgarası 1 x", thw[0, 1].item() // 2, "x", thw[0, 2].item() // 2,
      "; dizi uzunluğu", ids.shape[1], "; en büyük kimlik", benim.max().item(), "; rope_delta", delta.item())
tok = [repr(islemci.tokenizer.decode([t])) for t in ids[0].tolist()]
ilk_img = turler.index(1)
son_img = len(turler) - 1 - turler[::-1].index(1)
print(f"{'i':>3s} {'token':>20s} {'t':>4s} {'h':>4s} {'w':>4s}")
for i in list(range(ilk_img - 3, ilk_img + 5)) + list(range(son_img - 1, son_img + 4)):
    print(f"{i:>3d} {tok[i]:>20s} {benim[0, i].item():>4d} {benim[1, i].item():>4d} {benim[2, i].item():>4d}")
metin_maske = torch.tensor(turler) == 0
esik("metin token'larında max|t-h|+|t-w|", (benim[0] - benim[1]).abs()[metin_maske].max().item()
     + (benim[0] - benim[2]).abs()[metin_maske].max().item(), 0)

tc = cfg.text_config
rot = Qwen2_5_VLRotaryEmbedding(config=tc)
bolum = rot.mrope_section
print("mrope_section:", bolum, "toplam", sum(bolum), "= head_dim/2 =", tc.hidden_size // tc.num_attention_heads // 2,
      "; rope_theta", tc.rope_parameters["rope_theta"])
x = torch.zeros(1, 1, dtype=torch.float32)
cos_m, sin_m = rot(x, hf_kim)                         # (1, T, 128)
p1 = benim[0].float()                                 # metinde t = h = w = p: 1B RoPE'nin konumu bu kimliktir
frek = p1[:, None] * rot.inv_freq[None]
cos_1 = torch.cat([frek, frek], -1).cos()
esik("metin token'larında M-RoPE cos ile 1B RoPE cos farkı", (cos_m[0][metin_maske] - cos_1[metin_maske]).abs().max().item(), 0)
# Elle kurulum: frekans k, bolum'e göre t, h ya da w kimliğiyle çarpılır; yarı bölünmüş düzende iki kez yazılır.
bilesen = torch.cat([torch.full((n,), b) for b, n in enumerate(bolum)])     # (64,) 0=t, 1=h, 2=w
aci = benim[bilesen].T.float() * rot.inv_freq[None]                          # (T, 64)
cos_elle = torch.cat([aci, aci], -1).cos()
esik("bütün token'larda elle M-RoPE cos ile HF cos farkı", (cos_elle - cos_m[0]).abs().max().item(), 1e-6)
print("frekans -> bileşen:", "".join("thw"[b] for b in bilesen.tolist()))
i = ilk_img + 6
print(f"token {i} (t,h,w)={tuple(benim[:, i].tolist())}: açı_0 = {aci[i, 0].item():.4f} (t ile), "
      f"açı_16 = {aci[i, 16].item():.6f} (h ile), açı_40 = {aci[i, 40].item():.3e} (w ile)")

# ---------------------------------------------------------------------------
print("\n=== 3b. Önek-LM (PaliGemma 2) dikkat maskesi ===")


def onek_lm_maske(P, T):
    """M[i, j] = 1 ise i. konum j'ye bakar: j <= i (nedensel) ya da j < P (önek çift yönlü)."""
    i, j = torch.arange(T)[:, None], torch.arange(T)[None]
    return ((j <= i) | (j < P)).int()


M = onek_lm_maske(3, 6)
print(M.numpy())
ned = torch.tril(torch.ones(6, 6, dtype=torch.int))
print("önek içi tamamen 1:", bool(M[:3, :3].all()), "; sonek nedensel:", bool((M[3:, 3:] == ned[3:, 3:]).all()),
      "; önek sonekin geleceğine bakmaz:", bool((M[:3, 3:] == 0).all()))
print("izin verilen çift: önek-LM", int(M.sum()), ", nedensel", int(ned.sum()), ", tam çift yönlü", 36)

# ---------------------------------------------------------------------------
print("\n=== 4. Model: 4-bit NF4 yükleme ve bellek ===")
param = {"visual": 0, "embed": 0, "dil": 0}
for dosya in sorted(yol.glob("*.safetensors")):
    with safe_open(str(dosya), "pt") as f:
        for k in f.keys():
            n = math.prod(f.get_slice(k).get_shape())
            if k.startswith("visual."):
                param["visual"] += n
            elif "embed_tokens" in k or "lm_head" in k:
                param["embed"] += n
            else:
                param["dil"] += n
P = sum(param.values())
print(f"Parametre: görü {param['visual'] / 1e9:.3f} B, gömme {param['embed'] / 1e9:.3f} B, "
      f"dil blokları {param['dil'] / 1e9:.3f} B, toplam {P / 1e9:.3f} B")
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
nicem = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["model.visual", "lm_head"])  # ad baştan eşleşir
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, quantization_config=nicem,
                                                           dtype=torch.bfloat16, device_map="cuda:0")
model.eval()
print(f"Yükleme {time.time() - t0:.1f} s; get_memory_footprint {model.get_memory_footprint() / 2**30:.3f} GiB")
dort_bit = [n for n, mod in model.named_modules() if isinstance(mod, bitsandbytes.nn.Linear4bit)]
print(f"4-bit katman: {len(dort_bit)}; görü kodlayıcıda {sum('visual' in n for n in dort_bit)}")
kuram = (param["dil"] * nf4_bit() / 8 + (param["visual"] + param["embed"]) * 2) / 2**30
print(f"Kuram: dil blokları {nf4_bit():.4f} bit/param, görü + gömme bfloat16 -> {kuram:.3f} GiB")
esik("ölçülen ile kuramsal ağırlık belleğinin bağıl farkı",
     abs(model.get_memory_footprint() / 2**30 - kuram) / kuram, 0.05)
# Gömme 4-bit'e çevrilmez ve tied lm_head ile paylaşılır (3B'de tie_word_embeddings).
print("tie_word_embeddings:", cfg.text_config.tie_word_embeddings if hasattr(cfg.text_config, "tie_word_embeddings") else cfg.tie_word_embeddings)


def uret(girdi, n=256):
    girdi = girdi.to("cuda:0")
    with torch.inference_mode():
        cikti = model.generate(**girdi, max_new_tokens=n, do_sample=False)
    return islemci.batch_decode(cikti[:, girdi["input_ids"].shape[1]:], skip_special_tokens=True)[0]


# ---------------------------------------------------------------------------
print("\n=== 5. Görüntü sorusu, mutlak koordinatlı kutu ve nokta ===")
bgr = cv2.imread(str(VERI / "messi5.jpg"))
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
H, W = rgb.shape[:2]
_, girdi = isle(rgb, "Bu görüntüde ne oluyor? Tek cümleyle Türkçe cevap ver.")
t0 = time.time()
print("Cevap:", uret(girdi, 64).strip(), f"({time.time() - t0:.1f} s)")
soru_kutu = "Locate every person and the ball in the image, output their bbox coordinates in JSON format."
_, girdi = isle(rgb, soru_kutu)
H2, W2 = (girdi["image_grid_thw"][0, 1:] * 14).tolist()
print(f"Orijinal {W}x{H}; modelin gördüğü {W2}x{H2}; koordinatlar bu ızgarada mutlak piksel")
yanit = uret(girdi, 400)
print("Ham çıktı:", yanit.strip().replace("\n", " "))
kutular = json.loads(re.search(r"\[.*\]", yanit, re.S).group(0))
sx, sy = W / W2, H / H2
ciz = bgr.copy()
for k in kutular:
    x1, y1, x2, y2 = k["bbox_2d"]
    assert 0 <= x1 < x2 <= W2 and 0 <= y1 < y2 <= H2, k
    o = [round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy)]
    print(f"  {k.get('label', '?'):10s} model {k['bbox_2d']} -> orijinal {o}")
    renk = (0, 140, 255) if "ball" in k.get("label", "") else (60, 200, 60)
    cv2.rectangle(ciz, (o[0], o[1]), (o[2], o[3]), renk, 2)
    cv2.putText(ciz, k.get("label", "?"), (o[0], max(12, o[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, renk, 1)
esik("kutu sayısı", len(kutular), 2, kucuk=False)
_, girdi = isle(rgb, "Point to the ball in the image. Output a JSON list with one object that has the key point_2d as [x, y] and the key label.")
yanit = uret(girdi, 64)
print("Nokta ham çıktı:", yanit.strip().replace("\n", " "))
nokta = json.loads(re.search(r"\[.*\]|\{.*\}", yanit, re.S).group(0))
nokta = nokta[0] if isinstance(nokta, list) else nokta
if "point_2d" in nokta:
    px, py = nokta["point_2d"]
else:                                           # model nokta yerine kutu verdi: merkezi al, bunu yaz
    x1, y1, x2, y2 = nokta["bbox_2d"]
    px, py = (x1 + x2) // 2, (y1 + y2) // 2
    print("  uyarı: model point_2d yerine bbox_2d döndürdü; kutu merkezi kullanıldı")
print(f"  nokta model ({px}, {py}) -> orijinal ({round(px * sx)}, {round(py * sy)})")
cv2.circle(ciz, (round(px * sx), round(py * sy)), 6, (0, 0, 255), -1)
cv2.imwrite(str(CIKTI / "0031_kutular.png"), ciz)
print("Kaydedildi: kod/cikti/0031_kutular.png")

# ---------------------------------------------------------------------------
print("\n=== 6. Çözünürlük ve küçük metin: aynı görüntü, dört token bütçesi ===")
tuval = np.full((1344, 1344, 3), 255, np.uint8)
cv2.rectangle(tuval, (80, 80), (1264, 1264), (40, 40, 40), 3)
cv2.putText(tuval, "DEPO ETIKETI", (420, 300), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4)
cv2.putText(tuval, "SERI NO: 48A7-K93", (560, 900), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
(tw, th), _ = cv2.getTextSize("SERI NO: 48A7-K93", cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
print(f"Tuval 1344x1344; küçük satırın büyük harf yüksekliği {th} px")
soru_ocr = "What is the serial number (SERI NO) written in the image? Answer with the serial number only."
olcum = []
for butce in [64, 256, 1024, 2304]:
    en_cok = butce * 28 * 28
    _, girdi = isle(tuval, soru_ocr, en_cok=en_cok)
    thw = girdi["image_grid_thw"][0].tolist()
    nt = thw[1] * thw[2] // 4
    olcek = thw[1] * 14 / 1344
    g = girdi.to("cuda:0")
    with torch.inference_mode():
        model(**g)                                           # ısınma
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        model(**g)                                           # yalnız prefill
        torch.cuda.synchronize()
        sure = time.time() - t0
    tepe = torch.cuda.max_memory_allocated() / 2**30
    cevap = uret(girdi, 24).strip()
    dogru = "48A7-K93" in cevap.replace(" ", "")
    olcum.append((nt, sure, tepe, dogru))
    print(f"bütçe {butce:5d}: ızgara {thw}, görsel token {nt:5d}, satır yüksekliği ~{th * olcek:4.1f} px, "
          f"prefill {sure * 1000:7.1f} ms, tepe {tepe:5.2f} GiB, cevap '{cevap}' -> {'DOĞRU' if dogru else 'YANLIŞ'}")
tepe_genel = max(o[2] for o in olcum)
esik("tepe GPU belleği (GiB)", tepe_genel, 6.0)

# ---------------------------------------------------------------------------
print("\n=== 7. 16 GB GPU için bellek hesabı (Qwen2.5-VL Tablo 1) ===")
lisans = re.search(r"^license(?:_name)?:\s*(\S+)", (yol / "README.md").read_text(encoding="utf-8"), re.M)
print("Model kartındaki lisans (README.md):", lisans.group(1) if lisans else "bulunamadı")
V = 151646                                                   # sözlük boyutu (Tablo 1)
modeller = {  # ad: (ViT, dil toplamı, gömme+lm_head, katman, KV başlık, başlık boyutu)
    "3B (ölçülen)": (param["visual"], param["dil"] + param["embed"], param["embed"], 36, 2, 128),
    "7B": (0.675e9, 7.6e9, 2 * V * 3584, 28, 4, 128),       # ViT ve dil boyutu: Qwen2-VL Tablo 1
    "72B": (0.675e9, 72e9, 2 * V * 8192, 80, 8, 128)}       # gömme bağlı değil: giriş + çıkış
T = 8192
print(f"{'model':14s} {'ağırlık':>11s} {'KV/token':>10s} {'KV (8K, bf16)':>14s} {'toplam':>11s}  16 GB'a sığar mı")
for ad, (pv, pd, pg, L, hkv, dh) in modeller.items():
    w4 = ((pd - pg) * nf4_bit() / 8 + (pv + pg) * 2) / 2**30   # bloklar NF4; ViT ve gömme bfloat16
    kv_tok = 2 * L * hkv * dh * 2
    kv = kv_tok * T / 2**30
    top = w4 + kv + 1.0                                      # +1 GiB aktivasyon ve CUDA bağlamı payı
    print(f"{ad:14s} {w4:7.2f} GiB {kv_tok / 1024:7.0f} KiB {kv:10.2f} GiB {top:7.2f} GiB  {'evet' if top < 16 else 'hayır'}")

# ---------------------------------------------------------------------------
kenar = np.unique(np.round(np.logspace(np.log10(28), np.log10(5000), 300)).astype(int))
tok_v = [gorsel_token(k, k, en_az=EN_AZ, en_cok=EN_COK)[3] for k in kenar]
tok_s = [gorsel_token(k, k, en_az=EN_AZ, en_cok=1280 * 28 * 28)[3] for k in kenar]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].loglog(kenar, tok_v, label="Qwen2.5-VL, max_pixels=12 845 056")
ax[0].loglog(kenar, tok_s, "--", label="max_pixels=1280·28²")
for y, ad in [(576, "LLaVA-1.5 (336 px): 576"), (256, "Gemma 3: 256"), (32, "BLIP-2 Q-Former: 32")]:
    ax[0].axhline(y, color="gray", lw=0.8, ls=":")
    ax[0].text(30, y * 1.12, ad, fontsize=8, color="dimgray")
ax[0].set_xlabel("kare görüntünün kenarı (piksel)")
ax[0].set_ylabel("LLM'e giden görsel token")
ax[0].set_title("Dinamik çözünürlük: token ~ (kenar/28)²")
ax[0].legend(fontsize=8, loc="lower right")
nt_l = [o[0] for o in olcum]
ax[1].plot(nt_l, [o[1] * 1000 for o in olcum], "o-", label="prefill süresi (ms)")
for o in olcum:
    ax[1].annotate("doğru" if o[3] else "yanlış", (o[0], o[1] * 1000), textcoords="offset points",
                   xytext=(4, -12), fontsize=8)
ax[1].set_xscale("log")
ax[1].set_xlabel("görsel token (aynı 1344x1344 tuval)")
ax[1].set_ylabel("prefill süresi (ms)")
ax2 = ax[1].twinx()
ax2.plot(nt_l, [o[2] for o in olcum], "s--", color="tab:orange", label="tepe bellek (GiB)")
ax2.set_ylabel("tepe GPU belleği (GiB)")
ax[1].set_title("Token bütçesi: maliyet ve küçük metin okuma")
fig.tight_layout()
fig.savefig(CIKTI / "0031_token_butcesi.png", dpi=130)
print("\nKaydedildi: kod/cikti/0031_token_butcesi.png")
```

Gerçek çıktı (bu makinede, son çalıştırma):

```
Python 3.12.10, torch 2.15.0+cu132, transformers 5.23.0, bitsandbytes 0.50.2, OpenCV 5.1.0, NumPy 2.5.4
GPU: NVIDIA GeForce RTX 5070 Ti
İşlemci: patch_size=14, merge_size=2, temporal_patch_size=2, min_pixels=3136, max_pixels=12845056

=== 1. Dinamik çözünürlük: formül ve işlemci aynı token sayısını mı veriyor ===
görüntü                        H x W     H2 x W2   yama  token        grid_thw    pad         oran
Qwen2-VL örneği 224x224    224x224     224x224      256     64     [1, 16, 16]     64 1.000->1.000
messi5.jpg                 342x548     336x560      960    240     [1, 24, 40]    240 1.602->1.667
fruits.jpg                 480x512     476x504     1224    306     [1, 34, 36]    306 1.067->1.059
building.jpg               600x868     588x868     2604    651     [1, 42, 62]    651 1.447->1.476
çok küçük 20x20             20x20       56x56        16      4       [1, 4, 4]      4 1.000->1.000
şerit 100x2000             100x2000    112x1988    1136    284     [1, 8, 142]    284 20.000->17.750
büyük 3000x4000           3000x4000   2996x4004   61204  15301   [1, 214, 286]  15301 1.333->1.336
çok büyük 6000x8000       6000x8000   3080x4116   64680  16170   [1, 220, 294]  16170 1.333->1.336
formül ile işlemci arasındaki uyuşmazlık sayısı: 0 (eşik <= 0) GEÇTİ
224x224: 64 görsel token + <|vision_start|> + <|vision_end|> = 66 (Qwen2-VL §2.1: 66)
pixel_values satır boyutu: (256, 1176) = (yama sayısı, 3 x 2 x 14 x 14 = 1176 )
üst sınır kolu: 6000x8000 ->  (3080, 4116) ; piksel 12677280 <= 12845056
LLaVA-1.5 (336 px, 14 px yama): her görüntü 576 token; en-boy oranı 1.000'e zorlanır

=== 2. Pencereli dikkat: pencere sayısı ve dikkat çifti sayısı ===
ViT: depth=32, window_size=112 px, tam dikkat blokları=[7, 15, 23, 31]
messi5.jpg       yama 24x40=   960  pencere   15 (HF   15)  tam N^2=9.216e+05  pencere toplamı=6.144e+04  katman oranı    15.0  32 blokta  5.45
448x448          yama 32x32=  1024  pencere   16 (HF   16)  tam N^2=1.049e+06  pencere toplamı=6.554e+04  katman oranı    16.0  32 blokta  5.57
büyük 3000x4000  yama 214x286= 61204  pencere  972 (HF  972)  tam N^2=3.746e+09  pencere toplamı=3.869e+06  katman oranı   968.1  32 blokta  7.94

=== 3. M-RoPE konum kimlikleri ===
elle M-RoPE kimliği ile HF get_rope_index farkı (en büyük): 0 (eşik <= 0) GEÇTİ
grid_thw (yama): [1, 6, 8] -> LLM ızgarası 1 x 3 x 4 ; dizi uzunluğu 38 ; en büyük kimlik 29 ; rope_delta -8
  i                token    t    h    w
 12               'user'   12   12   12
 13                 '\n'   13   13   13
 14   '<|vision_start|>'   14   14   14
 15      '<|image_pad|>'   15   15   15
 16      '<|image_pad|>'   15   15   16
 17      '<|image_pad|>'   15   15   17
 18      '<|image_pad|>'   15   15   18
 19      '<|image_pad|>'   15   16   15
 25      '<|image_pad|>'   15   17   17
 26      '<|image_pad|>'   15   17   18
 27     '<|vision_end|>'   19   19   19
 28                 'Ka'   20   20   20
 29                  'ç'   21   21   21
metin token'larında max|t-h|+|t-w|: 0 (eşik <= 0) GEÇTİ
mrope_section: [16, 24, 24] toplam 64 = head_dim/2 = 64 ; rope_theta 1000000.0
metin token'larında M-RoPE cos ile 1B RoPE cos farkı: 0 (eşik <= 0) GEÇTİ
bütün token'larda elle M-RoPE cos ile HF cos farkı: 0 (eşik <= 1e-06) GEÇTİ
frekans -> bileşen: tttttttttttttttthhhhhhhhhhhhhhhhhhhhhhhhwwwwwwwwwwwwwwwwwwwwwwww
token 21 (t,h,w)=(15, 16, 17): açı_0 = 15.0000 (t ile), açı_16 = 0.505964 (h ile), açı_40 = 3.023e-03 (w ile)

=== 3b. Önek-LM (PaliGemma 2) dikkat maskesi ===
[[1 1 1 0 0 0]
 [1 1 1 0 0 0]
 [1 1 1 0 0 0]
 [1 1 1 1 0 0]
 [1 1 1 1 1 0]
 [1 1 1 1 1 1]]
önek içi tamamen 1: True ; sonek nedensel: True ; önek sonekin geleceğine bakmaz: True
izin verilen çift: önek-LM 24 , nedensel 21 , tam çift yönlü 36

=== 4. Model: 4-bit NF4 yükleme ve bellek ===
Parametre: görü 0.669 B, gömme 0.311 B, dil blokları 2.775 B, toplam 3.755 B
Yükleme 9.6 s; get_memory_footprint 3.118 GiB
4-bit katman: 252; görü kodlayıcıda 0
Kuram: dil blokları 4.1270 bit/param, görü + gömme bfloat16 -> 3.158 GiB
ölçülen ile kuramsal ağırlık belleğinin bağıl farkı: 0.0128778 (eşik <= 0.05) GEÇTİ
tie_word_embeddings: True

=== 5. Görüntü sorusu, mutlak koordinatlı kutu ve nokta ===
Cevap: Bir futbol oynarken. (1.7 s)
Orijinal 548x342; modelin gördüğü 560x336; koordinatlar bu ızgarada mutlak piksel
Ham çıktı: ```json [ 	{"bbox_2d": [69, 58, 467, 329], "label": "person"}, 	{"bbox_2d": [346, 284, 396, 331], "label": "the ball"} ] ```
  person     model [69, 58, 467, 329] -> orijinal [68, 59, 457, 335]
  the ball   model [346, 284, 396, 331] -> orijinal [339, 289, 388, 337]
kutu sayısı: 2 (eşik >= 2) GEÇTİ
Nokta ham çıktı: ```json [ 	{"point_2d": [367, 304], "label": "ball"} ] ```
  nokta model (367, 304) -> orijinal (359, 309)
Kaydedildi: kod/cikti/0031_kutular.png

=== 6. Çözünürlük ve küçük metin: aynı görüntü, dört token bütçesi ===
Tuval 1344x1344; küçük satırın büyük harf yüksekliği 14 px
bütçe    64: ızgara [1, 16, 16], görsel token    64, satır yüksekliği ~ 2.3 px, prefill    88.1 ms, tepe  3.26 GiB, cevap '100000000000' -> YANLIŞ
bütçe   256: ızgara [1, 32, 32], görsel token   256, satır yüksekliği ~ 4.7 px, prefill   139.7 ms, tepe  3.30 GiB, cevap '46A7-4/03' -> YANLIŞ
bütçe  1024: ızgara [1, 64, 64], görsel token  1024, satır yüksekliği ~ 9.3 px, prefill   306.5 ms, tepe  3.56 GiB, cevap '4BA7-K93' -> YANLIŞ
bütçe  2304: ızgara [1, 96, 96], görsel token  2304, satır yüksekliği ~14.0 px, prefill   720.5 ms, tepe  4.00 GiB, cevap '48A7-K93' -> DOĞRU
tepe GPU belleği (GiB): 3.99941 (eşik <= 6) GEÇTİ

=== 7. 16 GB GPU için bellek hesabı (Qwen2.5-VL Tablo 1) ===
Model kartındaki lisans (README.md): qwen-research
model              ağırlık   KV/token  KV (8K, bf16)      toplam  16 GB'a sığar mı
3B (ölçülen)      3.16 GiB      36 KiB       0.28 GiB    4.44 GiB  evet
7B                6.41 GiB      56 KiB       0.44 GiB    7.85 GiB  evet
72B              39.28 GiB     320 KiB       2.50 GiB   42.78 GiB  hayır

Kaydedildi: kod/cikti/0031_token_butcesi.png
```

#### Çıktıyı okumak

- **Token formülü (Bölüm 2-3).** Sekiz durumun hepsinde formül, `image_grid_thw` ve `image_pad` sayısı aynı (uyuşmazlık 0). 224×224 → 64 token (+2 = 66, makale). 6000×8000 tavan koluna girer: 3080×4116, 16 170 token. Şerit 100×2000: oran 20 → 17,75 (28 katına yuvarlama oranı küçük kaydırır). LLaVA-1.5'te hepsi 576.
- **Pencereli dikkat (Bölüm 4).** Pencere sayıları HF ile aynı (15, 16, 972). 32 katmanda hız artışı 5,45 / 5,57 / 7,94; sınır 8'e büyük görüntüde yaklaşılır.
- **M-RoPE (Bölüm 5-6).** Elle kimlik ile HF farkı 0; metinde üç bileşen eşit (fark 0) ve kosinüsler 1B RoPE ile aynı (fark 0). `mrope_section` [16, 24, 24], `rope_theta` 1 000 000. Token 21'de açılar 15,0000, 0,505964, 3,023e-03: elle örnek C ile aynı.
- **Önek-LM (Bölüm 3b).** Matris Şekil 3'tür; izinli çift sayısı 24, nedensel 21, tam 36.
- **Bellek.** Ağırlık 3,118 GiB; kuram 3,158 GiB (fark %1,3). Parametre sayısı 3,755B. Bit/parametre 4,127.
- **Soru ve kutu.** Türkçe istem "Bir futbol oynarken." der: kısa ve eksik, ama doğru yönde. Kutular model uzayındadır (560×336) ve geri çevrilince özgün görüntüye oturur. Nokta çıktısı top kutusunun merkezine yakın (367, 304) vs kutu merkezi (371, 307,5). Bu tek bir görüntüdür; ölçüm değil, çalışan örnektir.
- **Küçük yazı (Bölüm 6 çıktısı).** Tuval aynı, bütçe değişir. 64 ve 256 token'da cevap yanlıştır (yazı 2,3 ve 4,7 piksele iner), 1024'te yakındır ama yanlış (9,3 piksel: "4BA7-K93" yerine "48A7-K93"), 2304'te doğrudur (14 piksel, ölçek 1). Prefill süresi bütçeyle artar; tepe bellek 3,26 → 4,00 GiB. Bu kuralın tek bir cümle ve tek bir tuvalle ölçülmüş örneğidir; "yazı yüksekliği yamanın (14 piksel) altına inince okuma çöker" çıkarımı, çok sayıda yazı tipi ve görüntüyle sınanmadı.
- **Seçim tablosu.** 3B (4,44 GiB) ve 7B (7,85 GiB) 16 GB'a sığar; 72B (42,78 GiB) sığmaz. Model kartı lisansı: 3B için `qwen-research`. Ticari kullanım için lisansı kendin oku.

![Kare görüntü kenarına göre görsel token sayısı ve token bütçesine göre prefill süresi](gorsel/k4-sek-04.png)

Şekil 4. Sol: kare görüntünün kenarına göre LLM'e giden token (log-log); eğim 2, yani token ∝ kenar². Sağ: aynı tuvalde token bütçesine göre prefill süresi ve tepe bellek; etiket cevabın doğruluğunu gösterir.

![messi5.jpg üzerinde modelin ürettiği kişi ve top kutuları ile top noktası](gorsel/k4-sek-05.png)

Şekil 5. Qwen2.5-VL-3B'nin kutu çıktısı, özgün görüntüye geri çevrilmiş. Yeşil: kişi, turuncu: top, kırmızı nokta: nokta çıktısı.

> **Sınırlar: bu sonucu abartma.** (1) Tek model (3B, 4-bit), tek tohum, açgözlü üretim; 4-bit nicemleme küçük yazıda doğruluğu düşürmüş olabilir ve bu deneyde ayrılmadı. (2) Küçük yazı deneyi tek bir sentetik tuvaldir; "2304 token gerekir" genel bir eşik değildir. (3) Kutu doğruluğu IoU ile ölçülmedi; yalnız kutunun görüntüde makul yere oturduğuna ve dönüşümün doğru olduğuna bakıldı. (4) Süreler tek ölçümdür ve makineye bağlıdır. (5) Diğer aileler (PaliGemma 2, Gemma 3, InternVL3, Molmo, Qwen3-VL) çalıştırılmadı.

### Sık yapılan hatalar

**Hata 1: Kutuyu modelin gördüğü boyuta göre değil özgün boyuta göre çizmek.** Belirti: kutular görüntünün bir tarafına doğru kayar. Neden: Qwen2.5-VL koordinatı *H*′×*W*′ (28'in katları) üzerinde mutlak piksel olarak yazar. Çözüm: *x*·*W*/*W*′ ve *y*·*H*/*H*′ ile çevir (Bölüm 7). Normalleştirilmiş koordinat (0-1 ya da 0-1000) varsayma.

**Hata 2: max\_pixels'i unutmak.** Belirti: 3000×4000 bir fotoğraf 15 301 görsel token verir ve KV önbelleği (bfloat16, nicemlenmez) 3B'de 538 MiB tutar; ViT'te dört tam dikkat katmanı yavaşlar. Çözüm: iş için gerekli bütçeyi seç (`min_pixels`, `max_pixels`); okuma işinde yüksek, sahne anlamada düşük tut. Makale de "daha büyük her zaman daha iyi değil" der (§3.3.1).

**Hata 3: M-RoPE kimliğini 1B konumla karıştırmak.** Belirti: kendi üretim döngünde `position_ids`'i `arange(T)` olarak verince cevap bozulur. Neden: görüntüden sonraki metin `s + max(G_h, G_w)`'den başlar, *T*'den değil; fark `rope_deltas` ile (burada −8) taşınır. Çözüm: `get_rope_index`'i kullan, `generate`'e bırak; el yapımı döngüde `rope_deltas`'ı önbellekle sakla.

**Hata 4: Görü kodlayıcıyı da 4-bit'e çevirmek.** Risk: görüntü sorularında sessiz kalite düşüşü (bu derste ölçülmedi). Neden: görü kodlayıcı küçük (0,669B) ama tüm görsel bilgi ondan geçer; nicemleme hatası bütün token'lara yayılabilir. Çözüm: `llm_int8_skip_modules=["model.visual", "lm_head"]`; sonra 4-bit katmanlar arasında `visual` geçmediğini say (burada 0).

**Hata 5: Düşük bütçede küçük yazı okutup "model OCR yapamaz" demek.** Belirti: seri numarası okunmaz. Neden: harf yüksekliği yamanın altına iner (14 pikseli 2,3 piksele indiren 64 token). Çözüm: yazı yüksekliğini (yama için ≥ 14 piksel) hesapla; bütçeyi buna göre aç ya da yazı bölgesini kırpıp ayrı ver.

**Hata 6: Nokta isteğinde çıktı anahtarını söylememek.** Belirti: betiğin ilk çalıştırmasında "Point to the ball, output its coordinates in JSON format" isteği `point_2d` yerine `bbox_2d` verdi; anahtar okuma `KeyError` ile çöktü. Çözüm: istemde anahtarı adlandır (`point_2d` as [x, y]) ve betikte iki biçimi de karşıla. Çıktı biçimi istemle yönetilir; model "nokta" kelimesinden tek başına biçim çıkarmaz.

**Hata 7: Soruyu görüntüden önce koyup görüntünün soruyu gördüğünü sanmak.** Belirti: nedensel (Qwen türü) modelde görüntü token'larının soruya göre öznitelik çıkarmasını beklemek. Neden: görüntü token'ları sorudan önce gelir ve sorunun token'larını göremez. Önek-LM'de (PaliGemma 2) görebilir. Çözüm: düzeni modele göre seç; soru görüntüden sonra gelsin ya da modelin eğitim düzenini izle.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Qwen2.5-VL işlemcisi 1080×1920 bir kareyi (varsayılan sınırlarla) kaç görsel token'a çevirir?

a) 2645

b) 2691

c) 5382

d) 10 764

**Soru 2.** Bir görüntünün ilk token'ı konum *s* = 7'de başlıyor; birleştirilmiş ızgara 5×3 (5 satır, 3 sütun). Görüntüden sonra gelen ilk token'ın (`vision_end`) kimliği kaçtır?

a) 22

b) 10

c) 12

d) 13

**Soru 3.** Bir ViT'in 32 katmanından 4'ü tam, 28'i pencerelidir. Görüntü çok büyüdükçe pencereli katmanın dikkat çifti, tam katmanınkine göre ihmal edilebilir hâle gelir. Bütün ağın dikkat-çifti maliyetindeki azalma için üst sınır nedir?

a) 4

b) 8

c) 28

d) 32

**Soru 4.** Model 560×336 girdi gördü ve özgün görüntü 548×342. Model *x*₁ = 346 yazdı. Özgün koordinatta *x*₁ (en yakın tam sayı) kaçtır?

a) 339

b) 346

c) 354

d) 352

**Soru 5.** Önek-LM maskesinde *P* = 4, *T* = 8. Kaç (sorgu, anahtar) çiftine izin verilir?

a) 36

b) 44

c) 64

d) 42

### Kendin yap

1. **Token bütçesi.** 720×1280 bir video karesi Qwen2.5-VL'ye varsayılan sınırlarla girer. (a) *H*′, *W*′, yama sayısı ve token sayısı. (b) 3B için KV bellek (MiB). (c) 10 kare için toplam token. (d) Aynı iş *P*ₘₐₓ = 1280·28² ile 1080×1920 karede kaç token verir? **Cevap:** (a) 720/28 = 25,71 → 26, *H*′ = 728; 1280/28 = 45,71 → 46, *W*′ = 1288. Yama 52·92 = 4784; token 26·46 = 1196. (b) 1196·36 864/2²⁰ = 42,0 MiB. (c) 11 960 token. (d) 1080·1920 = 2 073 600 > 1 003 520: *β* = √(2 073 600/1 003 520) = 1,4375; *H*′ = 28⌊1080/(1,4375·28)⌋ = 28⌊26,83⌋ = 728; *W*′ = 28⌊47,70⌋ = 1316; token 26·47 = 1222 (≤ 1280). Dikkat: iki kenar da aşağı yuvarlanır.
2. **M-RoPE'yi elle uygula.** Dizi: 3 metin token'ı (kimlik 0, 1, 2), `vision_start`, bir görüntü (`grid_thw` = [1, 4, 6]), `vision_end`, 2 metin token'ı. (a) Her token'ın (*t*, *h*, *w*) kimliğini yaz. (b) `rope_delta` kaç? (c) (*h*, *w*) = (5, 6) kimlikli token için *i* = 16 ve *i* = 40 düzlemlerinin açıları (*d*ₕ = 128, *b* = 10⁶)? **Cevap:** (a) Birleştirilmiş ızgara 2×3 = 6 token. `vision_start` kimliği 3 (3, 3, 3). Görüntü *s* = 4: (4, 4 + *r*, 4 + *c*): (4, 4, 4), (4, 4, 5), (4, 4, 6), (4, 5, 4), (4, 5, 5), (4, 5, 6). Sonraki: 4 + max(2, 3) = 7: `vision_end` (7, 7, 7); metin (8, 8, 8), (9, 9, 9). (b) *T* = 3 + 1 + 6 + 1 + 2 = 13, en büyük kimlik 9: delta = 10 − 13 = −3. (c) Token (4, 5, 6): *i* = 16 yükseklik düzlemidir: 5·*θ*₁₆ = 5·0,031623 = 0,1581. *i* = 40 genişlik düzlemidir: 6·*θ*₄₀ = 6·1,778·10⁻⁴ = 1,067·10⁻³.
3. **16 GB'a sığma.** (a) Qwen2-VL-7B ağırlıkları nicemlenmeden bfloat16 saklanırsa (ViT 0,675B + LLM 7,6B) kaç GiB tutar? 16 GB GPU'ya, KV (8K, 56 KiB/token) ve 1 GiB payla sığar mı? (b) 4-bit'te (kod çıktısı: ağırlık 6,41 GiB) 32K bağlamda KV ve toplam kaç GiB? (c) 3B'de gömme (giriş ve çıkış) bağlı mı, 7B'de? **Cevap:** (a) 8,275·10⁹·2/2³⁰ = 15,41 GiB; KV 0,44 GiB; toplam 15,41 + 0,44 + 1 = 16,85 > 16: sığmaz. (b) KV = 32 768·56 KiB = 1,75 GiB; toplam 6,41 + 1,75 + 1 = 9,16 GiB: sığar. (c) Qwen2.5-VL Tablo 1: 7B ve 72B'de gömme bağlı değil (giriş ve çıkış ayrı), 3B'de bağlı. Bu yüzden koddaki 7B ve 72B satırlarında gömme 2·*V*·*d* alındı; 3B'de *V*·*d*.

**Medium yazısı fikri.** Başlık: "Bir görüntü kaç token eder? Qwen-VL'in dinamik çözünürlüğünü elle çözmek". Üç şekil: (1) Şekil 4'teki token-kenar eğrisi, (2) Şekil 2'deki M-RoPE ızgarası, (3) küçük yazı deneyinin bütçe-doğruluk-süre grafiği.

## Konu 5: VLM ile video anlama

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0031).** Qwen2.5-VL bir 252×336 görüntüyü kaç görsel token'a çevirir? Yama ve birleştirme adımlarını say.

**Soru 2 (Ders 0031).** M-RoPE bir görüntü token'ına hangi (*t*, *h*, *w*) kimliğini verir? Metin token'ına?

**Soru 3 (Ders 0013).** GQA'da KV önbellek token başına kaç bayt tutar?

### Neden gerekli

Bir görüntü yüzlerce token eder. Bir video, görüntülerin zamanla çarpımıdır. Üç sorun çıkar:

- **Bütçe.** 10 dakikalık video, 2 FPS'te 1200 kare eder. Kare başına 256 token ile 300 binin üstünde token çıkar; bağlam 32 768'dir. Videoyu *seçerek* ya da *sıkıştırarak* sığdırmak gerekir.
- **Zaman.** Kareler sıralı gelir; sıra ve süre bilgisi konum kimliğinden gelir. Kimlik kare sayısına bağlıysa, 1 FPS ile 4 FPS'te aynı olay farklı görünür. Model "ne zaman" sorusuna güvenle cevap veremez.
- **Ölçüt geçerliliği.** Video ölçütlerinin birçok sorusu tek karedeki bir nesneyle ya da metin önselleriyle çözülür. Doğruluk yükselse bile modelin zamanı anladığı sonucu çıkmaz. Kör (görüntüsüz) ve tek kare taban çizgisi olmadan ölçütü okuma.

Bu ders, kod içinde çalışan bir 3B modelle (4-bit) bu üç soruyu ölçer. Sonuçlar küçük ve sentetik bir test setindedir; sınırları "Çıktıyı okumak" bölümünde yazılıdır.

### Sezgi

Video, *f* kare/saniyelik bir *N* kare dizisidir; *i*. karenin zamanı *t*ᵢ = *i*/*f*. VLM bu diziyi görüntü token'ları olarak okur. Üç kol vardır:

Ön koşul: Ders 0031 (Qwen2-VL ve Qwen2.5-VL). Video kodlayıcılarını (VideoMAE, V-JEPA 2) Aşama 5, Ders 0035 anlatır; çözme ve kare hattı Aşama 8, Ders 0024-0025'tedir. Burada kodlayıcı hazır alınır, kare seçimi ve token bütçesi ölçülür.

- **Hangi kareleri al?** Düzgün, sabit FPS ya da sahne değişimine göre. Çok az kare olayı kaçırır; çok kare bütçeyi aşar.
- **Karelerden kaç token çıkar?** İki kare tek 3B yamada birleşir (token yarıya iner). Havuzlama ve komşu token birleştirme ek tasarruf verir.
- **Zamanı modele nasıl söyle?** Qwen2-VL: kare sayacı. Qwen2.5-VL: mutlak zamana hizalı M-RoPE kimliği. Qwen3-VL: metin olarak yazılmış damga (`<1.2 seconds>`).

![Video hattı: video, örnekleme, 3B yama, görü kodlayıcı ve 2x2 birleştirme, dil modeli; örnek sayılarla](gorsel/k5-sek-01.png)

*Şekil 1. Video hattı (Qwen2-VL §2.1 "Unified Image and Video Understanding"; Qwen2.5-VL §2.1.2). İki ardışık kare tek ızgaraya girer; token sayısı kare sayısının yarısı kadar ızgara ile belirlenir.*

![Zaman kimliği: 1, 2 ve 4 FPS için ızgara zaman kimlikleri; kimlik saniyenin iki katıdır](gorsel/k5-sek-02.png)

*Şekil 2. Zamana hizalı M-RoPE kimliği (Qwen2.5-VL §2.1.3, Şekil 1). FPS değişince noktalar sıklaşır; kimlik-saniye oranı sabit kalır. Model kimlik farkından süreyi okur.*

![Uzun video hattı: 10 saniyelik pencerelerde evet/hayır taraması, aday pencerede kare sorgusu, olay aralığı](gorsel/k5-sek-03.png)

*Şekil 3. Gözetim videosunda olay arama hattı (Bölüm 8 çıktısı). Önce ucuz yerel eleme, sonra yalnız adayda kare düzeyinde sorgu.*

### Matematik: adım adım

#### 1. Video ve zaman damgası (kod: bölüm 1)

*N* kare, *f* FPS: süre *D* = *N*/*f*; *i*. karenin (0 tabanlı) zamanı *t*ᵢ = *i*/*f*. Kod: `vtest.avi`, *N* = 795, *f* = 10, *D* = 79,5 s; PyAV (FFmpeg) ve OpenCV aynı 795 kareyi verir, ortalama piksel farkı 0. Video çözme uzun videoda darboğazdır (Qwen2-VL'nin eğitim altyapısı bölümü, çözme darboğazını anar); bu yüzden sonraki adımlar *çözmeden önce* hangi karelerin gerektiğini seçer.

#### 2. Üç örnekleme kuralı

**Düzgün (k kare).** Diziyi *k* eşit parçaya böl, her parçanın orta karesini al:

![Formül: i_j = \left\lfloor \frac{(j + \tfrac12)\,N}{k} \right\rfloor,\quad j = 0,\dots,k-1.](gorsel/k5-form-01.png)

Aralık *N*/*k* karedir; olay süresi bu aralıktan kısaysa kaçabilir.

**Sabit FPS (*f*ₛ).** Adım *a* = *f*/*f*ₛ kare; *m* = ⌊*Nf*ₛ/*f*⌋ kare alınır, *i*ⱼ = ⌊*j* *a*⌋. 3B yama iki kare ister; kare sayısı çift olmalıdır (kod çifte kırpar). Tek sayıda kare verilirse işlemci son kareyi tekrarlar (k = 9 → 5 ızgara).

**Sahne değişimi.** Her karenin renk histogramı *h*ₜ (HSV, 30×32 kutu, toplamı 1). Ardışık fark (toplam değişim uzaklığı):

![Formül: d_t = \tfrac12\sum_b |h_t(b) - h_{t-1}(b)| \in [0, 1].](gorsel/k5-form-02.png)

*d*ₜ > *τ* ise yeni sahne başlar (burada *τ* = 0,4); her sahneden bir anahtar kare alınır. Aynı histogramda *d* = 0, ayrık histogramda *d* = 1.

#### 3. Token bütçesi (Qwen2-VL §2.1; Qwen2.5-VL §2.1.2; kod: `video_token_sayisi`)

Ardışık iki kare bir *zamansal yama* oluşturur (3B evrişim, derinlik 2; Qwen2-VL §2.1 "Unified Image and Video Understanding"). Yama kenarı *p* = 14, birleştirme *m* = 2, zamansal birleştirme 2. *k* kare, *H*×*W* (28'in katı):

![Formül: g_t = \lceil k/2\rceil,\qquad T_v = g_t\cdot\frac{H}{pm}\cdot\frac{W}{pm} = \lceil k/2\rceil\cdot\frac{H}{28}\cdot\frac{W}{28}.](gorsel/k5-form-03.png)

Dizinin toplam uzunluğu *T* = *T*ᵥ + *T*ₘₑₜᵢₙ; `<|vision_start|>`, `<|vision_end|>`, sistem istemi ve soru birlikte bu çalışmada 25 token tutar (ölçüldü: 133 = 108 + 25). Bağlam sınırı *C* için koşul *T* ≤ *C*. Üç kol: *k* küçült, (*H*, *W*) küçült, ya da toplamı sınırla. Qwen2-VL eğitimde video başına 16 384 token sınırı koyar (§2.1); Qwen2.5-VL değerlendirmede en çok 768 kare ve 24 576 token kullanır (video ölçütleri bölümü). Kare başına 64 token (224×224) için 384·64 = 24 576: iki sınır aynı kareye denk gelir.

**KV belleği.** GQA ile token başına *b* = 2·*L*·*H*ₖᵥ·*d*ₕ·2 bayt; 3B: *L* = 36, *H*ₖᵥ = 2, *d*ₕ = 128 → *b* = 36 864 bayt. *T* token için KV = *T* *b*. 24 576 token: 905 969 664 bayt = 0,844 GiB.

**Dikkatin karesel terimi ne zaman baskın olur?** Token başına parametre FLOP'u 2*N*; nedensel dikkatin token başına FLOP'u yaklaşık 2*MdT* (*M* katman, *d* gizli boyut; ortalama bağlam *T*/2, skor ve değer toplama için 2×2). Eşitlik *N* = *MdT* → *T*\* = *N*/(*Md*). Ölçülen *N* = 2,775·10⁹, *M* = 36, *d* = 2048: *T*\* = 37 632. Bu uzunluğun altında ön doldurma süresi büyük ölçüde *T* ile doğrusaldır (Bölüm 7 ölçümü bunu doğrular).

#### 4. Zamansal sıkıştırma: 3B yama (kod: bölüm 3a)

Görü kodlayıcının yama gömmesi bir 3B evrişimdir: ölçülen çekirdek şekli (1280, 3, 2, 14, 14). *x*₀, *x*₁ iki karenin 3×14×14 yamaları, *W*₀, *W*₁ çekirdeğin iki zaman dilimi ise:

![Formül: y = W_0 x_0 + W_1 x_1 \quad(\text{bir ızgara vektörü}).](gorsel/k5-form-04.png)

Görüntü iki özdeş kare olarak girer (*x*₀ = *x*₁ = *x*): *y* = (*W*₀ + *W*₁)*x*, yani 2B evrişimdir. Kod bunu doğrular: göreli fark 5,48·10⁻⁷ (float32 yuvarlama). Video için *x*₀ ≠ *x*₁: *y* = (1/2)(*W*₀ + *W*₁)(*x*₀ + *x*₁) + (1/2)(*W*₀ − *W*₁)(*x*₀ − *x*₁); model iki kare arasındaki farkı *W*₀ − *W*₁ ile okuyabilir. Ölçülen ‖*W*₀ − *W*₁‖/‖*W*₀ + *W*₁‖ = 0,026: fark kanalı küçük ama sıfır değil. Sonuç: *k* kare ⌈*k*/2⌉ ızgara olur; token ve görü kodlayıcı maliyeti yarıya iner.

#### 5. Havuzlama ve token birleştirme (kod: bölüm 3b)

Ek tasarruf için iki yol. **Havuzlama:** her ızgarada 2×2 ortalama; `g_h×g_w` ızgara `⌈g_h/2⌉⌈g_w/2⌉` olur. 9×12 için 5×6 = 30 (tavan yuvarlama); 16 ızgara için 16·30 = 480 (1728'den). **Token birleştirme:** aynı konumda komşu ızgara token'ları için

![Formül: \cos(z_{j,r,c}, z_{j-1,r,c}) = \frac{z_{j,r,c}\cdot z_{j-1,r,c}}{\|z_{j,r,c}\|\,\|z_{j-1,r,c}\|} > 0{,}9](gorsel/k5-form-05.png)

ise token atılır (hareketsiz bölge). Kalan token sayısı içeriğe bağlıdır: statik kamerada çok, kesmeli videoda az atılır. Bu derste ikisi de gerçek görsel token'larla ölçülür; modeli bu azaltmayla çalıştırmadık, yalnız ne kadar yedek olduğu ölçüldü.

#### 6. LLaVA-Video: SlowFast görsel token dağıtımı (kavram)

Kavram: aynı bütçeyi eşit dağıtmak yerine iki akışa böl. *Yavaş* akış az kare alır, kare başına çok token verir (ayrıntı). *Hızlı* akış çok kare alır, kare başına az token verir (havuzlanmış; hareket). *n*ₛ yavaş kare, *p*ₛ token; `n_f` hızlı kare, `p_f` token ise

![Formül: T_v = n_s\,p_s + n_f\,p_f \le B.](gorsel/k5-form-06.png)

Örnek (bu dersin kendi sayıları, makaleden değil): *B* = 4096; yavaş *n*ₛ = 8, *p*ₛ = 256 → 2048; hızlı `n_f = 64, p_f = 32` → 2048; toplam 4096. Aynı bütçeyle tek tip dağıtım 4096/256 = 16 kare verir; SlowFast 72 kare görür. LLaVA-Video makalesi (LLaVA-Video-178K sentetik video talimat verisi, SlowFast) bu derste okunan kaynak metinler arasında yok; yukarısı yalnız kavramdır, makale sayıları doğrulanmadı.

#### 7. Mutlak zamana hizalı M-RoPE (Qwen2.5-VL §2.1.2-2.1.3; kod: bölüm 4b)

Qwen2-VL'de video için zamansal kimlik her kareyle artar (§2.1); Qwen2.5-VL bunun kare sayısına bağlı kalmasını sorun sayar (§2.1.3) ve kimliği saniyeye hizalar. Uygulama: ızgara *j* (iki kare), *t*ⱼ = 2*j*/*f* saniyede başlar (*f*: örnekleme hızı). `tokens_per_second` = *s*₀ = 2:

![Formül: \text{id}_t(j) = \left\lfloor j\cdot2\cdot s_0 / f\right\rfloor = \lfloor s_0\,t_j \rfloor,\qquad t_j = 2j / f.](gorsel/k5-form-07.png)

Kimlik farkı Δid = *s*₀Δ*t* olduğundan, RoPE'nin göreli konum özelliği (Ders 0005) gereği dikkat puanı *saniye farkına* bağlıdır: açı (*n* − *m*)*θ*ᵢ = *s*₀ Δ*t* *θ*ᵢ. 1, 2 ve 4 FPS'te aynı iki olay aynı kimlik farkına sahiptir; model olayın hızını ve süresini kimlik aralıklarından öğrenir (§2.1.2: modelin zamanın temposunu kimlik aralıklarından anlaması). Ölçüm: 1 FPS → [0, 4, 8, 12], 2 FPS → [0, 2, 4, 6, …], 4 FPS → [0, 1, 2, 3, …]; kimlik/*s*₀ = ızgaranın ilk karesinin saniyesi. Tamsayıya yuvarlama hatası en çok 1/*s*₀ = 0,5 s'dir.

**FPS verilmezse:** işlemci *f* = 24 varsayar; idₜ(*j*) = ⌊4*j*/24⌋ = ⌊*j*/6⌋ → [0, 0, 0, 0, 0, 0, 1, 1]. Zaman bozulur (Hata 1).

#### 8. Zaman aralığı yerelleştirme çıktısı ve ölçüsü

Model cevabı "başlangıç, bitiş" saniyeleri olarak yazar; Qwen2.5-VL'nin video yerelleştirme verisi saniye tabanlı ve saat-dakika-saniye-kare (hmsf) biçimli damgalar içerir (§2.2.1 "Video Data"). Ölçüt: kesişim/birleşim,

![Formül: \text{IoU}([a,b],[c,d]) = \frac{I}{(b-a) + (d-c) - I},\qquad I = \max(0,\ \min(b,d) - \max(a,c)),](gorsel/k5-form-08.png)

ve mIoU, örneklerin IoU ortalamasıdır. Qwen2.5-VL-72B, Charades-STA'da mIoU 50,9 bildirir (video ölçütleri bölümü). Taban çizgileri modelsizdir: bütün klibi vermek ya da klibin ortasına sabit 3 s koymak.

#### 9. Qwen3-VL: metin tabanlı zaman damgası (kod: bölüm 4a)

Qwen3-VL zamanı konum kimliğine değil *metne* yazar: her zamansal ızgaranın görsel token'larından önce `<t seconds>` yazılır. *t*, ızgaradaki iki karenin zamanlarının ortalamasıdır:

![Formül: t_g = \tfrac12\left(\frac{i_{2g}}{f_s} + \frac{i_{2g+1}}{f_s}\right).](gorsel/k5-form-09.png)

2 FPS örneklemde *t*₀ = (0 + 0,5)/2 = 0,25, *t*₁ = 1,25; damga tek ondalıkla yazıldığından `<0.2 seconds>`, `<1.2 seconds>` görünür (0,25 ve 1,25 ikilik gösterimde tamdır ve çifte doğru yuvarlanır; kod `transformers` ile aynı çıktıyı verir). Bu ayrıntı `transformers` uygulamasından doğrulandı; Qwen3-VL makalesi bu derste okunan kaynak metinler arasında değil. Maliyet: damga başına 6–9 metin token'ı (ölçüldü: `<0.2 seconds>` 6, `<12.5 seconds>` 7, `<1234.5 seconds>` 9). 384 ızgarada ≈ 384·7 = 2688 token; bu 24 576'nın %10,9'u eder. Karşılığında zaman, dil modelinin yazı yeteneğiyle doğrudan okunur; ek konum kimliği gerekmez.

#### 10. Uzun video stratejileri

- **Kayan pencere.** Süre *D*, pencere *w* s, adım *s*: ⌈(*D* − *w*)/*s*⌉ + 1 pencere. Her pencere ayrı ön doldurma. Toplam maliyet ≈ pencere sayısı `× c(T_w)`; `T_w` küçük olduğundan karesel terim yok, ama pencereler arası bağlam taşınmaz.
- **Önce kare altyazısı, sonra özetleme.** Her kare (ya da pencere) için kısa metin üret; metinleri LLM'e ver. Görsel ayrıntı kaybolur, ama metin uzun bağlama sığar.
- **Geri getirme ile kare seçimi.** Soru ve kare gömmelerini (SigLIP, Ders 0028) karşılaştır; en benzer *m* kareyi VLM'e ver. Bölüm 8 bu fikrin evet/hayır sürümünü kullanır: pencere → aday → kare.

#### 11. Ölçütler ve ölçüt geçerliliği

**Video-MME** (kısa videodan saatliğe; Qwen2-VL Tablo 4, altyazısız/altyazılı: 72B 71,2/77,8; 7B 63,3/69,0; 2B 55,6/60,4). **MVBench** (Tablo 4: 72B 73,6; 7B 67,0; 2B 63,2). İkisinin tasarımı bu derste okunan metinlerde ayrıntılı değildir; yalnız Qwen tablolarındaki sayılar anılır. Geçerlilik sınaması bizim ölçümümüzdür: soru türü *τ* için

![Formül: \Delta_\tau = \text{acc}_\tau(k{=}16) - \text{acc}_\tau(\text{tek kare}).](gorsel/k5-form-10.png)

`Δ_τ ≈ 0` ise o tür zamana bakmıyordur. Kör taban, şanstan yüksek çıkabilir: 4 seçenekli soruda şans 0,25'tir, ama anahtarda en sık harf 13/32 ise "hep o harfi söyle" 0,406 verir. Doğru taban, şans ile bu sabit-cevap önselinin büyüğüdür. *n* = 8 soruluk bir türde standart hata √(*p*(1 − *p*)/8), *p* = 0,5 için 0,177'dir; küçük farklar gürültüdür.

#### 12. Ön doldurma gecikmesi ve bellek

*T* ≪ *T*\* iken ön doldurma süresi ≈ *a* + *c* *T*. Ölçülen *c* (k ≥ 16 uyumu) çalıştırmadan çalıştırmaya 0,31 ile 0,35 ms/token arasında oynadı (GPU paylaşımı). Bellek artışı: son çalıştırmada 1,322 GB / 6937 token ≈ 0,19 MB/token. KV tek başına 36 864 B/token = 0,037 MB/token; geri kalanı ara etkinleşmelerdir.

### Elle örnek

#### A. Düzgün örnekleme (*N* = 795, *k* = 8)

*N*/*k* = 99,375. *j* = 0: 0,5·99,375 = 49,69 → 49, *t* = 4,9 s. *j* = 1: 1,5·99,375 = 149,06 → 149, 14,9 s. *j* = 2: 248,44 → 248, 24,8 s. *j* = 7: 7,5·99,375 = 745,31 → 745, 74,5 s. Kod: [49, 149, 248, 347, 447, 546, 645, 745]. Aralık ≈ 9,9 s: 5 saniyelik bir olay iki örnek arasına düşebilir.

#### B. Sabit FPS (*f* = 10, *f*ₛ = 2)

*a* = 5; *m* = ⌊795·2/10⌋ = 159; *i*ⱼ = 5*j*: 0, 5, 10, 15, …, 790. Çifte kırpınca 158 kare. `transformers` `sample_frames(fps=2)` de 158 kare verir; son indeksi 789'dur (benim kuralım kırpılmış 158 karede 785 verir; HF'nin indeks kuralını bu derste türetmedim, fark ≤ 0,4 s).

#### C. Sahne değişimi (250 karelik montaj)

Montaj: vtest 0–99, babun görüntüsünde kayan kırpma 50 kare (100–149), vtest 400–499. Gerçek kesmeler 100 ve 150. Sahne içi en büyük *d* = 0,048; kesmelerde *d* = 0,822 ve 0,866; eşik 0,4: kesmeler tam [100, 150] bulunur. Sahne başına anahtar kare [0, 100, 150] (3 kare). Düzgün *k* = 3: ⌊0,5·250/3⌋ = 41, ⌊1,5·83,33⌋ = 125, ⌊2,5·83,33⌋ = 208 → [41, 125, 208]: sahne sınırlarına duyarsız, hiçbiri sahne başı değil.

#### D. Token ve bellek (252×336)

*k* = 8: ⌈8/2⌉ = 4 ızgara; 252/28 = 9, 336/28 = 12 → 108 token/ızgara; *T*ᵥ = 432. Yama ızgarası [4, 18, 24]: 4·18·24 = 1728 yama, 1728/4 = 432. Dizi 432 + 25 = 457. KV: 457·36 864 = 16 846 848 B = 0,017 GB (çıktı 0,017). *k* = 9: ⌈9/2⌉ = 5 → 540. *k* = 128: 64 ızgara ·108 = 6912; +25 = 6937; KV 6937·36 864 ≈ 0,256 GB.

#### E. Bütçe tablosu (2 FPS, 768 kare tavanı, 32K bağlam)

60 s: 120 kare. 448×448 → 448/28 = 16, 16² = 256/ızgara; 60 ızgara → 15 360 (sığar). 224×224 → 64; 3840 (sığar). 600 s: 1200 kare tavana (768) iner; 448² → 384·256 = 98 304 (sığmaz); 224² → 384·64 = 24 576 (sığar). 3600 s: aynı 768 karelik tavan; saatte yalnız 768 kare (≈ 4,7 s aralık) görülür. KV (24 576 token): 0,844 GiB.

#### F. Zaman kimliği (2 FPS, 16 kare)

8 ızgara; id(*j*) = ⌊*j*·2·2/2⌋ = 2*j*: 0, 2, 4, 6, 8, 10, 12, 14. Saniye = 2*j*/2 = *j*: ızgara *j* kare 2*j* ve 2*j* + 1 içerir; ilk karenin zamanı 2*j*/2 = *j* s. 1 FPS (8 kare, 4 ızgara): ⌊*j*·4/1⌋ = 4*j* → 0, 4, 8, 12 → 0, 2, 4, 6 s. Ölçülen en büyük zamansal kimlik: 27 (1 FPS), 29 (2 FPS), 30 (4 FPS); bunlar ofset 15 + son göreli kimlik (12, 14, 15). Videodan sonraki ilk metin token'ının konumu üç durumda da 28: `<|vision_end|>` 27'dir; metin *h*/*w* kapsamını izler (15 + 11 = 26 en büyük sütun kimliği), ölçeklenmiş zaman kimliğini izlemez. Bu yüzden 4 FPS'te en büyük zaman kimliği (30) metin konumundan (28) büyüktür; bu gözlem uygulamanın davranışıdır, makaleden türetilmedi.

#### G. Havuzlama ve birleştirme (vtest, 2 FPS)

Kod, vtest'in ilk 16 saniyesinden 2 FPS ile 32 kare alır: 16 ızgara. Her ızgara 9×12 = 108; 16·108 = 1728. Havuz: 16·5·6 = 480. Birleştirme (cos > 0,9): 15 komşu ızgara çifti × 108 konum = 1620 karşılaştırma; 1728 − 515 = 1213 token atıldı, 515 kaldı (%30). Montajda 965 (%56) kaldı: kesme komşu benzerliğini düşürür (medyan 0,873, %10'luk dilim 0,243; statik kamerada 0,980 ve 0,686).

#### H. Sıra sorusu neden tek karede 0/8?

"Hangi renkli kare önce görünür" sorusunda ilk kare *t*₁ ∈ [5, 30) karede başlar ve 10 kare sürer; ikincisi *t*₂ ∈ [45, 65). Tek kare 40. karedir (4,0 s): ilki en geç 39'da biter, ikincisi en erken 45'te başlar. Tek karede renkli kare yoktur; model sabit bir harf seçer ve 8/8 yanlış çıkar. 16 karede (0,5 s adım) iki kare de görünür: 7/8.

### Kod

Dosya: `asama-7/kod/0032_video_vlm.py`. Model: `Qwen/Qwen2.5-VL-3B-Instruct`; dil blokları 4-bit NF4, görü kodlayıcı ve `lm_head` bfloat16 (ağırlık 2,42 GB). Video: `asama-4/veri/opencv/vtest.avi` (768×576, 10 FPS, 795 kare; 252×336'ya küçültülür). Üretim açgözlü; tohum 32. Tek çalıştırma 2–3 dakika (GPU kilidi bekleme hariç); tepe ayrılan bellek 5,38 GB.

- Bölüm 1: PyAV ve OpenCV ile kare çıkarma; düzgün, sabit FPS, sahne değişimi (`duzgun_indeks`, `sabit_fps_indeks`, `sahne_farki`).
- Bölüm 2: `video_token_sayisi`; her satırda formül, işlemcinin `video_grid_thw` çıktısıyla karşılaştırılır; bütçe tablosu; KV belleği.
- Bölüm 3-4: 3B yama eşdeğerliği, havuzlama, birleştirme; Qwen3-VL damgası; Qwen2.5-VL zaman kimliği (HF `get_rope_index` ile birebir).
- Bölüm 5: 32 soruluk sentetik test (sıra, yön, sayma, statik); kör, tek kare ve *k* ∈ {2, 4, 8, 16, 32}.
- Bölüm 6-8: zaman aralığı yerelleştirme (IoU, taban çizgileri); ön doldurma gecikmesi ve bellek; olay arama hattı.
- Her bölüm `kontrol(...)` ile bir koşulu doğrular; koşul tutmazsa betik durur.

```
"""Ders 0032 — VLM ile video anlama.

Çalıştırma (depo kökünden, GPU kilidi ve bellek kapısıyla):
    python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe asama-7/kod/0032_video_vlm.py > asama-7/kod/cikti/0032_cikti.txt
Model: Qwen/Qwen2.5-VL-3B-Instruct, dil kısmı 4-bit NF4, görü kodlayıcı bf16. Tepe bellek 6 GB altında.
Video: asama-4/veri/opencv/vtest.avi (795 kare, 10 FPS, 768x576). Tohum sabit (32).
Çıktı: kod/cikti/0032_cikti.txt ve 0032_*.png. "--yalniz-cpu" bayrağı model yüklenmeden önce durur (1, 2, 4a).
"""
import math
import platform
import re
import sys
import time
import warnings
from pathlib import Path

import av
import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import bitsandbytes  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration  # noqa: E402
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor  # noqa: E402
from transformers.video_utils import VideoMetadata  # noqa: E402

warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error()

KOK = Path(__file__).resolve().parents[2]
VIDEO = KOK / "asama-4" / "veri" / "opencv" / "vtest.avi"
BABUN = KOK / "asama-4" / "veri" / "opencv" / "baboon.jpg"
CIKTI = Path(__file__).resolve().parent / "cikti"
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
TOHUM = 32
H, W = 252, 336          # 28'in katı: 9 x 12 birleşik token / ızgara
VIDEO_TOKEN_ID = 151656  # <|video_pad|>


def kontrol(ad, kosul, ayrinti=""):
    """Doğrulama satırı yazar; koşul tutmazsa betiği durdurur."""
    print(f"  [{'TAMAM' if kosul else 'HATA'}] {ad}{(' — ' + ayrinti) if ayrinti else ''}")
    if not kosul:
        sys.exit(1)


def baslik(metin):
    print(f"\n=== {metin} ===")


# ---------------------------------------------------------------------------
# 1. Kare çıkarma ve örnekleme
# ---------------------------------------------------------------------------
def pyav_oku(yol, boyut=(W, H)):
    """FFmpeg (PyAV) ile bütün kareleri çözer; küçültülmüş RGB kare ve zaman damgası döndürür."""
    kareler, zaman = [], []
    with av.open(str(yol)) as kap:
        akis = kap.streams.video[0]
        fps = float(akis.average_rate)
        for kare in kap.decode(akis):
            rgb = kare.to_ndarray(format="rgb24")
            kareler.append(cv2.resize(rgb, boyut, interpolation=cv2.INTER_AREA))
            zaman.append(float(kare.pts * akis.time_base))
    return np.stack(kareler), np.array(zaman), fps


def iki_okuyucu_karsilastir(yol):
    """PyAV ve OpenCV'yi aynı anda kare kare okur; kare sayısını ve piksel farkını döndürür."""
    kap = av.open(str(yol))
    cap = cv2.VideoCapture(str(yol))
    n, en_fark = 0, 0.0
    for kare in kap.decode(video=0):
        ok, bgr = cap.read()
        if not ok:
            break
        a = kare.to_ndarray(format="rgb24").astype(np.int16)
        b = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.int16)
        en_fark = max(en_fark, float(np.abs(a - b).mean()))
        n += 1
    kalan = 0
    while cap.read()[0]:
        kalan += 1
    fps_cv = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    kap.close()
    return n, kalan, en_fark, fps_cv


def duzgun_indeks(n, k):
    """Düzgün örnekleme: n kareyi k eşit parçaya böl, her parçanın orta karesini al."""
    return np.floor((np.arange(k) + 0.5) * n / k).astype(int)


def sabit_fps_indeks(n, f, fs):
    """Sabit FPS örnekleme: f FPS'lik videodan fs FPS ile kare al (ilk kare 0)."""
    adim = f / fs
    m = int(math.floor(n / adim))
    return np.floor(np.arange(m) * adim).astype(int)


def histogram(kare):
    hsv = cv2.cvtColor(kare, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256]).ravel()
    return h / h.sum()


def sahne_farki(kareler):
    """Ardışık kareler arasında histogram toplam değişim uzaklığı: d_t = 1/2 * sum |h_t - h_{t-1}|."""
    hs = [histogram(k) for k in kareler]
    return np.array([0.0] + [0.5 * np.abs(hs[t] - hs[t - 1]).sum() for t in range(1, len(hs))])


def montaj(kareler):
    """Bilinen kesme noktalı test videosu: vtest 0-99, babun görüntüsünde kayan kırpma 50 kare, vtest 400-499."""
    babun = cv2.cvtColor(cv2.imread(str(BABUN)), cv2.COLOR_BGR2RGB)
    orta = []
    for i in range(50):
        x = 20 + 2 * i
        orta.append(cv2.resize(babun[60:60 + 300, x:x + 400], (W, H), interpolation=cv2.INTER_AREA))
    return np.concatenate([kareler[0:100], np.stack(orta), kareler[400:500]]), [100, 150]


# ---------------------------------------------------------------------------
# 2. Token bütçesi
# ---------------------------------------------------------------------------
def video_token_sayisi(k, h, w, yama=14, birlestir=2, zaman=2):
    """Qwen2/2.5-VL: k kare, h x w (28'in katı) -> LLM'e giren video token sayısı (özel token'lar hariç)."""
    gt = math.ceil(k / zaman)
    return gt * (h // (yama * birlestir)) * (w // (yama * birlestir))


def butce_tablosu():
    print("  süre(s)  FPS  kare  çözünürlük  token/ızgara  video token  32K'ya sığar mı")
    for sure in (60, 600, 3600):
        for (h, w) in ((448, 448), (224, 224)):
            k = min(768, int(sure * 2))
            k -= k % 2
            n = video_token_sayisi(k, h, w)
            print(f"  {sure:7d}  {2:3d}  {k:4d}  {h}x{w}     {(h // 28) * (w // 28):5d}      {n:9d}   "
                  f"{'evet' if n <= 32768 else 'hayır'}")


# ---------------------------------------------------------------------------
# 4. Zaman kimlikleri
# ---------------------------------------------------------------------------
def qwen25_zaman_kimligi(gt, saniye_izgara, tps=2):
    """Qwen2.5-VL: ızgara j'nin zaman kimliği = floor(j * tps * saniye_izgara) (video başlangıcına göre)."""
    return np.floor(np.arange(gt) * tps * saniye_izgara + 1e-9).astype(int)


def qwen3_damga(indeksler, fps, birlestir=2):
    """Qwen3-VL metin damgası: her iki karelik grubun ilk ve son karesinin zaman ortalaması."""
    t = [i / fps for i in indeksler]
    return [(t[i] + t[i + birlestir - 1]) / 2 for i in range(0, len(t), birlestir)]


# ---------------------------------------------------------------------------
# 5-8. Model yardımcıları
# ---------------------------------------------------------------------------
def model_yukle():
    nic = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["visual", "lm_head"])
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, quantization_config=nic, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa")
    model.eval()
    islemci = AutoProcessor.from_pretrained(MODEL)
    return model, islemci


def girdi_kur(islemci, soru, video=None, fps=None, goruntu=None):
    """Sohbet şablonu + video ya da görüntü. Video önceden örneklenmiş karelerdir; fps örnekleme hızıdır."""
    icerik = []
    if video is not None:
        icerik.append({"type": "video"})
    if goruntu is not None:
        icerik.append({"type": "image"})
    icerik.append({"type": "text", "text": soru})
    metin = islemci.apply_chat_template([{"role": "user", "content": icerik}],
                                        add_generation_prompt=True, tokenize=False)
    ek = {}
    if video is not None:
        k = len(video)
        ek.update(videos=[np.ascontiguousarray(video)], do_sample_frames=False, cap_pixels_per_frame=False,
                  video_metadata=[VideoMetadata(total_num_frames=k, fps=fps, frames_indices=list(range(k)))])
    if goruntu is not None:
        ek["images"] = [goruntu]
    return islemci(text=[metin], return_tensors="pt", **ek).to("cuda:0")


@torch.no_grad()
def uret(model, islemci, girdi, n):
    cikti = model.generate(**girdi, max_new_tokens=n, do_sample=False)
    return islemci.batch_decode(cikti[:, girdi["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def harf(cevap):
    m = re.search(r"\b([ABCD])\b", cevap)
    return m.group(1) if m else (cevap[:1].upper() if cevap else "?")


def iou(a, b):
    ic = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    bir = (a[1] - a[0]) + (b[1] - b[0]) - ic
    return ic / bir if bir > 0 else 0.0


def aralik_ayikla(cevap):
    s = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", cevap)]
    return (min(s[0], s[1]), max(s[0], s[1])) if len(s) >= 2 else None


RENK = {"red": (230, 30, 30), "blue": (30, 60, 230), "green": (30, 200, 30), "yellow": (240, 220, 20)}


def kare_ciz(k, renk, x, y, a=44):
    cv2.rectangle(k, (x, y), (x + a, y + a), RENK[renk], -1)


def test_seti(kareler, rng):
    """32 klip (8 s, 80 kare, 10 FPS): 4 soru türü x 8. Her klip vtest'ten rastgele bir kesit + çizim."""
    klipler = []
    secenek = {
        "sira": "Which colored square appears first in the video? A) red B) blue C) green D) yellow",
        "yon": "In which direction does the yellow circle move? A) left to right B) right to left "
               "C) top to bottom D) bottom to top",
        "sayi": "How many separate times does a green square appear in the video? A) 1 B) 2 C) 3 D) 4",
        "statik": "What color is the rectangle in the top-left corner? A) red B) green C) blue D) yellow",
    }
    for tur in ("sira", "yon", "sayi", "statik"):
        for i in range(8):
            bas = int(rng.integers(0, len(kareler) - 80))
            v = kareler[bas:bas + 80].copy()
            if tur == "sira":
                ilk = "red" if i % 2 == 0 else "blue"
                ikinci = "blue" if ilk == "red" else "red"
                t1 = int(rng.integers(5, 30))      # 0,5-3,0 s
                t2 = int(rng.integers(45, 65))     # 4,5-6,5 s
                for (t, r) in ((t1, ilk), (t2, ikinci)):
                    x, y = int(rng.integers(20, W - 70)), int(rng.integers(20, H - 70))
                    for j in range(t, t + 10):
                        kare_ciz(v[j], r, x, y)
                cevap = "A" if ilk == "red" else "B"
            elif tur == "yon":
                sag = i % 2 == 0
                y = int(rng.integers(40, H - 40))
                for j in range(80):
                    x = 30 + int((W - 60) * j / 79)
                    cv2.circle(v[j], (x if sag else W - x, y), 20, RENK["yellow"], -1)
                cevap = "A" if sag else "B"
            elif tur == "sayi":
                n = [1, 2, 3][i % 3]
                baslar = {1: [30], 2: [10, 50], 3: [5, 35, 65]}[n]
                for t in baslar:
                    t = t + int(rng.integers(0, 4))
                    x, y = int(rng.integers(20, W - 70)), int(rng.integers(20, H - 70))
                    for j in range(t, min(80, t + 8)):
                        kare_ciz(v[j], "green", x, y)
                cevap = "ABC"[n - 1]
            else:
                r = ["red", "green", "blue", "yellow"][i % 4]
                for j in range(80):
                    cv2.rectangle(v[j], (8, 8), (88, 68), RENK[r], -1)
                cevap = "ABCD"[i % 4]
            klipler.append({"tur": tur, "video": v, "soru": secenek[tur] + "\nAnswer with the option letter only.",
                            "cevap": cevap})
    return klipler


def olay_klibi(kareler, rng):
    """16 s (160 kare) klip; kırmızı kare [s, e] aralığında görünür (0,5 s adımlı)."""
    bas = int(rng.integers(0, len(kareler) - 160))
    v = kareler[bas:bas + 160].copy()
    s = 0.5 * int(rng.integers(2, 20))          # 1,0-9,5 s
    e = s + 0.5 * int(rng.integers(4, 11))      # 2-5 s sürer
    x, y = int(rng.integers(20, W - 70)), int(rng.integers(20, H - 70))
    for j in range(int(round(s * 10)), int(round(e * 10))):
        kare_ciz(v[j], "red", x, y)
    return v, (s, e)


ZAMAN_SORUSU = ("Locate the time interval in which the red square is visible. "
                "Answer with two numbers in seconds, start and end, e.g. '2.0 - 5.5'.")


@torch.no_grad()
def prefill_olc(model, girdi, tekrar=3):
    """Görü kodlayıcı + dil modeli ön doldurma süresi (ms, medyan) ve tepe bellek artışı (GB)."""
    sureler = []
    taban = torch.cuda.memory_allocated()
    tepe_guncelle()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(tekrar):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(**girdi, logits_to_keep=1, use_cache=True)
        torch.cuda.synchronize()
        sureler.append(1000 * (time.perf_counter() - t0))
    tepe = (torch.cuda.max_memory_allocated() - taban) / 1e9
    tepe_guncelle()
    return float(np.median(sureler)), tepe


TEPE = {"ayrilan": 0}


def tepe_guncelle():
    """Süreç boyunca PyTorch'un ayırdığı (reserved) en büyük belleği tutar; ölçüm sıfırlamalarından etkilenmez."""
    TEPE["ayrilan"] = max(TEPE["ayrilan"], torch.cuda.max_memory_reserved())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(TOHUM)
    rng = np.random.default_rng(TOHUM)
    CIKTI.mkdir(exist_ok=True)
    print(f"Python {platform.python_version()} | torch {torch.__version__} | transformers {transformers.__version__} | "
          f"bitsandbytes {bitsandbytes.__version__} | av {av.__version__} | OpenCV {cv2.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    t_bas = time.time()

    # ------------------------------------------------------------------ 1
    baslik("1. Kare çıkarma: FFmpeg (PyAV) ve OpenCV")
    n_av, kalan_cv, fark, fps_cv = iki_okuyucu_karsilastir(VIDEO)
    print(f"  PyAV kare: {n_av}, OpenCV fazladan kare: {kalan_cv}, en büyük ortalama piksel farkı: {fark:.3f}")
    kontrol("iki okuyucu aynı sayıda kare verir", kalan_cv == 0 and n_av == 795, f"{n_av} kare")
    kontrol("iki okuyucunun kareleri aynı (ortalama mutlak fark < 1 gri düzey)", fark < 1.0, f"{fark:.3f}")
    kareler, zaman, fps = pyav_oku(VIDEO)
    print(f"  FPS = {fps}, süre = {len(kareler) / fps:.1f} s, küçültülmüş kare {kareler.shape}")
    kontrol("zaman damgası t_i = i / f", np.allclose(zaman, np.arange(len(zaman)) / fps), f"t_1 = {zaman[1]:.3f} s")

    baslik("1b. Örnekleme: düzgün, sabit FPS, sahne değişimi")
    i8 = duzgun_indeks(len(kareler), 8)
    print(f"  düzgün k=8 indeks: {i8.tolist()}")
    print(f"  zaman (s):         {[round(x, 1) for x in (i8 / fps).tolist()]}")
    kontrol("düzgün indeks elle örnekle aynı", i8.tolist() == [49, 149, 248, 347, 447, 546, 645, 745])
    i2 = sabit_fps_indeks(len(kareler), fps, 2)
    cift = len(i2) - len(i2) % 2
    isl = AutoProcessor.from_pretrained(MODEL)
    hf_ind = isl.video_processor.sample_frames(metadata=VideoMetadata(total_num_frames=795, fps=10.0), fps=2)
    print(f"  sabit 2 FPS: {len(i2)} kare (ilk {i2[:4].tolist()}, son {i2[-1]}), çift sayıya kırpılmış {cift}")
    print(f"  transformers sample_frames(fps=2): {len(hf_ind)} kare, son indeks {int(hf_ind[-1])}")
    kontrol("sabit FPS kare sayısı = floor(N * fs / f), çifte kırpılınca işlemciyle aynı",
            len(i2) == 159 and cift == len(hf_ind) == 158)

    mt, kesme = montaj(kareler)
    d = sahne_farki(mt)
    esik = 0.4
    bulunan = [int(t) for t in np.where(d > esik)[0]]
    ic = np.delete(d, kesme + [0])
    print(f"  montaj: {len(mt)} kare, gerçek kesme {kesme}, bulunan {bulunan}")
    print(f"  sahne içi en büyük d = {ic.max():.3f}, kesmelerde d = {[round(float(d[t]), 3) for t in kesme]}, eşik {esik}")
    kontrol("sahne değişimi kesmeleri tam bulur", bulunan == kesme)
    anahtar = [0] + bulunan
    print(f"  sahne başına anahtar kare: {anahtar} -> 3 sahne, 3 kare (düzgün k=3 olsaydı: "
          f"{duzgun_indeks(len(mt), 3).tolist()})")
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(d, lw=1.2, color="#1f77b4")
    ax.axhline(esik, color="#d62728", ls="--", lw=1, label=f"eşik {esik}")
    for t in kesme:
        ax.axvline(t, color="#7f7f7f", ls=":", lw=1)
    ax.set_xlabel("kare indeksi (10 FPS)")
    ax.set_ylabel("histogram farkı d_t")
    ax.set_title("Sahne değişimi: ardışık kare HSV histogram farkı")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0032_sahne_degisimi.png", dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------------ 2
    baslik("2. Token bütçesi hesaplayıcı")
    for (k, h, w) in ((2, 252, 336), (8, 252, 336), (9, 252, 336), (16, 448, 448), (32, 224, 224), (6, 476, 840)):
        v = rng.integers(0, 255, (k, h, w, 3), dtype=np.uint8)
        metin = isl.apply_chat_template([{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "?"}]}],
                                        add_generation_prompt=True, tokenize=False)
        o = isl(text=[metin], videos=[v], do_sample_frames=False, cap_pixels_per_frame=False, return_tensors="pt",
                video_metadata=[VideoMetadata(total_num_frames=k, fps=2.0, frames_indices=list(range(k)))])
        gercek = int((o["input_ids"] == VIDEO_TOKEN_ID).sum())
        formul = video_token_sayisi(k, h, w)
        print(f"  k={k:2d} {h}x{w}: ızgara {o['video_grid_thw'][0].tolist()}, formül {formul}, işlemci {gercek}")
        kontrol(f"k={k} {h}x{w} formül = işlemci", formul == gercek)
    butce_tablosu()
    piksel = 24576 * 2 // 768 * 28 * 28
    print(f"  768 kare ve 24576 token: ızgara başına {24576 * 2 // 768} token -> en çok {piksel} piksel "
          f"= {int(math.isqrt(piksel))}^2")
    kontrol("768 kare / 24576 token sınırı 224x224 kareye denk", piksel == 224 * 224)
    kv_token = 2 * 36 * 2 * 128 * 2
    print(f"  KV önbellek (36 katman, 2 KV başlığı, d_h=128, bf16): {kv_token} bayt/token; "
          f"24576 token -> {24576 * kv_token / 2**30:.3f} GiB")

    # ------------------------------------------------------------------ 4 (CPU kısmı)
    baslik("4a. Qwen3-VL metin zaman damgası")
    ind = sabit_fps_indeks(80, 10, 2)
    bizim = qwen3_damga(ind.tolist(), 10.0)
    onlarin = Qwen3VLProcessor._calculate_timestamps(None, ind.tolist(), 10.0, 2)
    print(f"  8 s klip, 2 FPS, indeks {ind.tolist()}")
    print("  " + "".join(f"<{t:.1f} seconds>" for t in bizim[:4]) + " ...")
    kontrol("damga formülü transformers ile aynı", np.allclose(bizim, onlarin))
    for damga in ("<0.2 seconds>", "<12.5 seconds>", "<1234.5 seconds>"):
        print(f"  {damga!r}: {len(isl.tokenizer(damga)['input_ids'])} metin token'ı")

    if "--yalniz-cpu" in sys.argv:
        return
    # ------------------------------------------------------------------ model
    baslik("Model yükleme")
    model, isl = model_yukle()
    print(f"  ağırlık belleği: {torch.cuda.memory_allocated() / 1e9:.2f} GB "
          f"(dil modeli 4-bit NF4, görü kodlayıcı bf16)")
    cfg = model.config
    kv_cfg = 2 * cfg.text_config.num_hidden_layers * cfg.text_config.num_key_value_heads * \
        (cfg.text_config.hidden_size // cfg.text_config.num_attention_heads) * 2
    kontrol("KV bayt/token yapılandırmadan aynı", kv_cfg == kv_token, f"{kv_cfg}")
    tc = cfg.text_config
    dh = tc.hidden_size // tc.num_attention_heads
    katman = 2 * tc.hidden_size ** 2 + 2 * tc.hidden_size * tc.num_key_value_heads * dh + 3 * tc.hidden_size * tc.intermediate_size
    n_dil = tc.num_hidden_layers * katman
    n_gorsel = sum(p_.numel() for p_ in model.model.visual.parameters())
    print(f"  dil modeli: M={tc.num_hidden_layers}, d={tc.hidden_size}, d_ff={tc.intermediate_size}, "
          f"gömme dışı matris parametresi N = {n_dil / 1e9:.3f} milyar; görü kodlayıcı {n_gorsel / 1e6:.1f} milyon")
    print(f"  2NT = 2MdT^2 eşitliği: T = N / (M d) = {n_dil / (tc.num_hidden_layers * tc.hidden_size):.0f} token")
    tps = cfg.vision_config.tokens_per_second
    print(f"  tokens_per_second = {tps}, temporal_patch_size = {cfg.vision_config.temporal_patch_size}")

    # ------------------------------------------------------------------ 3
    baslik("3a. Zamansal 3B yama: görüntü = iki özdeş kare")
    Wp = model.model.visual.patch_embed.proj.weight.detach().float().cpu()   # (1280, 3, 2, 14, 14)
    print(f"  patch_embed çekirdeği: {tuple(Wp.shape)}")
    o = isl(text=[isl.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "?"}]}],
                                          add_generation_prompt=True, tokenize=False)],
            images=[kareler[100]], return_tensors="pt")
    pv = o["pixel_values"].float().reshape(-1, 3, 2, 14, 14)
    kontrol("işlemci görüntüyü iki özdeş kareye çoğaltır", float((pv[:, :, 0] - pv[:, :, 1]).abs().max()) == 0.0)
    uc_b = pv.reshape(len(pv), -1) @ Wp.reshape(1280, -1).T
    iki_b = pv[:, :, 0].reshape(len(pv), -1) @ (Wp[:, :, 0] + Wp[:, :, 1]).reshape(1280, -1).T
    gor = (uc_b - iki_b).abs().max() / uc_b.abs().max()
    oran = float((Wp[:, :, 0] - Wp[:, :, 1]).norm() / (Wp[:, :, 0] + Wp[:, :, 1]).norm())
    print(f"  3B çarpım ile (W0+W1) 2B çarpım arasındaki göreli fark: {gor:.2e}")
    print(f"  ||W0 - W1|| / ||W0 + W1|| = {oran:.3f} (iki zaman dilimi farklı ağırlık taşır)")
    kontrol("3B yama, özdeş karelerde (W0+W1) ile 2B yamaya eşit", gor < 1e-5)

    baslik("3b. Havuzlama ve token birleştirme (gerçek görsel token'lar)")

    @torch.no_grad()
    def ozellik(video, fs):
        g = girdi_kur(isl, "?", video=video, fps=fs)
        z = model.model.get_video_features(g["pixel_values_videos"], g["video_grid_thw"]).pooler_output[0]
        t, gh, gw = g["video_grid_thw"][0].tolist()
        return z.float().reshape(t, gh // 2, gw // 2, -1)

    sahneler = {"vtest (sabit kamera)": kareler[sabit_fps_indeks(160, 10, 2)],
                "montaj (iki kesme)": mt[sabit_fps_indeks(len(mt), 10, 2)][:32]}
    for ad, v in sahneler.items():
        z = ozellik(v, 2.0)
        t, gh, gw, dd = z.shape
        hav = F.avg_pool2d(z.permute(0, 3, 1, 2), 2, ceil_mode=True)
        cos = F.cosine_similarity(z[1:], z[:-1], dim=-1)          # (t-1, gh, gw)
        esik_c = 0.9
        tut = t * gh * gw - int((cos > esik_c).sum())
        print(f"  {ad}: {t} ızgara x {gh}x{gw} = {t * gh * gw} token; 2x2 havuz -> "
              f"{t * hav.shape[2] * hav.shape[3]} token")
        print(f"     komşu ızgara kosinüs benzerliği: medyan {cos.median():.3f}, %10 {cos.quantile(0.1):.3f}; "
              f"birleştirme (cos > {esik_c}) sonrası {tut} token ({100 * tut / (t * gh * gw):.0f}%)")
        if ad.startswith("vtest"):
            kontrol("2x2 havuz token sayısı t * ceil(9/2) * ceil(12/2)", t * hav.shape[2] * hav.shape[3] == t * 5 * 6)

    # ------------------------------------------------------------------ 4
    baslik("4b. M-RoPE zaman kimliği mutlak zamana hizalı (Qwen2.5-VL)")
    for fs in (1, 2, 4):
        ind = sabit_fps_indeks(80, 10, fs)
        g = girdi_kur(isl, "?", video=kareler[ind], fps=float(fs))
        pos, _ = model.model.get_rope_index(g["input_ids"], g["mm_token_type_ids"],
                                            video_grid_thw=g["video_grid_thw"],
                                            second_per_grid_ts=g["second_per_grid_ts"])
        maske = g["input_ids"][0] == VIDEO_TOKEN_ID
        zt = pos[0, 0, maske].cpu().numpy()
        bas0 = int(zt.min())
        izgara = zt.reshape(int(g["video_grid_thw"][0, 0]), -1)[:, 0] - bas0
        bizim = qwen25_zaman_kimligi(len(izgara), 2.0 / fs, tps)
        sure = izgara / tps
        print(f"  {fs} FPS: {len(ind)} kare, {len(izgara)} ızgara, saniye/ızgara {float(g['second_per_grid_ts'][0]):.1f}, "
              f"zaman kimliği {izgara.tolist()[:6]}{' ...' if len(izgara) > 6 else ''} -> saniye {sure.tolist()[:6]}")
        kontrol(f"{fs} FPS: kimlik = floor(j * tps * 2 / fps) ve kimlik / tps = ızgaranın ilk karesinin zamanı",
                izgara.tolist() == bizim.tolist() and np.allclose(sure, ind[::2] / 10.0))
        son = int(np.where(maske.cpu().numpy())[0].max())
        print(f"     video token'larının en büyük zaman kimliği {int(zt.max())}; vision_end sonrası ilk metin "
              f"konumu {pos[:, 0, son + 2].tolist()}")
    ind = sabit_fps_indeks(80, 10, 2)
    metin = isl.apply_chat_template([{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "?"}]}],
                                    add_generation_prompt=True, tokenize=False)
    o = isl(text=[metin], videos=[kareler[ind]], do_sample_frames=False, cap_pixels_per_frame=False,
            return_tensors="pt")
    yanlis = qwen25_zaman_kimligi(int(o["video_grid_thw"][0, 0]), float(o["second_per_grid_ts"][0]), tps)
    print(f"  metadata verilmezse: saniye/ızgara {float(o['second_per_grid_ts'][0]):.4f} "
          f"(işlemci 24 FPS varsayar), zaman kimliği {yanlis.tolist()}")

    # ------------------------------------------------------------------ 5
    baslik("5. Kısa video soru-cevap: kör, tek kare, k kare")
    klipler = test_seti(kareler, rng)
    kayit = {}
    ayarlar = ["kör", "tek kare"] + [f"k={k}" for k in (2, 4, 8, 16, 32)]
    for ayar in ayarlar:
        dogru = {"sira": 0, "yon": 0, "sayi": 0, "statik": 0}
        cevaplar = []
        for kl in klipler:
            if ayar == "kör":
                g = girdi_kur(isl, kl["soru"])
            elif ayar == "tek kare":
                g = girdi_kur(isl, kl["soru"], goruntu=kl["video"][40])
            else:
                k = int(ayar[2:])
                g = girdi_kur(isl, kl["soru"], video=kl["video"][duzgun_indeks(80, k)], fps=k / 8.0)
            c = harf(uret(model, isl, g, 4))
            cevaplar.append(c)
            dogru[kl["tur"]] += int(c == kl["cevap"])
        kayit[ayar] = dogru
        toplam = sum(dogru.values())
        dag = {h: cevaplar.count(h) for h in "ABCD"}
        print(f"  {ayar:8s}: sıra {dogru['sira']}/8, yön {dogru['yon']}/8, sayı {dogru['sayi']}/8, "
              f"statik {dogru['statik']}/8 | toplam {toplam}/32 = {toplam / 32:.3f} | cevap dağılımı {dag}")
    kor = sum(kayit["kör"].values()) / 32
    zamanli = {t: kayit["k=16"][t] / 8 for t in kayit["k=16"]}
    tek = {t: kayit["tek kare"][t] / 8 for t in kayit["tek kare"]}
    print(f"  zaman payı (k=16 - tek kare): " +
          ", ".join(f"{t} {zamanli[t] - tek[t]:+.3f}" for t in zamanli))
    anahtar = [kl["cevap"] for kl in klipler]
    sabit = max(anahtar.count(h) for h in "ABCD") / 32   # her soruya aynı harfi veren en iyi sabit cevap
    print(f"  en iyi sabit cevap oranı (harf önsel dağılımı) = {sabit:.3f}")
    kontrol("kör taban çizgisi sabit-cevap önselinin +0,05 payı içinde", kor <= sabit + 0.05, f"{kor:.3f}")
    kontrol("statik soru tek kareyle çözülür (>= 7/8)", kayit["tek kare"]["statik"] >= 7)
    kontrol("zaman soruları (sıra + yön) tek karede şans düzeyinde kalır (<= 10/16)",
            kayit["tek kare"]["sira"] + kayit["tek kare"]["yon"] <= 10)
    kontrol("k=16'da sıra + yön doğruluğu tek kareden en az 4 soru yüksek",
            kayit["k=16"]["sira"] + kayit["k=16"]["yon"] >= kayit["tek kare"]["sira"] + kayit["tek kare"]["yon"] + 4)

    # ------------------------------------------------------------------ 6
    baslik("6. Zaman aralığı yerelleştirme (temporal grounding)")
    olaylar = [olay_klibi(kareler, rng) for _ in range(8)]
    miou = {}
    n_ayrisan = 0
    for fs in (1, 2, 4):
        ious = []
        for v, (s, e) in olaylar:
            ind = sabit_fps_indeks(160, 10, fs)
            g = girdi_kur(isl, ZAMAN_SORUSU, video=v[ind], fps=float(fs))
            cevap = uret(model, isl, g, 24)
            tah = aralik_ayikla(cevap)
            if fs == 2:
                n_ayrisan += int(tah is not None)
            ious.append(iou(tah, (s, e)) if tah else 0.0)
            if fs == 2:
                print(f"    gerçek [{s:.1f}, {e:.1f}] s | cevap: {cevap!r} | IoU {ious[-1]:.3f}")
        miou[fs] = float(np.mean(ious))
        print(f"  {fs} FPS ({len(sabit_fps_indeks(160, 10, fs))} kare): mIoU = {miou[fs]:.3f}, "
              f"IoU >= 0.5 oranı {np.mean(np.array(ious) >= 0.5):.3f}")
    # Taban çizgileri: modelsiz sabit tahminler (bütün klip; klibin ortasında 3 s)
    tum = float(np.mean([iou((0.0, 16.0), se) for _, se in olaylar]))
    orta = float(np.mean([iou((6.5, 9.5), se) for _, se in olaylar]))
    print(f"  taban çizgisi: bütün klip [0, 16] mIoU = {tum:.3f}; ortada 3 s [6,5, 9,5] mIoU = {orta:.3f}")
    kontrol("zaman aralığı cevapları ayrıştırılabilir (en az 6/8 klip, 2 FPS)", n_ayrisan >= 6, f"{n_ayrisan}/8")

    # ------------------------------------------------------------------ 7
    baslik("7. Ön doldurma (prefill) gecikmesi ve bellek, kare sayısına göre")
    olcum = []
    for k in (2, 4, 8, 16, 32, 64, 128):
        ind = duzgun_indeks(len(kareler), k)
        g = girdi_kur(isl, "Describe the video.", video=kareler[ind], fps=k / 79.5)
        n_tok = int(g["input_ids"].shape[1])
        ms, tepe = prefill_olc(model, g)
        kv = n_tok * kv_token / 1e9
        olcum.append((k, n_tok, ms, tepe, kv))
        print(f"  k={k:3d}: dizi {n_tok:5d} token, prefill {ms:7.1f} ms, tepe bellek artışı {tepe:.3f} GB, "
              f"KV önbellek (formül) {kv:.3f} GB")
    tok = np.array([o_[1] for o_ in olcum], float)
    ms_ = np.array([o_[2] for o_ in olcum])
    egim = np.polyfit(tok[3:], ms_[3:], 1)[0]
    print(f"  k >= 16 doğrusal uyum: token başına {egim:.3f} ms")
    kontrol("prefill süresi kare sayısıyla artar", all(ms_[i] < ms_[i + 1] for i in range(2, len(ms_) - 1)))
    tepe_guncelle()
    kontrol("tepe ayrılan bellek 6 GB altında", TEPE["ayrilan"] / 1e9 < 6.0, f"{TEPE['ayrilan'] / 1e9:.2f} GB")

    # ------------------------------------------------------------------ 8
    baslik("8. Gözetim videosunda olay arama hattı")
    uzun = kareler.copy()
    olay = (52.0, 57.0)
    for j in range(520, 570):
        kare_ciz(uzun[j], "red", 250, 170)
    pencere = 100   # 10 s
    adaylar, satirlar = [], []
    t0 = time.perf_counter()
    for bas in range(0, len(uzun), pencere):
        parca = uzun[bas:bas + pencere]
        ind = sabit_fps_indeks(len(parca), 10, 1)
        ind = ind[:len(ind) - len(ind) % 2]
        g = girdi_kur(isl, "Is there a red square anywhere in this video? Answer yes or no.",
                      video=parca[ind], fps=1.0)
        c = uret(model, isl, g, 3).lower()
        evet = c.startswith("yes")
        satirlar.append((bas / 10, (bas + len(parca)) / 10, evet))
        print(f"  pencere [{bas / 10:5.1f}, {(bas + len(parca)) / 10:5.1f}] s: {len(ind)} kare -> {c!r}")
        if evet:
            adaylar.append(bas)
    tahminler, dogrudan = [], []
    for bas in adaylar:
        parca = uzun[bas:bas + pencere]
        # (a) modelin doğrudan zaman aralığı cevabı (Bölüm 6'daki gibi)
        ind = sabit_fps_indeks(len(parca), 10, 2)
        g = girdi_kur(isl, ZAMAN_SORUSU, video=parca[ind], fps=2.0)
        c = uret(model, isl, g, 24)
        tah = aralik_ayikla(c)
        if tah:
            dogrudan.append((bas / 10 + tah[0], bas / 10 + tah[1]))
        print(f"  aday [{bas / 10:.1f} s]: doğrudan cevap {c!r} -> küresel {dogrudan[-1] if tah else None}")
        # (b) kare düzeyinde sorgu: her 0,5 s'lik kareye "kırmızı kare var mı?" (geri getirme + kare seçimi)
        evet_t = []
        for j in ind:
            g = girdi_kur(isl, "Is there a red square in this image? Answer yes or no.", goruntu=parca[j])
            if uret(model, isl, g, 3).lower().startswith("yes"):
                evet_t.append(bas / 10 + j / 10)
        if evet_t:
            tahminler.append((min(evet_t), max(evet_t) + 0.5))
        print(f"  aday [{bas / 10:.1f} s]: kare sorgusu: {len(evet_t)}/{len(ind)} kare evet -> aralık "
              f"{tahminler[-1] if evet_t else None}")
    t_hat = time.perf_counter() - t0
    en_iyi = max((iou(t, olay) for t in tahminler), default=0.0)
    iou_dog = max((iou(t, olay) for t in dogrudan), default=0.0)
    print(f"  hat: {len(satirlar)} pencere + {len(adaylar)} aday x kare sorgusu, {t_hat:.1f} s, en iyi IoU {en_iyi:.3f} "
          f"(doğrudan aralık cevabıyla IoU {iou_dog:.3f})")
    t0 = time.perf_counter()
    ind = sabit_fps_indeks(len(uzun), 10, 1)
    ind = ind[:len(ind) - len(ind) % 2]
    g = girdi_kur(isl, ZAMAN_SORUSU, video=uzun[ind], fps=1.0)
    c = uret(model, isl, g, 24)
    tek_tah = aralik_ayikla(c)
    t_tek = time.perf_counter() - t0
    print(f"  tek geçiş: {len(ind)} kare, {int(g['input_ids'].shape[1])} token, cevap {c!r}, "
          f"IoU {iou(tek_tah, olay) if tek_tah else 0.0:.3f}, {t_tek:.1f} s")
    kontrol("olay penceresi [50, 60] s adaylar arasında", 500 in adaylar)
    kontrol("pencere + kare sorgusu hattının IoU'su >= 0.6", en_iyi >= 0.6, f"{en_iyi:.3f}")

    # ------------------------------------------------------------------ şekiller
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ks = [2, 4, 8, 16, 32]
    renkler = {"sira": "#1f77b4", "yon": "#ff7f0e", "sayi": "#2ca02c", "statik": "#9467bd"}
    adlar = {"sira": "sıra", "yon": "yön", "sayi": "sayma", "statik": "statik"}
    for t, r in renkler.items():
        ax[0].plot(ks, [kayit[f"k={k}"][t] / 8 for k in ks], "o-", color=r, label=adlar[t])
        ax[0].scatter([1], [kayit["tek kare"][t] / 8], color=r, marker="s")
    ax[0].axhline(kor, color="#7f7f7f", ls="--", lw=1, label="kör (toplam)")
    ax[0].axhline(0.25, color="#bbbbbb", ls=":", lw=1, label="şans (4 seçenek)")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks([1] + ks)
    ax[0].set_xticklabels(["tek\nkare"] + [str(k) for k in ks])
    ax[0].set_xlabel("kare sayısı k (8 s klip)")
    ax[0].set_ylabel("doğruluk (8 soru)")
    ax[0].set_ylim(-0.05, 1.05)
    ax[0].legend(fontsize=8, loc="lower right")
    ax[0].set_title("Soru türüne göre doğruluk")
    ax[1].plot(tok, ms_, "o-", color="#1f77b4", label="prefill süresi (ms)")
    ax[1].set_xlabel("dizi uzunluğu (token)")
    ax[1].set_ylabel("ms")
    ax2 = ax[1].twinx()
    ax2.plot(tok, [o_[3] for o_ in olcum], "s--", color="#d62728", label="tepe bellek artışı (GB)")
    ax2.set_ylabel("GB")
    for o_ in olcum:
        ax[1].annotate(f"k={o_[0]}", (o_[1], o_[2]), fontsize=7, xytext=(3, -10), textcoords="offset points")
    ax[1].set_title("Prefill gecikmesi ve bellek")
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(CIKTI / "0032_dogruluk_gecikme.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 2.6))
    for (a, b, evet) in satirlar:
        ax.barh(1, b - a, left=a, color="#2ca02c" if evet else "#dddddd", edgecolor="white")
    ax.barh(0.4, olay[1] - olay[0], left=olay[0], height=0.3, color="#d62728", label="gerçek olay")
    for t in tahminler:
        ax.barh(0, t[1] - t[0], left=t[0], height=0.3, color="#1f77b4", label="hat tahmini")
    if tek_tah:
        ax.barh(-0.4, tek_tah[1] - tek_tah[0], left=tek_tah[0], height=0.3, color="#ff7f0e", label="tek geçiş tahmini")
    ax.set_yticks([1, 0.4, 0, -0.4])
    ax.set_yticklabels(["pencere evet/hayır", "gerçek", "hat", "tek geçiş"])
    ax.set_xlabel("zaman (s)")
    ax.set_xlim(0, 80)
    ax.set_title("Olay arama: 10 s pencere taraması (yeşil = evet) ve yerelleştirme")
    fig.tight_layout()
    fig.savefig(CIKTI / "0032_olay_arama.png", dpi=120)
    plt.close(fig)

    tepe_guncelle()
    print(f"\nToplam süre: {time.time() - t_bas:.0f} s; tepe ayrılan GPU belleği {TEPE['ayrilan'] / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
```

Çıktı (`kod/cikti/0032_cikti.txt`, gerçek çalıştırma):

```
Python 3.12.10 | torch 2.15.0+cu132 | transformers 5.23.0 | bitsandbytes 0.50.2 | av 19.0.2 | OpenCV 5.1.0
GPU: NVIDIA GeForce RTX 5070 Ti

=== 1. Kare çıkarma: FFmpeg (PyAV) ve OpenCV ===
  PyAV kare: 795, OpenCV fazladan kare: 0, en büyük ortalama piksel farkı: 0.000
  [TAMAM] iki okuyucu aynı sayıda kare verir — 795 kare
  [TAMAM] iki okuyucunun kareleri aynı (ortalama mutlak fark < 1 gri düzey) — 0.000
  FPS = 10.0, süre = 79.5 s, küçültülmüş kare (795, 252, 336, 3)
  [TAMAM] zaman damgası t_i = i / f — t_1 = 0.100 s

=== 1b. Örnekleme: düzgün, sabit FPS, sahne değişimi ===
  düzgün k=8 indeks: [49, 149, 248, 347, 447, 546, 645, 745]
  zaman (s):         [4.9, 14.9, 24.8, 34.7, 44.7, 54.6, 64.5, 74.5]
  [TAMAM] düzgün indeks elle örnekle aynı
  sabit 2 FPS: 159 kare (ilk [0, 5, 10, 15], son 790), çift sayıya kırpılmış 158
  transformers sample_frames(fps=2): 158 kare, son indeks 789
  [TAMAM] sabit FPS kare sayısı = floor(N * fs / f), çifte kırpılınca işlemciyle aynı
  montaj: 250 kare, gerçek kesme [100, 150], bulunan [100, 150]
  sahne içi en büyük d = 0.048, kesmelerde d = [0.822, 0.866], eşik 0.4
  [TAMAM] sahne değişimi kesmeleri tam bulur
  sahne başına anahtar kare: [0, 100, 150] -> 3 sahne, 3 kare (düzgün k=3 olsaydı: [41, 125, 208])

=== 2. Token bütçesi hesaplayıcı ===
  k= 2 252x336: ızgara [1, 18, 24], formül 108, işlemci 108
  [TAMAM] k=2 252x336 formül = işlemci
  k= 8 252x336: ızgara [4, 18, 24], formül 432, işlemci 432
  [TAMAM] k=8 252x336 formül = işlemci
  k= 9 252x336: ızgara [5, 18, 24], formül 540, işlemci 540
  [TAMAM] k=9 252x336 formül = işlemci
  k=16 448x448: ızgara [8, 32, 32], formül 2048, işlemci 2048
  [TAMAM] k=16 448x448 formül = işlemci
  k=32 224x224: ızgara [16, 16, 16], formül 1024, işlemci 1024
  [TAMAM] k=32 224x224 formül = işlemci
  k= 6 476x840: ızgara [3, 34, 60], formül 1530, işlemci 1530
  [TAMAM] k=6 476x840 formül = işlemci
  süre(s)  FPS  kare  çözünürlük  token/ızgara  video token  32K'ya sığar mı
       60    2   120  448x448       256          15360   evet
       60    2   120  224x224        64           3840   evet
      600    2   768  448x448       256          98304   hayır
      600    2   768  224x224        64          24576   evet
     3600    2   768  448x448       256          98304   hayır
     3600    2   768  224x224        64          24576   evet
  768 kare ve 24576 token: ızgara başına 64 token -> en çok 50176 piksel = 224^2
  [TAMAM] 768 kare / 24576 token sınırı 224x224 kareye denk
  KV önbellek (36 katman, 2 KV başlığı, d_h=128, bf16): 36864 bayt/token; 24576 token -> 0.844 GiB

=== 4a. Qwen3-VL metin zaman damgası ===
  8 s klip, 2 FPS, indeks [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75]
  <0.2 seconds><1.2 seconds><2.2 seconds><3.2 seconds> ...
  [TAMAM] damga formülü transformers ile aynı
  '<0.2 seconds>': 6 metin token'ı
  '<12.5 seconds>': 7 metin token'ı
  '<1234.5 seconds>': 9 metin token'ı

=== Model yükleme ===
  ağırlık belleği: 2.42 GB (dil modeli 4-bit NF4, görü kodlayıcı bf16)
  [TAMAM] KV bayt/token yapılandırmadan aynı — 36864
  dil modeli: M=36, d=2048, d_ff=11008, gömme dışı matris parametresi N = 2.775 milyar; görü kodlayıcı 335.4 milyon
  2NT = 2MdT^2 eşitliği: T = N / (M d) = 37632 token
  tokens_per_second = 2, temporal_patch_size = 2

=== 3a. Zamansal 3B yama: görüntü = iki özdeş kare ===
  patch_embed çekirdeği: (1280, 3, 2, 14, 14)
  [TAMAM] işlemci görüntüyü iki özdeş kareye çoğaltır
  3B çarpım ile (W0+W1) 2B çarpım arasındaki göreli fark: 5.48e-07
  ||W0 - W1|| / ||W0 + W1|| = 0.026 (iki zaman dilimi farklı ağırlık taşır)
  [TAMAM] 3B yama, özdeş karelerde (W0+W1) ile 2B yamaya eşit

=== 3b. Havuzlama ve token birleştirme (gerçek görsel token'lar) ===
  vtest (sabit kamera): 16 ızgara x 9x12 = 1728 token; 2x2 havuz -> 480 token
     komşu ızgara kosinüs benzerliği: medyan 0.980, %10 0.686; birleştirme (cos > 0.9) sonrası 515 token (30%)
  [TAMAM] 2x2 havuz token sayısı t * ceil(9/2) * ceil(12/2)
  montaj (iki kesme): 16 ızgara x 9x12 = 1728 token; 2x2 havuz -> 480 token
     komşu ızgara kosinüs benzerliği: medyan 0.873, %10 0.243; birleştirme (cos > 0.9) sonrası 965 token (56%)

=== 4b. M-RoPE zaman kimliği mutlak zamana hizalı (Qwen2.5-VL) ===
  1 FPS: 8 kare, 4 ızgara, saniye/ızgara 2.0, zaman kimliği [0, 4, 8, 12] -> saniye [0.0, 2.0, 4.0, 6.0]
  [TAMAM] 1 FPS: kimlik = floor(j * tps * 2 / fps) ve kimlik / tps = ızgaranın ilk karesinin zamanı
     video token'larının en büyük zaman kimliği 27; vision_end sonrası ilk metin konumu [28, 28, 28]
  2 FPS: 16 kare, 8 ızgara, saniye/ızgara 1.0, zaman kimliği [0, 2, 4, 6, 8, 10] ... -> saniye [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
  [TAMAM] 2 FPS: kimlik = floor(j * tps * 2 / fps) ve kimlik / tps = ızgaranın ilk karesinin zamanı
     video token'larının en büyük zaman kimliği 29; vision_end sonrası ilk metin konumu [28, 28, 28]
  4 FPS: 32 kare, 16 ızgara, saniye/ızgara 0.5, zaman kimliği [0, 1, 2, 3, 4, 5] ... -> saniye [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
  [TAMAM] 4 FPS: kimlik = floor(j * tps * 2 / fps) ve kimlik / tps = ızgaranın ilk karesinin zamanı
     video token'larının en büyük zaman kimliği 30; vision_end sonrası ilk metin konumu [28, 28, 28]
  metadata verilmezse: saniye/ızgara 0.0833 (işlemci 24 FPS varsayar), zaman kimliği [0, 0, 0, 0, 0, 0, 1, 1]

=== 5. Kısa video soru-cevap: kör, tek kare, k kare ===
  kör     : sıra 4/8, yön 4/8, sayı 3/8, statik 2/8 | toplam 13/32 = 0.406 | cevap dağılımı {'A': 24, 'B': 8, 'C': 0, 'D': 0}
  tek kare: sıra 0/8, yön 4/8, sayı 3/8, statik 8/8 | toplam 15/32 = 0.469 | cevap dağılımı {'A': 12, 'B': 8, 'C': 2, 'D': 10}
  k=2     : sıra 3/8, yön 4/8, sayı 6/8, statik 8/8 | toplam 21/32 = 0.656 | cevap dağılımı {'A': 18, 'B': 7, 'C': 2, 'D': 5}
  k=4     : sıra 2/8, yön 4/8, sayı 3/8, statik 8/8 | toplam 17/32 = 0.531 | cevap dağılımı {'A': 10, 'B': 14, 'C': 2, 'D': 6}
  k=8     : sıra 6/8, yön 4/8, sayı 2/8, statik 8/8 | toplam 20/32 = 0.625 | cevap dağılımı {'A': 14, 'B': 13, 'C': 3, 'D': 2}
  k=16    : sıra 7/8, yön 4/8, sayı 3/8, statik 8/8 | toplam 22/32 = 0.688 | cevap dağılımı {'A': 16, 'B': 11, 'C': 3, 'D': 2}
  k=32    : sıra 7/8, yön 4/8, sayı 3/8, statik 8/8 | toplam 22/32 = 0.688 | cevap dağılımı {'A': 16, 'B': 11, 'C': 3, 'D': 2}
  zaman payı (k=16 - tek kare): sira +0.875, yon +0.000, sayi +0.000, statik +0.000
  en iyi sabit cevap oranı (harf önsel dağılımı) = 0.406
  [TAMAM] kör taban çizgisi sabit-cevap önselinin +0,05 payı içinde — 0.406
  [TAMAM] statik soru tek kareyle çözülür (>= 7/8)
  [TAMAM] zaman soruları (sıra + yön) tek karede şans düzeyinde kalır (<= 10/16)
  [TAMAM] k=16'da sıra + yön doğruluğu tek kareden en az 4 soru yüksek

=== 6. Zaman aralığı yerelleştirme (temporal grounding) ===
  1 FPS (16 kare): mIoU = 0.048, IoU >= 0.5 oranı 0.000
    gerçek [8.0, 12.5] s | cevap: 'The red square is visible between 13.5 and 17.8 seconds.' | IoU 0.000
    gerçek [6.5, 10.0] s | cevap: 'The red square is visible from 1.8 to 3.4 seconds.' | IoU 0.000
    gerçek [2.5, 7.5] s | cevap: 'The red square is visible from 1.3 to 4.6 seconds.' | IoU 0.339
    gerçek [7.5, 12.0] s | cevap: 'The red square is visible from 14.0 to 19.5 seconds.' | IoU 0.000
    gerçek [7.0, 10.0] s | cevap: '13.0 - 18.0' | IoU 0.000
    gerçek [5.5, 10.5] s | cevap: 'The red square is visible from 14.0 to 19.5 seconds.' | IoU 0.000
    gerçek [9.0, 11.0] s | cevap: 'The red square is visible between 13.5 and 17.8 seconds.' | IoU 0.000
    gerçek [3.0, 6.0] s | cevap: '13.0 - 16.0' | IoU 0.000
  2 FPS (32 kare): mIoU = 0.042, IoU >= 0.5 oranı 0.000
  4 FPS (64 kare): mIoU = 0.047, IoU >= 0.5 oranı 0.000
  taban çizgisi: bütün klip [0, 16] mIoU = 0.238; ortada 3 s [6,5, 9,5] mIoU = 0.380
  [TAMAM] zaman aralığı cevapları ayrıştırılabilir (en az 6/8 klip, 2 FPS) — 8/8

=== 7. Ön doldurma (prefill) gecikmesi ve bellek, kare sayısına göre ===
  k=  2: dizi   133 token, prefill   123.8 ms, tepe bellek artışı 0.098 GB, KV önbellek (formül) 0.005 GB
  k=  4: dizi   241 token, prefill   139.6 ms, tepe bellek artışı 0.110 GB, KV önbellek (formül) 0.009 GB
  k=  8: dizi   457 token, prefill   177.3 ms, tepe bellek artışı 0.135 GB, KV önbellek (formül) 0.017 GB
  k= 16: dizi   889 token, prefill   295.0 ms, tepe bellek artışı 0.186 GB, KV önbellek (formül) 0.033 GB
  k= 32: dizi  1753 token, prefill   553.1 ms, tepe bellek artışı 0.331 GB, KV önbellek (formül) 0.065 GB
  k= 64: dizi  3481 token, prefill  1058.0 ms, tepe bellek artışı 0.661 GB, KV önbellek (formül) 0.128 GB
  k=128: dizi  6937 token, prefill  2155.3 ms, tepe bellek artışı 1.322 GB, KV önbellek (formül) 0.256 GB
  k >= 16 doğrusal uyum: token başına 0.308 ms
  [TAMAM] prefill süresi kare sayısıyla artar
  [TAMAM] tepe ayrılan bellek 6 GB altında — 5.38 GB

=== 8. Gözetim videosunda olay arama hattı ===
  pencere [  0.0,  10.0] s: 10 kare -> 'no.'
  pencere [ 10.0,  20.0] s: 10 kare -> 'no.'
  pencere [ 20.0,  30.0] s: 10 kare -> 'no.'
  pencere [ 30.0,  40.0] s: 10 kare -> 'no.'
  pencere [ 40.0,  50.0] s: 10 kare -> 'no.'
  pencere [ 50.0,  60.0] s: 10 kare -> 'yes.'
  pencere [ 60.0,  70.0] s: 10 kare -> 'no.'
  pencere [ 70.0,  79.5] s: 8 kare -> 'no.'
  aday [50.0 s]: doğrudan cevap '13.6 - 18.9' -> küresel (63.6, 68.9)
  aday [50.0 s]: kare sorgusu: 10/20 kare evet -> aralık (np.float64(52.0), np.float64(57.0))
  hat: 8 pencere + 1 aday x kare sorgusu, 7.8 s, en iyi IoU 1.000 (doğrudan aralık cevabıyla IoU 0.000)
  tek geçiş: 78 kare, 4270 token, cevap '13.0 - 18.0', IoU 0.000, 1.7 s
  [TAMAM] olay penceresi [50, 60] s adaylar arasında
  [TAMAM] pencere + kare sorgusu hattının IoU'su >= 0.6 — 1.000

Toplam süre: 134 s; tepe ayrılan GPU belleği 5.38 GB
```

#### Çıktıyı okumak

- **Kare çıkarma (Bölüm 1).** PyAV ve OpenCV 795 kare, fark 0,000. Düzgün *k* = 8 indeksleri elle hesapla aynı. Sabit 2 FPS: 159 kare, çifte kırpınca 158; HF de 158. Sahne farkı: sahne içi 0,048, kesmede 0,822 ve 0,866; eşik 0,4 ile kesmeler tam bulunur.
- **Token bütçesi (Bölüm 2).** Altı yapılandırmada formül işlemciyle aynı. 768 kare ve 24 576 token sınırı, 224×224 kareye denk. 600 s'lik videoda 448² sığmaz (98 304), 224² sığar (24 576). KV 24 576 token için 0,844 GiB.
- **Zamansal yama (Bölüm 3a).** İşlemci görüntüyü iki özdeş kareye çoğaltır; 3B ile (*W*₀ + *W*₁) 2B çarpım farkı 5,48·10⁻⁷. ‖*W*₀ − *W*₁‖/‖*W*₀ + *W*₁‖ = 0,026.
- **Havuzlama ve birleştirme (Bölüm 3b).** Statik kamerada komşu ızgara benzerliği medyan 0,980; 1728 token birleştirmeyle 515'e (%30) iner. Kesmeli montajda medyan 0,873 ve 965 token (%56) kalır. Havuz her iki durumda 480'dir. *Bu azaltmaların doğruluğa etkisini ölçmedik;* yalnız yedek miktarı ölçüldü.
- **Zaman kimliği (Bölüm 4b).** Üç FPS'te elle formül HF ile birebir; kimlik/2 = ızgara saniyesi. FPS verilmezse kimlikler [0,0,0,0,0,0,1,1] (24 FPS varsayımı).
- **Soru-cevap (Bölüm 5).** Kör 13/32 = 0,406; en iyi sabit cevap oranı da 0,406: kör taban "model görmeden bilir" değil, harf önselidir (şans 0,25 değil). Statik soru tek karede 8/8 (kör 2/8): görüntü gerekir, zaman gerekmez. Sıra sorusu tek karede 0/8, *k* = 16'da 7/8 (Δ = +0,875); yön ve sayma Δ = 0. Toplamın 0,469'dan 0,688'e çıkışı yalnız sıra türünden gelir; yön sorusu her ayarda 4/8: model hareket yönünü ayıramıyor. Sayma 2/8–6/8 arasında dalgalanır (n = 8, gürültü); *k* = 2'de sıra 3/8, *k* = 4'te 2/8 gibi tekdüze olmayan noktalar da gürültüdür.
- **Yerelleştirme (Bölüm 6).** 1, 2 ve 4 FPS'te mIoU 0,048; 0,042; 0,047. Hiçbir örnekte IoU ≥ 0,5 yok. Cevaplar 16 s'lik klibi aşan saniyeler yazıyor (ör. "13.5 ile 17.8"). Taban çizgileri daha iyi: bütün klip 0,238; ortada 3 s 0,380. Bu 3B 4-bit modelde doğrudan zaman aralığı cevabı kullanılamaz; makaledeki 72B'nin Charades-STA'daki 50,9'u buraya taşınamaz.
- **Gecikme (Bölüm 7).** Dizi 133'ten 6937 token'a çıkınca ön doldurma 123,8 ms'den 2155,3 ms'ye, tepe bellek artışı 0,098'den 1,322 GB'a çıktı. k ≥ 16 için token başına 0,308 ms (doğrusal; *T*\* = 37 632'nin çok altı). Süreler paylaşılan GPU'da ölçüldü; çalıştırmadan çalıştırmaya %10-15 oynar.
- **Olay arama (Bölüm 8).** Sekiz pencerenin yalnız [50, 60) evet dedi (gerçek olay [52, 57]). Aday pencerede kare sorgusu 20 kareden 10'una evet dedi: aralık [52,0, 57,0]; IoU 1,000. Aynı aday için doğrudan aralık cevabı '13.6 - 18.9' → küresel (63,6, 68,9), IoU 0,000. Tek geçiş de IoU 0,000. Hat 7,8 s, tek geçiş 1,7 s. (Kodda aralık uçları `np.float64` olarak basılmıştır; sayılar 52,0 ve 57,0'dır.) Bu klibin tek bir olayı var; bir örnektir.

![Montaj videosunda ardışık kare histogram farkı ve bulunan kesmeler](gorsel/k5-sek-04.png)

Şekil 4. Sahne değişimi: ardışık kare histogram farkı *d*ₜ. Kesmelerde sıçrama (0,82 ve 0,87), sahne içinde 0,05 altı.

![Soru türüne göre doğruluk ve kare sayısı; prefill süresi ve bellek, dizi uzunluğuna göre](gorsel/k5-sek-05.png)

Şekil 5. Sol: tür başına doğruluk (kare işareti: tek kare). Yalnız sıra türü kare sayısıyla yükselir; statik tek karede çözülür. Sağ: ön doldurma süresi ve bellek, dizi uzunluğuyla doğrusal.

![Pencere taraması, gerçek olay, hat tahmini ve tek geçiş tahmini zaman çizelgesinde](gorsel/k5-sek-06.png)

Şekil 6. Olay arama. Yeşil: "var" diyen pencere. Kırmızı: gerçek olay. Mavi: pencere + kare sorgusu hattı. Turuncu: tek geçiş cevabı.

> **Sınırlar: bu sonucu abartma.** (1) Test seti sentetiktir: vtest üzerine çizilmiş renkli kareler ve daireler; gerçek video dağılımını temsil etmez. (2) Her tür 8 soru; tek tohum; yön ve sayma sonuçları gürültü düzeyindedir. (3) Model 3B ve 4-bit; yerelleştirme başarısızlığının nedenini (boyut, nicemleme ya da istem biçimi) ayırmadık. Düz gri zeminde büyük kareyle yapılan bir ön denemede üç istem biçimi 0,01–0,15 mIoU verdi (bu ön deneme çıktı dosyasında yok). (4) Birleştirme ve havuzlama yalnız ölçüldü, doğruluğa etkisi ölçülmedi. (5) LLaVA-Video, Qwen3-VL, Video-MME ve MVBench'in birincil metinleri bu derste okunmadı; yalnız Qwen2-VL ve Qwen2.5-VL metinlerindeki sayılar ve `transformers` uygulaması kullanıldı. (6) Süre ölçümleri paylaşılan GPU'da; küçük farkları yorumlama. (7) Kare sorgusu hattı bu kolay sentetik olayda (büyük, parlak kırmızı kare) çalıştı; gerçek gözetim videosunda aynı başarı beklenmez.

### Sık yapılan hatalar

**Hata 1: Örnekleme hızını (FPS) işlemciye söylememek.** Belirti: zaman soruları rastgele cevaplanır, zaman kimlikleri başa yığılır. Neden: `video_metadata` yoksa işlemci 24 FPS varsayar; zaman kimlikleri ⌊*j*/6⌋ olur: [0,0,0,0,0,0,1,1]. Çözüm: örneklediğin kareler için gerçek `fps` değerini `VideoMetadata` ile ver (kod: `girdi_kur`).

**Hata 2: Ölçütte kör ve tek kare tabanı ölçmemek.** Belirti: "doğruluk 0,69; model zamanı anlıyor". Neden: bu derste 0,469 tek karede ve 0,406 kör (harf önselinde) çıktı; kazanç yalnız sıra türündeydi, yön ve saymada yoktu. Çözüm: türe göre `Δ_τ` hesapla; kör taban için en iyi sabit cevap oranını da ver.

**Hata 3: Küçük modelin zaman aralığı cevabına güvenmek.** Belirti: cevap biçimi doğru ("13.0 - 18.0"), ama sayılar klibi aşar. Neden: 3B 4-bit modelde mIoU 0,04–0,05; "ortada 3 s" gibi sabit tahmin 0,380 alır. Çözüm: modelsiz taban çizgisini her zaman yanına koy; zaman için pencere ya da kare düzeyinde sorgu kullan.

**Hata 4: Düzgün örneklemeyle kısa olayı kaçırmak.** Belirti: "videoda olay yok". Neden: 79,5 s'de 8 kare, aralık 9,9 s; kısa olay iki örnek arasında kalabilir. Çözüm: sahne değişimi ya da yoğun pencere taraması; olayın en kısa süresi örnekleme aralığından büyük olmalı.

**Hata 5: Token bütçesini kare sayısıyla hesaplamak.** Belirti: bellek ve bağlam hesabı iki kat fazla. Neden: iki kare tek ızgaraya girer; *T*ᵥ = ⌈*k*/2⌉· ızgara başına token. Tek sayıda kare son kareyi tekrarlar (k = 9 → 540, 486 değil). Çözüm: `video_grid_thw` değerini oku, kendi formülünle karşılaştır.

**Hata 6: Zaman kimliğinin metin konumunu da ölçeklediğini sanmak.** Belirti: 4 FPS'te en büyük zaman kimliği 30, sonraki metin 28. Neden: Qwen2.5-VL'de zaman kimliği saniyeye göre ölçeklenir; metin konumu *h*/*w* kapsamından devam eder. Çözüm: kendi üretim döngünde `position_ids`'i `get_rope_index` ile kur; `arange` kullanma.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Qwen2.5-VL'ye 2 dakikalık video 2 FPS ve kare başına 224×224 ile verilir. Kaç video token'ı?

a) 15 360

b) 7680

c) 3840

d) 30 720

**Soru 2.** Qwen2.5-VL, 1 FPS'te örneklenmiş videoda (`tokens_per_second` = 2) 4. ızgaranın (*j* = 3) zaman kimliği nedir?

a) 3

b) 6

c) 12

d) 24

**Soru 3.** Bir ölçüt kör 0,41, tek kare 0,47, 16 kare 0,69 veriyor. Türe göre bakınca zaman payı yalnız "sıra" türünde (+0,875), diğerlerinde 0. Doğru çıkarım hangisi?

a) Toplam kazanç tek bir türden geliyor; zaman gerektiren soruların payı türe bölünerek ayrı raporlanmalı.

b) Model zamanı genel olarak anlıyor; 0,69 bunu kanıtlar.

c) Kör taban 0,41 > 0,25 olduğundan ölçüt bozuk; atılmalı.

d) Tek kare 0,47 olduğundan 16 kare gereksiz.

**Soru 4.** 16 ızgara × (9×12) token. 2×2 ortalama havuzla (tavan yuvarlama) kaç token kalır?

a) 432

b) 480

c) 540

d) 1728

**Soru 5.** Olay aramada pencere + kare sorgusu hattı 7,8 s ve IoU 1,000; tek geçiş 1,7 s ve IoU 0,000. Hangisi doğrudur?

a) Tek geçiş her durumda daha iyidir; hız belirleyicidir.

b) Hat yavaş olduğundan tek geçişe tercih edilmez.

c) İkisi eşdeğerdir; fark gürültüdür.

d) Hat yaklaşık 4,6 kat yavaştır ama bu klipte doğru cevap yalnız ondadır; hız doğruluğun yanında ikinci sıradadır.

### Kendin yap

1. **Token bütçesi.** 5 dakikalık (300 s) video 1 FPS'te örneklenir; kare 336×504. (a) Izgara başına token ve toplam video token'ı. (b) 3B için KV belleği (GiB). (c) 2 FPS'e çıkarılırsa 32 768 bağlama sığar mı? Kare 224×336 yapılırsa? **Cevap:** (a) 336/28 = 12, 504/28 = 18 → 216 token/ızgara. 300 kare → 150 ızgara; *T*ᵥ = 150·216 = 32 400. (b) 32 400·36 864 = 1,194·10⁹ B = 1,112 GiB. (c) 2 FPS: 600 kare, 300 ızgara; 300·216 = 64 800 > 32 768: sığmaz. 224×336: 8·12 = 96 token/ızgara; 300·96 = 28 800 ≤ 32 768: sığar (metin ve özel token için 3968 token boşluk kalır). KV = 0,989 GiB. Not: (a)'daki 32 400 de sınırın altındadır ama metin payı için yalnız 368 token bırakır.
2. **Zaman kimliği.** Video 3 FPS'te örneklenmiş, 12 kare, `tokens_per_second` = 2. (a) Her ızgaranın zaman kimliği. (b) Kimlik/2'nin ızgaranın gerçek ilk-kare saniyesinden en büyük sapması. (c) Qwen2-VL'de kimlikler ne olurdu? **Cevap:** (a) 6 ızgara; ⌊*j*·2·2/3⌋ = ⌊4*j*/3⌋: 0, 1, 2, 4, 5, 6. (b) Gerçek ilk-kare saniyesi 2*j*/3: 0; 0,667; 1,333; 2; 2,667; 3,333. Kimlik/2: 0; 0,5; 1; 2; 2,5; 3. Sapma 0; 0,167; 0,333; 0; 0,167; 0,333 → en çok 0,333 s < 1/s₀ = 0,5 s. (c) Kare sayacı: 0, 1, 2, 3, 4, 5.
3. **Ön doldurma tahmini.** Çıktıdan: k = 64 → 3481 token, 1058,0 ms; k = 128 → 6937 token, 2155,3 ms. (a) Doğrusal eğim (ms/token). (b) k = 256 için dizi uzunluğu (ızgara başına 108 token, +25) ve tahmini ön doldurma süresi. (c) KV belleği. (d) Doğrusal tahmin ne zaman bozulur? **Cevap:** (a) (2155,3 − 1058,0)/(6937 − 3481) = 1097,3/3456 = 0,3175 ms/token. (b) 256 kare → 128 ızgara ·108 = 13 824; +25 = 13 849. Süre ≈ 2155,3 + 0,3175·(13 849 − 6937) = 4349,9 ms ≈ 4,35 s. (c) 13 849·36 864 = 0,511 GB. (d) Karesel terim *T*\* = *N*/(*Md*) ≈ 37 632 token civarında parametre maliyetine eşitlenir; ondan sonra doğrusal tahmin eksik kalır. Bu bir ekstrapolasyondur, ölçülmedi.

**Medium yazısı fikri.** Başlık: "Video ölçütün zamanı ölçüyor mu? Kör ve tek kare tabanıyla bir sınama". Üç şekil: (1) Şekil 5'in sol paneli (tür başına doğruluk), (2) Şekil 2'deki zaman kimliği çizgileri, (3) Şekil 6'daki olay arama çizelgesi. Ana mesaj: toplam doğruluk yerine `Δ_τ`.

## Cevaplar

### Konu 1: CLIP ve SigLIP kayıpları

#### Önce hatırla

**Soru 1.** `I(X; Y) ≥ ln N − L_NCE`. *N* aday arasından doğruyu seçen softmax olasılığı 1'i geçmez; bu yüzden `L_NCE ≥ 0` ve sağ taraf en çok ln *N* olur. Bu derste *N* yerine batch boyutu *B* gelir; sınırın ispatı o derstedir, burada yalnız sonucunu kullanırız.

**Soru 2.** Görüntü yamalara bölünür; her yama doğrusal izdüşümle bir token olur; başa bir sınıf token'ı ([CLS]) eklenir; konum gömmesi toplanır; Transformer blokları uygulanır. Son katmanda [CLS] token'ının çıktısı (ya da yama token'larının ortalaması) görüntünün temsilidir. CLIP'in görüntü kodlayıcısı bu vektörü kullanır.

**Soru 3.** Her cihaz kendi mini-batch'inde gradyanı hesaplar; sonra gradyanlar all-reduce ile ortalanır. İletilen veri parametre sayısı kadardır; batch boyutundan bağımsızdır. Bu derste kontrastif kaybın buna ek bir iletişim istediğini göreceğiz: gömmelerin kendisi, ve bu iletişim batch boyutuyla büyür.

#### Kendini sına

**Soru 1: c)** Doğru: her satırda ve sütunda *P*ᵢᵢ = 1/*B*; −ln(1/*B*) = ln *B*. *B* ln 2, sapması 0 olan SigLIP'in başlangıç kaybıdır.

**Soru 2: a)** Doğru: ∂(−ln *P*ᵢᵢ)/∂*t* = Σₖ *P*ᵢₖ(*s*ᵢₖ − *s*ᵢᵢ) ≤ 0. Kayıp hep ≥ 0'dır; kosinüs *t*'den bağımsızdır.

**Soru 3: d)** Doğru: *dL*/*db* = *Bσ*(*b*) − 1 = 0 ⇒ *σ*(*b*) = 1/*B* ⇒ *b* = −ln(*B* − 1). Makalenin −10 başlangıcı bu önselin yakınıdır.

**Soru 4: b)** Doğru: softmax yerel satırların bütün *B* sütununu ister. Sigmoid'de bir anda yalnız yerel görüntüler × komşunun metin bloğu durur.

**Soru 5: c)** Doğru: kayıp yalnız batch'teki adayları ayırmayı ödüllendirir; sözcük kümesi bu iş için çoğu zaman yeter. Maskeli dikkat sırayı görür; normalizasyon yalnız uzunluğu atar; sorun softmax'ta da vardır.

### Konu 2: BLIP-2: Q-Former ile görüntüyü dil modeline bağlamak

#### Önce hatırla

**Soru 1.** Gömmeler L2 ile normalleştirilir. Benzerlik matrisi *S*ᵢⱼ = *x*ᵢᵀ*y*ⱼ (*B*×*B*). Logit *t* *S*ᵢⱼ. Satırlarda (görüntüden metne) ve sütunlarda (metinden görüntüye) softmax alınır. Doğru sınıf köşegendir. Kayıp iki çapraz entropinin ortalamasıdır: `L = (1/2)(L_(g→m) + L_(m→g))`. *t* ters sıcaklıktır: büyüdükçe softmax keskinleşir. Bu derste ITC kaybı aynı yapıyı kullanır; tek fark benzerliğin 32 sorgu üzerinden max ile alınmasıdır.

**Soru 2.** Skor matrisine toplanan bir maske *A* kullanılır: izinli hücrede 0, yasak hücrede −∞. Softmax'ta `e^(−∞) = 0` olur; yasak konumun ağırlığı tam sıfırdır. Nedensel maskede *i*. satır yalnız *j* ≤ *i* sütunlarına bakar (alt üçgen). Bu derste aynı mekanizmayla üç farklı maske kuracağız.

**Soru 3.** Amaç, istem verildiğinde cevabı üretmeyi öğretmektir; istemi tahmin etmek amaç değildir. İstem konumlarının etiketi `-100` yapılır; çapraz entropi bu konumları atlar ve ortalamaya katmaz. BLIP-2'nin ikinci aşamasında aynı fikir kullanılır: 32 görsel konumun etiketi yoktur, kayıp yalnız metin token'larında hesaplanır.

#### Kendini sına

**Soru 1: c)** Doğru: *K*² + *TK* + (*T*(*T* + 1))/2 = 1024 + 320 + 55 = 1399. 1124 tek kipli maskedir (1024 + 100). 1764 iki yönlü maskedir (42²). 1344 metin-metin bloğunu bütünüyle atlar (1024 + 320).

**Soru 2: a)** Doğru: ∂*S*ᵢⱼ/∂*a*ₖ = 𝟙[*k* = *k*\*]. Hiç kazanmayan sorgunun bütün terimleri sıfırdır. 1/32 payı ITM'nin ortalamasına aittir.

**Soru 3: d)** Doğru: 𝒬 artık kapalı değildir. İki katmanlı yol: *T*ₛ₊₁ → sorgu → *T*ₛ. Metin-metin bloğunun nedensel olması bu yolu kapatmaz.

**Soru 4: b)** Doğru: token başına 2·32·4096·2 = 524 288 bayt = 0,5 MiB. Fark 544·0,5 = 272 MiB. 544 MiB, *K* ve *V*'nin ikisini ayrıca ikiyle çarpmaktır; 136 MiB ise yalnız *K*'yı sayar.

**Soru 5: c)** Doğru: önek dil modelleme (§3.3). *H* ve önek metin kodlayıcıya girer; kod çözücü soneki üretir. Yalnız kod çözücü modelde (OPT) ise *H* metnin önüne eklenir ve metnin tamamı üretilir.

### Konu 3: LLaVA: görsel talimat ince ayarı

#### Önce hatırla

**Soru 1.** Q-Former 257 görüntü vektörünü 32 öğrenilebilir sorguyla 32 vektöre sıkıştırır. Doğrusal bir katman bunları dil modelinin gömme boyutuna taşır. Sıkıştırma bir bilgi darboğazıdır. LLaVA sıkıştırmaz: görü kodlayıcının her yama vektörü kendi başına dil modelinin gömme uzayına izdüşürülür (576 yama, 576 görsel token). Köprü küçülür, dil modelinin bağlamı büyür.

**Soru 2.** Yalnız asistanın cevabında (ve durdurma token'ında). İstem, sistem mesajı ve kullanıcı soruları `-100` ile işaretlenir; çapraz entropi bu konumları atlar. Bu derste aynı kural görsel konumlara da uygulanır.

**Soru 3.** Görüntü *P*×*P* yamalara bölünür; her yama doğrusal olarak gömülür ve dönüştürücüden geçer. Çıktı *N*ᵥ×*d*ᵥ boyutlu bir yama vektörleri dizisidir; *N*ᵥ = (*S*/*P*)². *S* = 224, *P* = 16 için 14² = 196 vektör çıkar. Kontrastif eğitimde yalnız bir toplu vektör kullanılır; bu derste yama vektörlerinin hepsi kullanılır.

#### Kendini sına

**Soru 1: c)** Doğru: 6·256 + 256 + 32 = 1824. 1568 küresel görüntüyü atlar (6·256 + 32). 1792 satır sonunu atlar (7·256). 2048 küresel bağlamı ikinci kez sayar.

**Soru 2: a)** Doğru: *θ* = *W* (§4.2, aşama 1). Görü kodlayıcı ve dil modeli donuktur; amaç "dil modeli için uyumlu bir görsel tokenizer" eğitmektir. İkinci aşamada *θ* = {*W*, *ϕ*} olur; görü kodlayıcı yine donuktur.

**Soru 3: d)** Doğru: `∂ℒ/∂ h_j = Σ_(t∈𝒜) ∂ℓₜ/∂ h_j` ve dikkat ağırlığı *α*ₜⱼ > 0 ise terim sıfır değildir. Donmuş ağırlıklar güncellenmez; ama aktivasyonlar üzerinden geri yayılım çalışır. İlk seçenek yanlıştır: etiket −100'dür. İkinci seçenek yanlıştır: izdüşümün ayrı bir kaybı yoktur.

**Soru 4: b)** Doğru: *P* = *π*, *R* = 1, *F*₁ = 2*π*/(1 + *π*) = (2/3)/(4/3) = 0,5. 0,667, *π* = 0,5 için geçerli değerdir. 0,333 yalnız kesinliktir. 1,000 imkânsızdır; P < 1.

**Soru 5: c)** Doğru: *ZW*₁*W*₂ + (*b*₁*W*₂ + *b*₂) tek doğrusal dönüşümdür. Parametre sayısı değişmez ama ifade gücü artmaz. Kararlılıkla ilgisi yoktur. Hiçbir izdüşüm yamalar arası karışım yapmaz; her satır bağımsızdır.

### Konu 4: Güncel açık VLM'ler ve Qwen-VL ailesi

#### Önce hatırla

**Soru 1.** Gizli boyut *d* ikişerli düzlemlere bölünür. *i*. düzlem *mθ*ᵢ açısıyla döner, `θ_i = b^(−2i/d)`. Sorgu *m*. konumda, anahtar *n*. konumda döndürülür; iç çarpımda iki dönüşün çarpımı (*n* − *m*)*θ*ᵢ açılı tek bir dönüşe iner. Sonuç yalnız *n* − *m* farkına bağlıdır. Bu derste fark iki boyutlu (satır, sütun) ve üç boyutlu (zaman, satır, sütun) olacak.

**Soru 2.** 336 piksel, 14 piksellik yama: (336/14)² = 576 token. Girdi her zaman 336×336'dır; çözünürlüğü artırmak için döşeme (AnyRes) gerekir ve LLaVA-1.5-HD 672×448 görüntüde 1824 token harcar. Token sayısı görüntü içeriğine göre değil, döşeme düzenine göre belirlenir.

**Soru 3.** Dikkat matrisi *N*×*N*: maliyet ∝ *N*². Aynı görüntüde yama kenarı yarıya inerse *N* dört katına çıkar, dikkat maliyeti 16 katına çıkar. Bu dersin pencereli dikkati bu karesel büyümeyi kırar.

#### Kendini sına

**Soru 1: b)** Doğru: 1080/28 = 38,57 → 39, *H*′ = 1092; 1920/28 = 68,57 → 69, *W*′ = 1932; piksel 2 109 744 aralıkta. Token 39·69 = 2691. 2645, yuvarlamasız 38,57·68,57 çarpımıdır. 10 764 yama sayısıdır (birleştirmeden önce). 5382 yamayı 2'ye böler, 4'e değil.

**Soru 2: c)** Doğru: 7 + max(5, 3) = 12. 22, 1B RoPE'nin cevabıdır (7 + 15): M-RoPE kimliği küçültür. 10 genişlik sınırını (7 + 3) kullanır. 13, en büyük kimliğe fazladan bir ekler (en büyük kimlik 11, sonrası 12'dir).

**Soru 3: b)** Doğru: `D/L_f = 32/4 = 8`; maliyet dört tam katmana iner. 4 tam katman sayısıdır, oran değil. 28 pencereli katman sayısıdır; onlar ihmal edilir, sınırı kalan dört katman belirler. 32 toplam katman sayısıdır.

**Soru 4: a)** Doğru: 346·548/560 = 338,6 → 339. 346 dönüşümü atlar. 354 oranı ters çevirir (346·560/548 = 353,6). 352 yükseklik oranını (342/336) yatay eksene uygular (yanlış eksen).

**Soru 5: d)** Doğru: *P*² + (*T*(*T* + 1))/2 − (*P*(*P* + 1))/2 = 16 + 36 − 10 = 42. 36 nedensel maskedir (*T*(*T* + 1)/2). 64 tam çift yönlüdür (*T*²). 44, *P*(*P* + 1)/2 = 10 yerine 8 çıkarır.

### Konu 5: VLM ile video anlama

#### Önce hatırla

**Soru 1.** 252/28 = 9, 336/28 = 12. 14 piksellik yama ızgarası 18×24 = 432; 2×2 birleştirme sonrası 9×12 = 108 token. Görsel token sayısı görüntü boyutundan çıkar; sabit değildir.

**Soru 2.** Görüntüde *t* sabittir, *h* satırı, *w* sütunu sayar (Qwen2-VL §2.1). Metinde üç bileşen aynıdır; M-RoPE bu durumda 1B RoPE'ye eşdeğerdir. Her modalite, öncekinin en büyük kimliğinin bir fazlasından başlar.

**Soru 3.** 2·*L*·*H*ₖᵥ·*d*ₕ eleman, eleman başına 2 bayt (bfloat16). Qwen2.5-VL-3B: 2·36·2·128·2 = 36 864 bayt/token. Bu derste video token'larının belleği bu sayıyla çarpılır.

#### Kendini sına

**Soru 1: b)** Doğru: 240 kare, ⌈240/2⌉ = 120 ızgara; 224/28 = 8, 8² = 64 token/ızgara; 120·64 = 7680. 15 360 kare sayısıyla (240·64) hesaplamaktır, zamansal birleştirmeyi unutur. 3840, 60 saniyenin değeridir. 30 720, 448×448 karenin değeridir (120·256).

**Soru 2: c)** Doğru: ⌊3·2·2/1⌋ = 12. Izgara 3, 6. saniyede başlar; kimlik = 2·6 = 12. 3 Qwen2-VL'nin kare sayacıdır. 6 saniyenin kendisidir. 24, *s*₀ ile iki kez çarpmaktır.

**Soru 3: a)** Doğru: kazanç sıra türünden; yön ve sayma 16 karede de tek kareyle aynı. İkinci seçenek toplam doğruluğa dayanır. Üçüncüde 0,41 harf önselidir (en iyi sabit cevap 0,406), ölçüt bozuk değil; tabanı doğru koymak gerekir. Dördüncüde tek kare sıra türünde 0/8'dir.

**Soru 4: b)** Doğru: ⌈9/2⌉⌈12/2⌉ = 5·6 = 30; 16·30 = 480. 432 yuvarlamasız bölmedir (1728/4); 9 tek olduğundan satır sayısı 4,5 çıkar ve tavan alınır. 540, k = 9 için hesaplanan değerdir (5 ızgara × 108); havuzla ilgisi yok. 1728 havuzsuz değerdir.

**Soru 5: d)** Doğru: 7,8/1,7 = 4,6. Tek geçiş hızlı ama kullanılamaz bir cevap (IoU 0) verdi; yanlış cevabın hızı değer taşımaz. Tek klip olduğu için genelleme yapma; yalnız bu modelde ve bu klipte geçerli.

## Ders özeti

- *B* = 3, *d* = 2 örneğinde *s*₃₁ = 0,96, doğru eşleşme *s*₁₁ = 0,8'den büyüktür: metin 1 için görüntü 3 daha benzerdir. CLIP kaybı *t* = 2, SigLIP kaybı *t* = 10 ve *b* = −7 ile hesaplanır.
- Q-Former maskelerinde *K* = 2, *T* = 3 için tek kipli maske 13/25, iki yönlü 25/25, nedensel 16/25 hücre kullanır. Gerçek boyutta (*K* = 32, *T* = 20) bu sayılar 1424, 2704 ve 1874'tür.
- LLaVA'da ViT-L/14 224 çözünürlükte 16² = 256, 336'da 24² = 576 görsel token verir. İzdüşüm parametreleri: ViT-L (1024) → 7B (4096) doğrusal 4 198 400, MLP ile 20 979 712; SigLIP (768) → Qwen2.5-0.5B (896) doğrusal 689 024, MLP ile 1 492 736.
- Qwen-VL'de 342×548 görüntü 336×560'a yeniden boyutlanır; 960 yama 240 token olur. Pencereli dikkatte tam dikkat 921 600, pencereli 61 440 çift hesaplar (oran 15,0).
- Düzgün örneklemede *N* = 795, *k* = 8 için kare indeksleri [49, 149, 248, 347, 447, 546, 645, 745]'tir. 252×336 çözünürlükte *k* = 8 kare 432 görsel token, dizide 457 token eder; KV önbellek 0,017 GB tutar.

## Gezinme

- Önceki ders: Derin Öğrenme 7.7 — RAG ve ajanlar (yakında)
- Sonraki ders: Derin Öğrenme 7.9 — Mekanistik yorumlanabilirlik (yakında)
- Aşama dizini: [Derin Öğrenme 7 — Transformer, LLM ve görü-dil modelleri: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-7/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Radford ve ark. — Learning Transferable Visual Models From Natural Language Supervision (CLIP, 2021)](https://arxiv.org/abs/2103.00020) — Konu 1: . §2.3: kontrastif hedef, *N*×*N* eşleşme, simetrik çapraz entropi, doğrusal izdüşüm, log-parametreli sıcaklık; Şekil 2: sözcük torbası ve kontrastif verim; Şekil 3: sözde kod; §2.4: kodlayıcılar ([EOS] token'ı, 49 152 sözlük, 76 token); §2.5: *τ* başlangıcı 0,07, 100'de kırpma, 32 768 batch, parçalı benzerlik hesabı; §3.1.2: sıfır atış sınıflandırıcı; §3.1.5 ve §6: sayma ve diğer sınırlar; Ek F: hiperparametre tablosu.

Kaynak 2: [Zhai ve ark. — Sigmoid Loss for Language Image Pre-Training (SigLIP, 2023)](https://arxiv.org/abs/2303.15343) — Konu 1: . §3.1: softmax kaybı; §3.2: sigmoid kaybı, *t*′ = ln 10, *b* = −10; Algoritma 1; §3.3 ve Şekil 1: parçalı hesap; §4.1-4.2 ve Şekil 2: batch boyutu karşılaştırması; §4.8 ve Şekil 6: negatif oranı; §4.9 ve Tablo 4: sapma ve sıcaklık başlangıcı.

Kaynak 3: [Li, Li, Savarese, Hoi — BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models (2023)](https://arxiv.org/abs/2301.12597) — Konu 2: . §3.1 Q-Former yapısı (32 sorgu, 768 boyut, 188M, BERTbase ilklendirmesi, iki blokta bir çapraz dikkat, 32×768 ve 257×1024); §3.2 ITC (sorgular üzerinde en büyük benzerlik, batch içi negatifler), ITG ([DEC] token'ı, çok kipli nedensel maske), ITM (sorgu logit ortalaması, zor negatif madenciliği); Şekil 2 maskeler; §3.3 ve Şekil 3 ikinci aşama (FC izdüşüm, yumuşak görsel istem, OPT ve FlanT5); §3.4 veri, CapFilt, ayarlar; §4.1 sıfır atışlı VQA istemleri ve kod çözme, Tablo 2, Şekil 5; §4.2 altyazı ince ayarı; §4.3 soruya koşullu Q-Former; Tablo 6; §5 sınırlar. Makalede numaralı denklem yoktur; formüller bölüm metninden kurulmuştur.

Kaynak 4: [Liu, Li, Wu, Lee — Visual Instruction Tuning (LLaVA, 2023)](https://arxiv.org/abs/2304.08485) — Konu 3: . §3 GPT yardımlı görsel talimat verisi (altyazı + sınırlayıcı kutu temsili, konuşma, ayrıntılı betimleme, karmaşık akıl yürütme, 158K = 58K + 23K + 77K); §4.1 mimari ve denklem (1); §4.2 dizi biçimi, denklem (2), (3), Tablo 2 ve iki aşamalı eğitim; §5 hiperparametreler; §5.2 Tablo 8 öznitelik katmanı ablasyonu.

Kaynak 5: [Liu, Li, Li, Lee — Improved Baselines with Visual Instruction Tuning (LLaVA-1.5, 2023)](https://arxiv.org/abs/2310.03744) — Konu 3: . §3.1-3.2 evete eğilim ve biçim istemi; §3.3 iki katmanlı MLP izdüşüm; §3.4 ve Ek A.1 LLaVA-1.5-HD (döşeme, küresel bağlam, satır sonu token'ı); §4.1 POPE ve F1; §5.2 çözünürlük ve halüsinasyon; Ek A.3 Tablo 9 hiperparametreler.

Kaynak 6: [Wang ve ark. — Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution (2024)](https://arxiv.org/abs/2409.12191) — Konu 4: . §2.1 mimari: naive dynamic resolution, 2D-RoPE'li ViT, 2×2 MLP birleştirme (224×224 → 66 token), M-RoPE ve kimlik kuralları, Şekil 3; Tablo 1 boyutlar (ViT 675M); §3.3.1 dinamik çözünürlük ablasyonu; §3.3.2 ve Tablo 8 M-RoPE ablasyonu, uzunluk genellemesi (16K eğitim, 80K çıkarım). Konu 5: . §2.1 M-RoPE (zaman kimliği her karede artar) ve "Unified Image and Video Understanding" (2 kare/saniye, derinliği 2 olan 3B evrişim, görüntü = iki özdeş kare, video başına 16 384 token); §3.2.6 ve Tablo 4 video ölçütleri (MVBench, Video-MME); §3.3.2 M-RoPE ablasyonu ve uzunluk ekstrapolasyonu (16K eğitim, 80K çıkarım).

Kaynak 7: [Bai ve ark. — Qwen2.5-VL Technical Report (2025)](https://arxiv.org/abs/2502.13923) — Konu 4: . §2.1 ve Tablo 1 yapılandırma (pencere 112, tam dikkat blokları {7, 15, 23, 31}, KV kafa sayıları, gömme bağlama); §2.1.1 pencereli dikkat; §2.1.2 mutlak koordinat ve dinamik FPS; §2.1.3 mutlak zamana hizalı MRoPE; §2.2 ve Tablo 2 ön eğitim aşamaları; son-eğitim: SFT ve DPO. Konu 5: . §2.1.2 "Native Dynamic Resolution and Frame Rate": dinamik FPS ve mutlak zaman kodlaması; §2.1.3: mutlak zamana hizalı MRoPE; §2.2.1 "Video Data" (saniye ve hmsf biçimli yerelleştirme verisi); video ölçütleri bölümü, Tablo 8 (Charades-STA mIoU, en çok 768 kare, 24 576 token).

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
