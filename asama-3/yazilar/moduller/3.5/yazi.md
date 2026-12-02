# Derin Öğrenme 3.5 — Genelleme: aşırı öğrenme, düzenlileştirme, veri artırma ve kayıp yüzeyi

Derin Öğrenme Türkçe · Aşama 3 · Ders 3.5 · Okuma süresi: yaklaşık 131 dk

**Bu dersin sonunda:**

- Eğitim, doğrulama ve test kümelerinin rolünü ve veri sızıntısını açıklar, MSE için bias-variance ayrıştırmasını kâğıtta türetirsin.
- Polinom regresyonda U eğrisini, rastgele özniteliklerde double descent'i sıfırdan ölçer, aşırı parametreli modelin neden genelleyebildiğini en küçük normlu çözümle anlatırsın.
- L2'yi Gauss önselinden, dropout'un ters ölçeklemesini beklenen değer ispatıyla türetir, dropout katmanını ileri ve geri geçişiyle sıfırdan yazarsın.
- Bir dönüşümün etiketi koruyup korumadığına karar verir, mixup ve CutMix'i etiket ağırlıklarıyla birlikte NumPy ile yazarsın.
- Bir kritik noktayı Hessian özdeğerleriyle sınıflandırır, SAM adımını elle ve kodla hesaplar, yinelemeli budama deneyini çalıştırırsın.

## Bu derste

- Konu 1: Aşırı öğrenme, bias-variance ve double descent
- Konu 2: Düzenlileştirme: L2, dropout, label smoothing, early stopping
- Konu 3: Veri artırma: mixup, CutMix, RandAugment
- Konu 4: Kayıp yüzeyi: keskinlik, SAM, grokking, lottery ticket

## Konu 1: Aşırı öğrenme, bias-variance ve double descent

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 3.4).** *g* = (6, 8) gradyanını eşik *τ* = 5 ile normuna göre kırparsan sonuç ne olur?

**Soru 2 (Ders 3.3).** L2 düzenlileştirmesi gradyan güncellemesine ne ekler? Düz SGD'de ağırlık sönümüyle ilişkisi nedir?

**Soru 3 (Ders 3.1).** MSE, Gauss varsayımından nasıl çıkar?

### Neden gerekli

Bir model eğitim verisinde %100 doğruluğa ulaştı. İyi mi? Bilmiyorsun. Model ezberlemiş de olabilir, öğrenmiş de. Eğitim hatası yalnız modelin *gördüğü* veride ne yaptığını söyler; asıl amaç *görmediği* veride iyi olmaktır. Buna genelleme (generalization) denir.

Eğitim hatası düşerken görülmemiş verideki hata yükseliyorsa model aşırı öğrenmiştir (overfitting). Eğitim hatası da yüksekse model yetersiz öğrenmiştir (underfitting). Bu derste üç soruya cevap veriyoruz:

- **Nasıl ölçeriz?** Eğitim, doğrulama ve test kümeleri; veri sızıntısı (data leakage) ölçümü nasıl bozar.
- **Neden olur?** Test hatasının bias (yanlılık), variance (varyans) ve indirgenemez gürültü toplamı olarak ayrıştırılması. (Buradaki "bias", istatistiksel yanlılıktır; katmandaki sapma parametresi değildir.)
- **Modern derin ağlarda neden farklı?** Klasik görüşe göre model büyüdükçe test hatası U çizer. Ama milyonlarca parametreli ağlar eğitim verisini tamamen ezberleyip yine iyi genelleyebilir. Bu çelişkiyi *double descent* (çift iniş) gözlemi ve en küçük normlu çözüm sezgisi çözer.

### Sezgi

Aynı gerçek fonksiyondan, her seferinde yeni gürültüyle 8 farklı eğitim kümesi üret. Her kümeye bir model uydur. Sekiz eğri elde edersin. Üç model karmaşıklığına bak:

![Üç model karmaşıklığında sekiz eğitim kümesine uydurulmuş eğriler](gorsel/k1-sek-01.png)

*Şekil 1. Gerçek fonksiyon sin(2*πx*) (kalın siyah). Her panelde aynı 8 eğitim kümesine uydurulmuş polinomlar (ince çizgiler). Solda eğriler birbirine benzer ama hedeften sistematik uzak: yüksek bias. Ortada hem yakın hem tutarlı. Sağda her küme farklı bir eğri verir: yüksek variance. (Dikey eksen ±2 ile kesilmiştir.)*

- **Bias:** eğrilerin *ortalaması* ile gerçek fonksiyon arasındaki fark. Model ailesi gerçeği temsil edemiyorsa (düz çizgi ile sinüs) bias büyüktür; ne kadar veri verirsen ver düzelmez.
- **Variance:** eğrilerin kendi ortalamaları etrafındaki yayılımı. Model esnekse, eğitim kümesindeki gürültüyü de taklit eder; her küme başka bir eğri verir.
- **İndirgenemez gürültü:** etiketlerin kendisindeki rastgelelik. Hiçbir model bunu tahmin edemez.

Karmaşıklık arttıkça bias düşer, variance artar. Test hatası ikisinin toplamıdır ve genellikle U çizer. Bu dersin ilk yarısı bunu kesin hesaba döker. İkinci yarısı U'nun "sağ ucunda" ne olduğunu gösterir: model eğitim verisini tam ezberleyecek kadar büyüyünce hata bir tepe yapar, ama daha da büyürse yeniden *düşer*.

### Matematik: adım adım

#### 1. Üç küme ve veri sızıntısı

Eldeki veriyi üç ayrık kümeye böl. Her kümenin tek bir görevi vardır:

![Eğitim, doğrulama ve test kümeleri ve sızıntı yolu](gorsel/k1-sek-02.png)

*Şekil 2. Veri bölmeleri ve görevleri. Eğitim kümesi parametreleri öğretir; doğrulama kümesi hiperparametre ve erken durdurma kararını verir; test kümesi yalnız en sonda, bir kez, raporlanacak sayıyı üretir.*

- **Eğitim kümesi:** gradyan hesaplanır, ağırlıklar güncellenir.
- **Doğrulama kümesi:** model karmaşıklığı (polinom derecesi, katman sayısı), öğrenme oranı, ne zaman duracağı gibi kararlar buradaki hataya bakılarak verilir. Her karar doğrulama kümesine biraz "uyum" demektir.
- **Test kümesi:** bütün kararlar bittikten sonra bir kez ölçülür. Test sonucuna bakıp model değiştirirsen test kümesi artık doğrulama kümesidir; tarafsız tahmin gider.

**Veri sızıntısı**, test bilgisinin eğitime (ya da kararlara) sızmasıdır. Sonuç, gerçek olandan iyimser bir test sayısıdır. Tipik yollar:

- Öznitelik seçimi, normalizasyon istatistiği (ortalama, std) ya da PCA'yı tüm veriyle yapıp sonra bölmek.
- Aynı kaynağın örneklerini farklı kümelere dağıtmak: aynı hastanın iki görüntüsü, aynı videonun komşu kareleri, aynı görüntünün artırılmış (augmented) kopyaları, yinelenen kayıtlar.
- Zamana bağlı veride rastgele bölmek (gelecek, geçmişi tahmin eder).
- Test kümesiyle hiperparametre seçmek.

Kodda sızıntının büyüklüğünü ölçeceğiz: *etiketler tamamen rastgele* olsa bile, öznitelik seçimini tüm veriyle yaparsan test doğruluğu yaklaşık %78 çıkar (şans %50). Doğru yöntemde %49,7 çıkar. Neden: 2000 rastgele öznitelikten bazıları eldeki 100 etiketle tesadüfen korelasyonlu olur. Tüm veriyle seçince test etiketlerini de gören bir seçim yapmış olursun; seçilen öznitelikler test etiketleriyle de tesadüfen uyuşur.

#### 2. Genelleme açığı ve iyimserlik: 2*σ*²*p*/*n*

Eğitim hatası `R_(eğitim)`, test hatası *R*ₜₑₛₜ. Aradaki fark genelleme açığıdır (generalization gap): `R_(test) − R_(eğitim)`. Aşırı öğrenme, bu açığın büyümesidir.

Doğrusal modelde açığı **tam** hesaplayabiliriz. Kurulum: *n* örnek, sabit girdiler (tasarım matrisi *A* ∈ ℝ*n*×*p*, *p* parametre). Etiketler *y* = *f* + *ε*, burada *f* ∈ ℝ*n* gerçek değerler, *ε* bileşenleri bağımsız, ortalama 0, varyans *σ*². En küçük kareler tahmini *ŷ* = *Hy* ile *H* = *A*(*A*ᵀ*A*)⁻¹*A*ᵀ (şapka matrisi). *H* simetrik ve *H*² = *H* (iz düşüm); ayrıca tr(*H*) = *p*.

![Türetme kartı: 2. Genelleme açığı ve iyimserlik: 2σ²p/n](gorsel/k1-tur-01.png)

*Türetme kartı: Genelleme açığı ve iyimserlik: 2σ²p/n (adımlar numaralı, sonuç kutusu en altta).*

![Genelleme açığı parametre sayısıyla doğrusal artar](gorsel/k1-sek-03.png)

*Şekil 3. Kodda ölçülen genelleme açığı (noktalar, 4000 tekrarın ortalaması) ile 2*σ*²*p*/*n* çizgisi. *n* = 20, *σ* = 0,3, *p* = polinom parametre sayısı.*

#### 3. Bias-variance ayrıştırması: MSE için tam türetme

Bir test noktası *x* alalım. Gerçek model *y* = *f*(*x*) + *ε*, 𝔼[*ε*] = 0, Var(*ε*) = *σ*². Öğrenici, rastgele bir eğitim kümesi 𝒟'den *f̂*𝒟 fonksiyonunu üretir. 𝒟 rastgeledir, bu yüzden *f̂*𝒟(*x*) rastgele bir sayıdır. Test noktasındaki gürültü *ε*, 𝒟'den bağımsızdır. Ortalama tahmin:

![Formül: \bar f(x)=\mathbb E_{\mathcal D}\big[\hat f_{\mathcal D}(x)\big]](gorsel/k1-form-01.png)

Hedef: beklenen kare hata 𝔼𝒟,*ε*[(*y* − *f̂*𝒟(*x*))²]. Burada iki ayrı rastgelelik vardır: (1) eğitim kümesi 𝒟 (eğitim girdileri rastgele örnekleniyorsa onlar ve eğitim etiketlerindeki gürültü; kodumuzda girdiler sabit, yalnız eğitim gürültüsü rastgele); (2) test noktasındaki taze gürültü *ε*. *x* bu adımlarda sabittir. Her beklentinin altına hangi rastgelelik üzerinden alındığını yazıyoruz.

![Türetme kartı: 3. Bias-variance ayrıştırması: MSE için tam türetme](gorsel/k1-tur-02.png)

*Türetme kartı: Bias-variance ayrıştırması: MSE için tam türetme (adımlar numaralı).*

![Formül: \mathbb E_{\mathcal D,\varepsilon}\big[(y-\hat f_{\mathcal D}(x))^2\big]=\underbrace{\big(f(x)-\bar f(x)\big)^2}_{\text{bias}^2}+\underbrace{\mathbb E_{\mathcal D}\big[(\hat f_{\mathcal D}(x)-\bar f(x))^2\big]}_{\text{variance}}+\underbrace{\sigma^2}_{\text{indirgenemez}}](gorsel/k1-form-02.png)

*x* üzerinden (test dağılımına göre) ortalama alırsan her terimin ortalaması kalır; ayrıştırma korunur.

> **Sonuç.** Beklenen test MSE = bias^2 + variance + *σ*². Bias: model ailesinin hedefi temsil edememe hatası. Variance: modelin eğitim kümesine duyarlılığı. *σ*²: etiket gürültüsü; hiçbir model azaltamaz. Ayrıştırma *kare kayıp* için temizdir; çapraz entropi gibi öbür kayıplarda bu kadar temiz bir ayrıştırma yoktur.

**Doğrusal yumuşatıcılarda kesin hesap.** Polinom regresyonda *f̂*(*x*) = *s*(*x*)ᵀ*y* (*y*'nin doğrusal fonksiyonu; *s*(*x*) eğitim girdileri ve *x*'e bağlı sabit vektör). Gürültünün ortalaması 0 olduğundan `f̄(x) = s(x)^T f_eğ` ve Var[*f̂*(*x*)] = *σ*²‖*s*(*x*)‖² (bağımsız gürültülerin doğrusal birleşimi). Bu yüzden kodda bias ve variance Monte Carlo olmadan, *tam* hesaplanır; yine de Monte Carlo ile ayrıştırmayı doğrularız.

#### 4. Model kapasitesi ve klasik U eğrisi

**Kapasite** (capacity), modelin ne kadar çeşitli fonksiyonu temsil edebildiğidir. En basit ölçüsü parametre sayısıdır *p*: derecesi *d* olan polinom *p* = *d* + 1 parametre taşır. (Parametre sayısı her zaman iyi bir ölçü değildir; etkin kapasite normlara, düzenlileştirmeye, eğitim sürecine de bağlıdır. Ama polinom için yeterli.)

Kapasite arttıkça: bias^2 azalır (daha çok fonksiyon temsil edilir); variance artar (daha çok serbestlik gürültüye uyar). Test hatası ikisinin toplamıdır; genellikle bir minimumdan sonra yükselir: **U eğrisi**. Minimumu doğrulama kümesiyle bulursun.

![Polinom derecesine göre eğitim hatası, test hatası, bias² ve variance](gorsel/k1-sek-04.png)

*Şekil 4. Polinom derecesi taraması (kodda, *n* = 20, *σ* = 0,3; dikey eksen logaritmik). Eğitim hatası (mavi) derece arttıkça düşer ve *d* = 19'da 0 olur. Test hatası (turuncu) *d* = 3 civarında 0,11 ile minimumdur, sonra bias^2 (yeşil) sıfıra inerken variance (mor) patlar: *d* = 19'da 10⁶.*

Variance'ın bu kadar patlamasının nedeni: *p* → *n* iken tasarım matrisinin sütunları neredeyse doğrusal bağımlı olur; (*A*ᵀ*A*)⁻¹ çok büyür. Eşit aralıklı noktalarda yüksek dereceli polinomun uçlarda salınması (Runge olgusu) bunu şiddetlendirir. *p* = *n*'de polinom 20 noktayı tam geçer: eğitim hatası 0'dır ama noktalar arası eğri gürültüye göre savrulur.

#### 5. Interpolasyon eşiği

Doğrusal modelde (parametreler üzerinden doğrusal, *F* ∈ ℝ*n*×*p* öznitelik matrisi) *Fθ* = *y* denklemi *n* denklem, *p* bilinmeyendir. *p* ≥ *n* ve *F*'nin rankı *n* ise *her* *y* için tam çözüm vardır: model eğitim verisini, etiketler ne olursa olsun, sıfır hatayla ezberler. *p* = *n* **interpolasyon eşiğidir** (interpolation threshold).

Klasik görüş: eşik civarında test hatası patlar. Bunun nedeni yukarıdaki variance'tır. İzotropik Gaussian öznitelikler (*F*'nin satırları bağımsız 𝒩(0, *I**p*)) ve yalnız gürültüden ibaret etiket için (gerçek katsayı vektörü 0, yani *y* = *ε*, Var(*ε*ᵢ) = *σ*²) fazla risk (indirgenemez *σ*² hariç) 𝔼‖*θ̂*‖² olur: yeni bir test girdisi *u* ∼ 𝒩(0, *I**p*) için 𝔼[(*u*ᵀ*θ̂*)²] = 𝔼[*θ̂*ᵀ*u**u*ᵀ*θ̂*] = 𝔼‖*θ̂*‖². Bilinen sonuçlar:

![Formül: p<n-1:\quad \sigma^2\frac{p}{n-p-1}\qquad\qquad p>n+1:\quad \sigma^2\frac{n}{p-n-1}](gorsel/k1-form-03.png)

Gerekçe (özet): *p* < *n* ise *θ̂* = (*F*ᵀ*F*)⁻¹*F*ᵀ*ε*, 𝔼‖*θ̂*‖² = *σ*² 𝔼 tr[(*F*ᵀ*F*)⁻¹]. *F*ᵀ*F*, *p*×*p* Wishart (*n* serbestlik dereceli) dağılımlıdır ve ters Wishart'ın ortalaması *I*/(*n* − *p* − 1) olduğundan iz *p*/(*n* − *p* − 1) çıkar. *p* > *n* ise *θ̂* = *F*ᵀ(*FF*ᵀ)⁻¹*ε* (en küçük normlu çözüm) ve 𝔼‖*θ̂*‖² = *σ*² 𝔼 tr[(*FF*ᵀ)⁻¹]; *FF*ᵀ bu kez *n*×*n* Wishart (*p* serbestlik dereceli), ters ortalaması *I*/(*p* − *n* − 1), iz *n*/(*p* − *n* − 1). Ters Wishart ortalaması standart bir sonuçtur; burada türetilmedi, kodda sayısal olarak doğrulanır.

İki formülün **simetrisine** bak: *p* = *n*'de payda sıfıra gider (varyans sonsuz); eşiğin iki yanında azalır. *p* > *n* yanında variance, *p* büyüdükçe → 0.

**Kaynak ve sınır.** Hastie ve ark. (2019, Teorem 1) aynı sonucun asimptotik biçimini verir: *n*, *p* → ∞, *γ* = *p*/*n* sabitken variance *γ* < 1 için *σ*²*γ*/(1 − *γ*), *γ* > 1 için *σ*²/(*γ* − 1). Yukarıdaki sonlu örnekli formüller bunlara yakınsar (ör. *p*/(*n* − *p* − 1) → *γ*/(1 − *γ*)). Dikkat: gerçek katsayı vektörü sıfır değilse (normu *r*), *p* > *n* yanında bir de bias terimi gelir: asimptotik olarak *r*²(1 − 1/*γ*). Bu terim *p* büyüdükçe *r*²'ye çıkar; yani bu basit izotropik modelde aşırı parametreleme riski sıfıra indirmez. İkinci inişin gerçekten iyi bir hataya varması, özniteliklerin yapısına bağlıdır (bölüm 7).

> **Sonuç.** Yalnız-gürültü riski: *p* < *n* − 1 için *σ*²*p*/(*n* − *p* − 1); *p* > *n* + 1 için *σ*²*n*/(*p* − *n* − 1). Eşik *p* = *n*'de sonsuz, iki yanda azalır.

![Yalnız-gürültü riski eşiğin iki yanında azalır](gorsel/k1-sek-05.png)

*Şekil 5. Yalnız-gürültü riski (*σ* = 1, *n* = 40). Çizgi: formül (iki parça). Noktalar: kodda 2000 tekrarla ölçüm. Eşik *p* = *n* = 40'ta (kesikli çizgi) risk sonsuza gider; iki yana doğru azalır.*

#### 6. Double descent

Test hatasını model boyutuna göre çizersen klasik beklenti: U. Gözlem (Belkin ve ark. 2019; Nakkiran ve ark. 2019): eşiğin ötesinde test hatası **yeniden düşer**. Ortaya çıkan şekil iki inişli bir eğridir. "Double descent" adını ve "interpolasyon eşiği" kavramını Belkin ve arkadaşları koydu. Rastgele Fourier özniteliklerinde tepeyi öznitelik sayısı örnek sayısına eşit olduğu yerde (*N* = *n*) gösterdiler; aynı şekli rastgele ReLU özniteliklerinde, tek gizli katmanlı ağlarda, rastgele ormanlarda ve boosting'de de buldular. İnterpolasyon çözümleri arasından en küçük normluyu seçtiler; gerekçeleri: küçük norm daha düzgün, dolayısıyla daha "basit" bir fonksiyon demektir (Occam'ın usturası).

![Model boyutuna göre test hatası ve parametre normu: double descent](gorsel/k1-sek-06.png)

*Şekil 6. Rastgele ReLU özniteliklerle regresyon (kodda). *n* = 40 örnek, 40 tekrarın ortancası. Solda test MSE (logaritmik): en küçük normlu çözüm (turuncu) *p* = *n*'de tepe yapar (27,1) ve *p* = 1600'de 0,47'ye iner; klasik minimumdan (1,5) çok daha iyi. Sabit *λ* = 1 ridge (mavi) tepeyi yok eder. Sağda ‖*θ̂*‖ tepede en büyük, sonra küçülür.*

Okuma:

- ***p* < *n* (klasik bölge):** test MSE 4,2'den 1,5'e iner (*p* = 25), sonra variance yüzünden yükselir.
- ***p* = *n*:** tepe. Tek bir interpolasyon çözümü var; gürültüyü tam ezberlemek için büyük bir norm gerekir (‖*θ̂*‖ = 31,3 ile en büyük).
- ***p* > *n*:** sonsuz çözüm var. En küçük normlu olan seçilir; *p* büyüdükçe norm küçülür (31,3 → 0,44) ve test hatası düşer (27,1 → 0,47).
- **Düzenlileştirme tepeyi siler:** *λ* = 1 ridge hiç tepe yapmaz (*p* = 40'ta 0,64). Nakkiran, Venkat, Kakade ve Ma (2020, "Optimal Regularization Can Mitigate Double Descent") en iyi ayarlanmış ℓ₂ düzenlileştirmenin izotropik verili bazı doğrusal regresyon modellerinde test hatasını tekdüze yaptığını ispatladı ve daha genel modellerde (sinir ağları dahil) tepeyi azalttığını deneyle gösterdi. Pratikte derin ağlar çoğu zaman düzenlileştirme, veri artırma ve erken durdurma ile eğitildiği için tepe görünmeyebilir.

**Üç eksen.** Nakkiran ve arkadaşlarının "Deep Double Descent" makalesi aynı olgunun üç biçimini bildirir:

- **Model boyutuna göre** (model-wise): genişlik ya da parametre sayısı arttıkça test hatası klasik U'dan sonra tekrar düşer. Şekil 6.
- **Veri boyutuna göre** (sample-wise): model boyutu sabit, örnek sayısı artarken hata *tepe* yapabilir; yani bir aralıkta daha çok veri hatayı *kötüleştirir*. Tepe, örnek sayısı modelin ezberleme kapasitesine yakın olduğu yerdedir. Şekil 7.
- **Epoch'a göre** (epoch-wise): yeterince büyük bir ağda, özellikle etiketlerde gürültü varsa, test hatası eğitim ilerledikçe önce düşer, sonra yükselir (ağ gürültüyü ezberlemeye başlar), sonra yeniden düşer. Bu gözlem makalede derin ağlarda (evrişimli ağlar ve transformer'lar) bildirilmiştir; kodda NumPy ile yeniden üretmiyoruz.

Makale bunları tek bir **varsayımla** birleştirir. Önce tanım: bir eğitim yönteminin (model, eniyileyici, epoch sayısı birlikte) *etkin model karmaşıklığı* (effective model complexity, EMC), yöntemin *n* örnekte ortalama eğitim hatasını bir *ε* eşiğinin altına indirebildiği en büyük *n*'dir (makale deneylerde *ε* = 0,1 alır ve bu seçimin keyfî olduğunu belirtir). Varsayım üç bölge ayırır: EMC, eğitim örneği sayısından belirgin küçükse (az parametreli) ya da belirgin büyükse (aşırı parametreli) karmaşıklığı artırmak test hatasını düşürür; EMC örnek sayısına yakınsa (kritik bölge) artırmak hatayı yükseltebilir de düşürebilir de. Model boyutu, epoch ve örnek sayısı EMC ile örnek sayısının oranını değiştirdiği için üç biçim de bu varsayıma uyar. Makale bunu açıkça "gayriresmî varsayım" (informal hypothesis) diye adlandırır; kanıtlanmış bir teorem değildir.

Makaleden iki ek gözlem. (1) Tepe, etiket gürültüsü varken belirgindir; gürültüsüz durumda çoğu zaman yalnız bir düzlük görülür. Yazarlar etiket gürültüsünü model yanlış belirlemesinin (misspecification) bir vekili sayar. (2) En iyi noktada erken durdurmayla bu olguların çoğu kaybolur (bir istisna bildirirler: etiket gürültüsüz CIFAR-100'de ResNet'lerde model bazlı tepe yine görülür).

![Örnek sayısına göre test hatası: daha çok veri hatayı kötüleştirebilir](gorsel/k1-sek-07.png)

*Şekil 7. Örnek sayısına göre (kodda, *p* = 40 öznitelik sabit, en küçük normlu çözüm). Tepe *n* = *p* = 40'ta: *n* = 30'dan *n* = 40'a daha çok veri vermek test MSE'yi 2,5'ten 28,5'e çıkarır. *n* arttıkça hata düşer.*

#### 7. Aşırı parametreli model neden genelleyebilir? En küçük normlu çözüm

*p* > *n* iken *Fθ* = *y* sonsuz çözümlüdür. Hangisi bulunur? Doğrusal modelde ve sıfırdan başlayan gradyan inişinde (GD) cevap kesindir; adımlarıyla:

![Türetme kartı: 7. Aşırı parametreli model neden genelleyebilir? En küçük normlu çözüm](gorsel/k1-tur-03.png)

*Türetme kartı: Aşırı parametreli model neden genelleyebilir? En küçük normlu çözüm (adımlar numaralı).*

Aynı çözüm, ridge çözümünün *λ* → 0⁺ sınırıdır: `θ_λ = F^T (FF^T + λI)^(−1) y → F^T (FF^T)^(−1) y`. Yani hiçbir açık düzenlileştirme yazmadan, eniyileme algoritması (GD ve sıfır başlangıç) **örtük düzenlileştirme** (implicit regularization) yapar: sonsuz çözüm arasından en küçük normlusunu seçer. Bu sonuç Hastie ve ark. (2019) Önerme 1'de de verilir: adım boyu yakınsamayı sağlayacak kadar küçükse (Ders 3.3: *η* Hessian (1/*n*)*F*ᵀ*F*'nin en büyük özdeğerine göre küçük), sıfırdan başlayan GD en küçük normlu en küçük kareler çözümüne yakınsar; kanıtın anahtarı burada da bütün iterasyonların satır uzayında kalmasıdır.

Bu, aşırı parametrelenmenin neden yardım edebildiğinin bir kısmıdır: *p* büyüdükçe en küçük normlu interpolasyonun normu küçülür (kodda 31,3 → 0,44). Gürültüyü ezberlemek için gereken "çaba" çok sayıda özniteliğe küçük paylarla dağılır; her öznitelik tahmini az bozar. Bu mekanizma özniteliklerin ve verinin yapısına bağlıdır. Her model ailesinde ve her veride ikinci iniş görülmez; benign (zararsız) aşırı öğrenme, özniteliklerin spektrumuna dair koşullar gerektirir. Derin ağlar için SGD'nin örtük yanlılığı (implicit bias) aktif bir araştırma alanıdır; bu dersin doğrusal sonucu derin ağlarda *kanıtlanmış* bir sonuç değildir, bir sezgidir.

> **Sonuç.** Interpolasyon eşiği *p* = *n*'de tek interpolasyon çözümü gürültüyü büyük normla ezberler: tepe. *p* > *n* iken sıfırdan başlayan GD, interpolasyon çözümleri içinde en küçük normluyu bulur (‖*θ*‖² = ‖*θ*\*‖² + ‖*v*‖²). *p* büyüdükçe bu norm küçülür ve test hatası düşer: ikinci iniş.

### Elle örnek

#### Bias-variance: küçültülmüş ortalama

Gerçek değer *f* = 2 (sabit; tek bir test noktası), gürültü varyansı *σ*² = 1. *n* = 4 bağımsız etiket *y*ᵢ = 2 + *ε*ᵢ örneklenir. Tahmin edici: *f̂* = *c* *ȳ* (*ȳ* = 4 etiketin ortalaması). Aileyi *c* ile tara.

![Türetme kartı: Bias-variance: küçültülmüş ortalama](gorsel/k1-tur-04.png)

*Türetme kartı: Bias-variance: küçültülmüş ortalama (adımlar numaralı).*

Ders: biraz bias eklemek variance'ı daha çok düşürebilir. Düzenlileştirmenin (Konu 2) özü budur.

#### Genelleme açığı

*n* = 20, *σ* = 0,3 (*σ*² = 0,09), *p* = 5 parametre: açık = 2·0,09·5/20 = 0,045. Kodda ölçülen: 0,0455. *p* = 13: 2·0,09·13/20 = 0,117; ölçülen 0,1168.

#### Eşik varyansı

*n* = 40, *σ* = 1: *p* = 20 için 20/19 = 1,053; *p* = 30 için 30/9 = 3,333; *p* = 46 için 40/(46 − 40 − 1) = 8,0; *p* = 80 için 40/39 = 1,026; *p* = 400 için 40/359 = 0,111. İki yan simetrik azalır; en kötü yer eşiktir.

#### En küçük norm: bir denklem, iki bilinmeyen

*F* = [1, 2], *y* = 5; denklem *θ*₁ + 2*θ*₂ = 5.

![Türetme kartı: En küçük norm: bir denklem, iki bilinmeyen](gorsel/k1-tur-05.png)

*Türetme kartı: En küçük norm: bir denklem, iki bilinmeyen (adımlar numaralı).*

### Kod: sıfırdan

NumPy kodu sekiz iş yapar: (1) veri sızıntısının büyüklüğünü ölçer; (2) polinom derece taraması ile bias^2, variance ve eğitim/test hatasını *tam* hesaplar (U eğrisi); (3) ayrıştırmayı Monte Carlo ile doğrular; (4) genelleme açığını 2*σ*²*p*/*n* ile karşılaştırır; (5) elle örnekteki küçültülmüş ortalamayı doğrular; (6) GD'nin en küçük normlu çözüme gittiğini gösterir; (7) rastgele özniteliklerle model boyutuna göre double descent ve ridge karşılaştırması; (8) yalnız-gürültü riski formüllerini ve örnek sayısına göre eğriyi doğrular.

```
import numpy as np
rng = np.random.default_rng(0)

# ============ 1) Veri sızıntısı: etiketler rastgele, öznitelik seçimi nerede yapılıyor? ============
def sizinti_deneyi(n=100, p=2000, k=10, tekrar=200):
    sizintili, temiz = [], []
    for _ in range(tekrar):
        X = rng.normal(size=(n, p)); y = rng.choice([-1.0, 1.0], n)     # etiket rastgele: öğrenilecek bilgi YOK
        e, t = slice(0, n // 2), slice(n // 2, n)                         # ilk yarı eğitim, ikinci yarı test
        for hepsi, kayit in ((True, sizintili), (False, temiz)):
            # k özniteliği, etiketle |korelasyonuna| göre seç
            kor = np.abs(X.T @ y) if hepsi else np.abs(X[e].T @ y[e])     # hepsi=True: TEST etiketleri de görülür
            sec = np.argsort(kor)[-k:]
            w = np.linalg.lstsq(X[e][:, sec], y[e], rcond=None)[0]        # yalnız eğitimle öğren
            kayit.append(np.mean(np.sign(X[t][:, sec] @ w) == y[t]))
    return np.mean(sizintili), np.mean(temiz)
a_siz, a_tem = sizinti_deneyi()
print("Rastgele etiket, 2000 öznitelik, 50 eğitim + 50 test; şans = 0,50")
print("  seçim tüm veriyle (SIZINTI): test doğruluğu %.3f" % a_siz)
print("  seçim yalnız eğitimle (DOĞRU): test doğruluğu %.3f" % a_tem)

# ============ 2) Polinom regresyonu: sabit tasarım, tam bias-variance ============
f = lambda x: np.sin(2 * np.pi * x)                  # gerçek fonksiyon
n, sig = 20, 0.3                                     # 20 eğitim noktası, gürültü std 0,3
xe = np.linspace(0.02, 0.98, n)                      # eğitim noktaları (sabit)
xt = np.linspace(0, 1, 200)                          # test ızgarası
tasarim = lambda x, d: np.polynomial.chebyshev.chebvander(2 * x - 1, d)   # Chebyshev tabanı: sayısal kararlılık

def analiz(d):
    A = tasarim(xe, d); P = np.linalg.pinv(A)        # En küçük kareler: theta = P y
    S = tasarim(xt, d) @ P                           # tahmin: fhat(xt) = S y  (y'nin doğrusal fonksiyonu)
    fbar = S @ f(xe)                                 # E[fhat]: gürültünün ortalaması sıfır olduğundan kesin
    bias2 = np.mean((f(xt) - fbar) ** 2)             # bias^2 (test ızgarası üzerinde ortalama)
    var = sig ** 2 * np.mean((S ** 2).sum(axis=1))   # Var[fhat(x)] = sigma^2 * ||S_x||^2
    H = A @ P                                        # şapka matrisi: yhat = H y; iz(H) = p
    egitim = (np.sum(((np.eye(n) - H) @ f(xe)) ** 2) + sig ** 2 * (n - np.trace(H))) / n   # beklenen eğitim MSE
    return bias2, var, egitim, np.trace(H)

print("\nPolinom derecesi taraması (n=20, sigma=0,3, sigma^2=%.2f)" % sig ** 2)
print("derece   p   eğitim MSE   bias^2     varyans     test = bias^2+var+sigma^2")
tablo = {}
for d in (0, 1, 2, 3, 4, 5, 7, 9, 11, 13, 15, 17, 19):
    b2, v, eg, p = analiz(d); tablo[d] = (b2, v, eg, b2 + v + sig ** 2)
    print("%5d  %3d  %10.4f  %8.4f  %10.4f  %12.4f" % (d, round(p), eg, b2, v, b2 + v + sig ** 2))

# Monte Carlo ile ayrıştırmayı doğrula: taze etiketlerle ölçülen hata = bias^2 + var + sigma^2 ?
print("\nMonte Carlo doğrulaması (3000 veri kümesi): ölçülen test MSE  vs  bias^2+var+sigma^2")
for d in (1, 3, 9):
    A = tasarim(xe, d); S = tasarim(xt, d) @ np.linalg.pinv(A); hatalar = []
    for _ in range(3000):
        y = f(xe) + sig * rng.normal(size=n)                          # yeni eğitim kümesi
        ynew = f(xt) + sig * rng.normal(size=len(xt))                 # test noktalarında taze gürültülü etiketler
        hatalar.append(np.mean((ynew - S @ y) ** 2))
    print("  derece %d: ölçülen %.4f  | formül %.4f" % (d, np.mean(hatalar), tablo[d][3]))

# ============ 3) Genelleme açığı: beklenen (test - eğitim) = 2 sigma^2 p / n ============
print("\nGenelleme açığı (aynı x'lerde taze etiket): ölçülen vs 2*sigma^2*p/n")
acik = {}
for d in (0, 1, 2, 4, 6, 8, 10, 12):
    A = tasarim(xe, d); H = A @ np.linalg.pinv(A); p = d + 1; farklar = []
    for _ in range(4000):
        y = f(xe) + sig * rng.normal(size=n); yh = H @ y
        yt = f(xe) + sig * rng.normal(size=n)
        farklar.append(np.mean((yt - yh) ** 2) - np.mean((y - yh) ** 2))
    acik[p] = np.mean(farklar)
    print("  p=%2d: ölçülen %.4f | 2*sigma^2*p/n = %.4f" % (p, acik[p], 2 * sig ** 2 * p / n))

# ============ 4) Elle örneğin Monte Carlo doğrulaması: küçültülmüş ortalama ============
fx, s2, m = 2.0, 1.0, 4                                               # gerçek değer 2, gürültü varyansı 1, 4 örnek
print("\nKüçültülmüş ortalama c*ybar (n=4, f=2, sigma^2=1): beklenen kare hata")
for c in (1.0, 0.9, 0.8, 4 / 4.25):
    ybar = (fx + rng.normal(size=(400000, m))).mean(axis=1)           # ortalamalar
    ynew = fx + rng.normal(size=400000)                               # taze etiket
    kuram = (c * fx - fx) ** 2 + c ** 2 * s2 / m + s2
    print("  c=%.4f  ölçülen %.4f | bias^2 %.4f + var %.4f + sigma^2 1 = %.4f" % (
        c, np.mean((ynew - c * ybar) ** 2), (c * fx - fx) ** 2, c ** 2 * s2 / m, kuram))

# ============ 5) Örtük düzenlileştirme: sıfırdan başlayan GD en küçük normlu çözüme gider ============
Xa = rng.normal(size=(5, 20)); ya = rng.normal(size=5)                # 5 denklem, 20 bilinmeyen
th = np.zeros(20)
for _ in range(20000): th -= 0.01 * Xa.T @ (Xa @ th - ya) / 5          # düz gradyan inişi, theta0 = 0
th_mn = np.linalg.pinv(Xa) @ ya                                       # en küçük normlu çözüm
v = np.linalg.svd(Xa)[2][5:].T @ rng.normal(size=15)                  # sıfır uzayından rastgele yön (X v = 0)
print("\nGD (sıfırdan) ile pinv çözümü farkı: %.1e ; ikisi de interpole ediyor: %s" % (
    np.abs(th - th_mn).max(), np.allclose(Xa @ th, ya, atol=1e-8)))
print("başka bir interpolasyon th_mn + v: Xθ=y sağlanıyor: %s ; ||th_mn||^2=%.3f, ||th_mn+v||^2=%.3f = ||th_mn||^2 + ||v||^2 (%.3f)" % (
    np.allclose(Xa @ (th_mn + v), ya), th_mn @ th_mn, (th_mn + v) @ (th_mn + v), th_mn @ th_mn + v @ v))

# ============ 6) Double descent: rastgele öznitelikler, model boyutu p ============
din, sig2 = 8, 0.3
a_ = rng.normal(size=din); a_ /= np.linalg.norm(a_); b_ = rng.normal(size=din); b_ /= np.linalg.norm(b_)
hedef = lambda X: 2 * (X @ a_) + 0.5 * np.sin(2 * (X @ b_))          # gerçek fonksiyon (gürültüsüz)

def rf_hata(n_, p, lam=0.0, tekrar=40):
    """n_ eğitim örneği, p rastgele ReLU özniteliği. lam=0: en küçük normlu (ridgeless). Ortanca test MSE ve norm."""
    hata, nrm = [], []
    for _ in range(tekrar):
        Xe = rng.normal(size=(n_, din)); ye = hedef(Xe) + sig2 * rng.normal(size=n_)
        Wr = rng.normal(size=(din, p)) / np.sqrt(din); br = 0.5 * rng.normal(size=p)
        Fe = np.maximum(Xe @ Wr + br, 0)                              # eğitim öznitelikleri (n_ x p)
        Xs = rng.normal(size=(1000, din)); Fs = np.maximum(Xs @ Wr + br, 0)
        if lam == 0: th_ = np.linalg.pinv(Fe) @ ye                    # en küçük normlu en küçük kareler
        elif p > n_: th_ = Fe.T @ np.linalg.solve(Fe @ Fe.T + lam * np.eye(n_), ye)       # ridge (ikil biçim)
        else: th_ = np.linalg.solve(Fe.T @ Fe + lam * np.eye(p), Fe.T @ ye)               # ridge (birincil biçim)
        hata.append(np.mean((Fs @ th_ - hedef(Xs)) ** 2) + sig2 ** 2)                       # test MSE (gürültü dahil)
        nrm.append(np.linalg.norm(th_))
    return np.median(hata), np.median(nrm)

NTR = 40
ps = [2, 5, 10, 15, 20, 25, 30, 35, 38, 40, 42, 45, 50, 60, 80, 120, 200, 400, 800, 1600]
dd = []
print("\nDouble descent (model boyutuna göre): n=40 eğitim örneği; 40 tekrarın ortancası")
print("    p   test MSE (ridgeless)   ||theta||   test MSE (ridge, lam=1)")
for p in ps:
    h0, nr = rf_hata(NTR, p); h1, _ = rf_hata(NTR, p, lam=1.0)
    dd.append((p, h0, nr, h1))
    print("%5d   %18.3f   %9.2f   %14.3f" % (p, h0, nr, h1))

# ============ 7) Varyans: sigma^2 p/(n-p-1)  ve  sigma^2 n/(p-n-1) ============
def varyans_olc(n_, p, tekrar=2000):
    """gerçek katsayı 0: y yalnız gürültü; test riski = sigma^2 ||theta_hat||^2  (izotropik Gaussian öznitelik)."""
    r = []
    for _ in range(tekrar):
        X = rng.normal(size=(n_, p)); y = rng.normal(size=n_)         # sigma = 1
        if p < n_:                                                     # tam sütun rankı: theta = (X'X)^-1 X'y
            th_ = np.linalg.solve(X.T @ X, X.T @ y)
        else:                                                          # en küçük normlu: theta = X'(XX')^-1 y
            th_ = X.T @ np.linalg.solve(X @ X.T, y)
        r.append(th_ @ th_)
    return np.mean(r)
print("\nYalnız-gürültü riski (sigma=1, n=40): ölçülen | formül")
vp = [5, 10, 20, 30, 34, 46, 50, 60, 80, 120, 200, 400]
var_olc = []
for p in vp:
    formul = p / (NTR - p - 1) if p < NTR else NTR / (p - NTR - 1)
    var_olc.append(varyans_olc(NTR, p))
    print("  p=%3d  ölçülen %.3f | formül %.3f" % (p, var_olc[-1], formul))

# ============ 8) Veri boyutuna göre: p=40 sabit, n değişir ============
print("\nÖrnek sayısına göre (p=40 öznitelik sabit, ridgeless): n ve ortanca test MSE")
nler = [10, 20, 30, 35, 40, 45, 50, 60, 80, 120, 200, 400]
sw = []
for n_ in nler:
    h, _ = rf_hata(n_, 40); sw.append((n_, h)); print("  n=%3d  test MSE %.3f" % (n_, h))
```

Beklenen çıktı (bu makinede gerçekten çalıştırıldı, yaklaşık 8 saniye; sayılar tohuma bağlıdır):

```
Rastgele etiket, 2000 öznitelik, 50 eğitim + 50 test; şans = 0,50
  seçim tüm veriyle (SIZINTI): test doğruluğu 0.784
  seçim yalnız eğitimle (DOĞRU): test doğruluğu 0.497

Polinom derecesi taraması (n=20, sigma=0,3, sigma^2=0.09)
derece   p   eğitim MSE   bias^2     varyans     test = bias^2+var+sigma^2
    0    1      0.5802    0.4975      0.0045        0.5920
    1    2      0.2813    0.1996      0.0090        0.2986
    2    3      0.2768    0.1996      0.0134        0.3031
    3    4      0.0763    0.0046      0.0179        0.1125
    4    5      0.0718    0.0046      0.0226        0.1172
    5    6      0.0630    0.0000      0.0275        0.1175
    7    8      0.0540    0.0000      0.0390        0.1290
    9   10      0.0450    0.0000      0.0586        0.1486
   11   12      0.0360    0.0000      0.1314        0.2214
   13   14      0.0270    0.0000      0.9099        0.9999
   15   16      0.0180    0.0000     22.5356       22.6256
   17   18      0.0090    0.0000   1829.8432     1829.9332
   19   20     -0.0000    0.0000  1049719.4539  1049719.5439

Monte Carlo doğrulaması (3000 veri kümesi): ölçülen test MSE  vs  bias^2+var+sigma^2
  derece 1: ölçülen 0.2982  | formül 0.2986
  derece 3: ölçülen 0.1124  | formül 0.1125
  derece 9: ölçülen 0.1484  | formül 0.1486

Genelleme açığı (aynı x'lerde taze etiket): ölçülen vs 2*sigma^2*p/n
  p= 1: ölçülen 0.0093 | 2*sigma^2*p/n = 0.0090
  p= 2: ölçülen 0.0143 | 2*sigma^2*p/n = 0.0180
  p= 3: ölçülen 0.0284 | 2*sigma^2*p/n = 0.0270
  p= 5: ölçülen 0.0455 | 2*sigma^2*p/n = 0.0450
  p= 7: ölçülen 0.0641 | 2*sigma^2*p/n = 0.0630
  p= 9: ölçülen 0.0804 | 2*sigma^2*p/n = 0.0810
  p=11: ölçülen 0.0985 | 2*sigma^2*p/n = 0.0990
  p=13: ölçülen 0.1168 | 2*sigma^2*p/n = 0.1170

Küçültülmüş ortalama c*ybar (n=4, f=2, sigma^2=1): beklenen kare hata
  c=1.0000  ölçülen 1.2548 | bias^2 0.0000 + var 0.2500 + sigma^2 1 = 1.2500
  c=0.9000  ölçülen 1.2434 | bias^2 0.0400 + var 0.2025 + sigma^2 1 = 1.2425
  c=0.8000  ölçülen 1.3196 | bias^2 0.1600 + var 0.1600 + sigma^2 1 = 1.3200
  c=0.9412  ölçülen 1.2329 | bias^2 0.0138 + var 0.2215 + sigma^2 1 = 1.2353

GD (sıfırdan) ile pinv çözümü farkı: 1.6e-15 ; ikisi de interpole ediyor: True
başka bir interpolasyon th_mn + v: Xθ=y sağlanıyor: True ; ||th_mn||^2=0.593, ||th_mn+v||^2=17.011 = ||th_mn||^2 + ||v||^2 (17.011)

Double descent (model boyutuna göre): n=40 eğitim örneği; 40 tekrarın ortancası
    p   test MSE (ridgeless)   ||theta||   test MSE (ridge, lam=1)
    2                4.245        1.40            4.217
    5                3.604        2.83            3.575
   10                2.662        4.51            2.397
   15                1.989        4.96            1.594
   20                1.575        5.31            1.114
   25                1.519        5.25            0.940
   30                2.259        7.37            0.725
   35                3.641        9.71            0.789
   38                6.785       15.02            0.699
   40               27.139       31.31            0.641
   42                6.444       14.42            0.575
   45                3.224        9.17            0.612
   50                1.946        6.83            0.620
   60                1.282        4.52            0.522
   80                0.846        3.27            0.482
  120                0.678        2.14            0.466
  200                0.573        1.46            0.430
  400                0.498        0.96            0.448
  800                0.467        0.65            0.469
 1600                0.470        0.44            0.440

Yalnız-gürültü riski (sigma=1, n=40): ölçülen | formül
  p=  5  ölçülen 0.145 | formül 0.147
  p= 10  ölçülen 0.338 | formül 0.345
  p= 20  ölçülen 1.047 | formül 1.053
  p= 30  ölçülen 3.325 | formül 3.333
  p= 34  ölçülen 6.802 | formül 6.800
  p= 46  ölçülen 8.240 | formül 8.000
  p= 50  ölçülen 4.425 | formül 4.444
  p= 60  ölçülen 2.121 | formül 2.105
  p= 80  ölçülen 1.036 | formül 1.026
  p=120  ölçülen 0.512 | formül 0.506
  p=200  ölçülen 0.252 | formül 0.252
  p=400  ölçülen 0.111 | formül 0.111

Örnek sayısına göre (p=40 öznitelik sabit, ridgeless): n ve ortanca test MSE
  n= 10  test MSE 1.642
  n= 20  test MSE 1.332
  n= 30  test MSE 2.450
  n= 35  test MSE 3.285
  n= 40  test MSE 28.532
  n= 45  test MSE 3.943
  n= 50  test MSE 2.029
  n= 60  test MSE 1.102
  n= 80  test MSE 0.723
  n=120  test MSE 0.562
  n=200  test MSE 0.433
  n=400  test MSE 0.375
```

Çıktıyı oku:

- **Sızıntı:** etiketler rastgele olduğu hâlde sızıntılı seçim %78,4 doğruluk verir; doğru yöntem %49,7 (şans).
- **U eğrisi:** test hatası *d* = 3'te 0,1125 ile en küçük; *d* = 5'te 0,1175; *d* = 13'te 1,0; *d* = 19'da 10⁶. Eğitim hatası *d* = 19'da 0. Bias^2 *d* ≥ 5'te ≈ 0; büyüyen yalnız variance.
- **Doğrulama:** Monte Carlo test MSE ile bias^2+var+*σ*² dört hane uyuşuyor (0,2982 / 0,2986; 0,1124 / 0,1125; 0,1484 / 0,1486).
- **Açık:** 2*σ*²*p*/*n* ile ölçülen yakın (ör. *p* = 5: 0,0455 / 0,0450).
- **GD ve en küçük norm:** fark 10⁻¹⁵; ‖*θ*\* + *v*‖² = 17,011 = ‖*θ*\*‖² + ‖*v*‖².
- **Double descent:** ridgeless ortanca test MSE *p* = 25'te 1,52 (klasik minimum), *p* = 40'ta 27,1 (tepe), *p* = 1600'de 0,47. ‖*θ̂*‖ tepede 31,3, sonra 0,44'e iner. *λ* = 1 ridge tepesiz: *p* = 40'ta 0,64.
- **Eşik varyansı:** ölçüm ile formül %1-3 içinde uyuşur (ör. *p* = 46: 8,24 / 8,00; eşiğe yakın bölgede ağır kuyruk yüzünden ölçüm gürültülüdür).
- **Örnek sayısı:** *p* = 40 için *n* = 30'da 2,5; *n* = 40'ta 28,5; *n* = 400'de 0,38.

Not: double descent tablosu 40 tekrarın *ortancasıdır*. Ortalama, eşik civarında ağır kuyruk yüzünden çok oynak olur. Bu küçük deney yönü gösterir, kanıtlamaz.

#### PyTorch ile bölme iskeleti

```
import torch
from torch.utils.data import random_split

# n örnekli bir Dataset (veri) için 70/15/15 bölme; tohum sabit ki bölme tekrarlanabilir olsun
n = len(veri)
n_egit, n_dog = int(0.70 * n), int(0.15 * n)
n_test = n - n_egit - n_dog
g = torch.Generator().manual_seed(0)
egit, dogrulama, test = random_split(veri, [n_egit, n_dog, n_test], generator=g)

# Dikkat: aynı hastanın / videonun örnekleri varsa önce HASTAYA göre böl, sonra örneklere dağıt.
# Normalizasyon ortalaması/std'si YALNIZ egit kümesinden hesaplanır; dogrulama ve test'e bu değerler uygulanır.
```

Bu kod bu makinede çalıştırıldı (PyTorch 2.15, CPU; `veri` yerine 1000 elemanlı bir liste verildi): bölme boyutları 700/150/150, aynı tohumla aynı bölme çıkar. `int()` kesmesi nedeniyle `n_test` kalanı alır (ör. n=103 için 72/15/16). Ayrıca dersteki en küçük normlu çözüm (`pinv`, ikil biçim, ridge'in *λ* → 0 sınırı) ve ridge'in birincil ile ikil biçimleri `torch.linalg` ile 10⁻¹¹ altında örtüşür.

### Sık yapılan hatalar

**Hata 1: Test kümesiyle karar vermek.** Belirti: test doğruluğu yüksek, gerçek kullanımda düşük. Neden: hiperparametreyi ya da modeli test sonucuna bakarak seçtin; test kümesi doğrulama kümesine dönüştü. Düzeltme: kararları doğrulama kümesiyle ver; test'i en sonda bir kez ölç.

**Hata 2: Önişlemeyi bölmeden önce yapmak.** Belirti: normalizasyon, öznitelik seçimi ya da PCA tüm veriyle yapılmış. Neden: test verisinin istatistiği eğitime sızar (kodda: %78,4). Düzeltme: önişlem parametrelerini yalnız eğitim kümesinden öğren; öbürlerine uygula.

**Hata 3: Aynı kaynağın örneklerini bölmelere dağıtmak.** Belirti: doğrulama doğruluğu şüpheli derecede yüksek. Neden: aynı hastanın, videonun ya da görüntünün kopyaları hem eğitimde hem doğrulamada. Düzeltme: kaynağa (hasta, video, oturum) göre grupla; grupları bölmelere ata.

**Hata 4: Eğitim hatası sıfır = aşırı öğrenme sanmak.** Belirti: "eğitim kaybı 0, demek ki bozuk". Neden: aşırı parametreli modelde sıfır eğitim hatası olağandır ve test hatası yine düşük olabilir (double descent). Ölçüt eğitim hatası değil, açık ve doğrulama hatasıdır.

**Hata 5: Tek tohumla yorum yapmak.** Belirti: bir koşuda U, ötekinde zikzak. Neden: variance'ın kendisi rastgeledir; eşik civarında kuyruklar ağırdır. Düzeltme: birden çok tohumun ortancasını ya da ortalama ve std'sini raporla (Ders 3.6).

**Hata 6: Küçük doğrulama kümesine uyum.** Belirti: yüzlerce deneme sonunda doğrulama hatası iyi, test kötü. Neden: çok sayıda karar doğrulama kümesine ince bir aşırı uyum yaratır. Düzeltme: doğrulama kümesini büyüt, deneme sayısını sınırla, gerekirse çapraz doğrulama kullan.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *n* = 50 örnek, *p* = 10 parametreli doğrusal model, gürültü varyansı *σ*² = 0,04. Sabit tasarımda beklenen genelleme açığı (test − eğitim) kaçtır?

a) 0,008

b) 0,040

c) 0,016

d) 0,080

**Soru 2.** Bir noktada bias^2 = 0,04, variance = 0,09, *σ*² = 0,25. Beklenen test MSE kaçtır?

a) 0,13

b) 0,38

c) 0,29

d) 0,34

**Soru 3.** *n* = 40 örnekle *p* öznitelikli en küçük normlu doğrusal regresyonda test hatası hangi *p*'de tepe yapar?

a) *p* = 20: modelin yarı boyutunda

b) *p* = 80: veri sayısının iki katında

c) *p* = 1: en küçük ve en basit modelde

d) *p* = 40: öznitelik sayısı örnek sayısına eşit

**Soru 4.** Etiketlerle korelasyona göre en iyi 10 özniteliği *tüm veriyle* seçip sonra eğitim/test bölüyorsun. Etiketler rastgele ise ne beklersin?

a) Test doğruluğu şanstan belirgin yüksek çıkar; sızıntı var

b) Test doğruluğu şans düzeyinde (0,5) kalır; seçim zararsızdır

c) Test doğruluğu şanstan düşük çıkar; seçilen öznitelikler yanıltır

d) Eğitim doğruluğu yükselir ama test doğruluğu etkilenmez

**Soru 5.** Aşırı parametreli doğrusal modelde, sıfırdan başlayan GD hangi interpolasyon çözümüne yakınsar?

a) Başlangıca en uzak olana, çünkü gradyan hep büyük kalır

b) Rastgele birine; ilklendirmeden bağımsız tek çözüm yoktur

c) En küçük ℓ₂ normluya; gradyan satır uzayında kalır

d) En seyrek (ℓ₁ en küçük) olana; GD seyrekliği tercih eder

### Kendin yap

1. **Kaynağa bakmadan yaz.** *n* = 20 eşit aralıklı nokta, *f* = sin 2*πx*, *σ* = 0,3 ile polinom derece taraması yap: *d* = 0..19 için en küçük kareler (`np.polynomial.chebyshev.chebvander` + `np.linalg.pinv`), eğitim MSE'si ve bias^2/variance'ı doğrusal yumuşatıcı formülüyle hesapla. Beklenen: test (=bias^2+var+*σ*²) *d* = 3 civarında 0,11 ile en küçük; *d* = 19'da eğitim MSE'si 0 ve test ∼ 10⁶.
2. **Bozup ölç.** Gürültüyü *σ* ∈ {0,1, 0,3, 0,6} ve örnek sayısını *n* ∈ {20, 60} yaparak U'nun minimum derecesinin nasıl kaydığını ölç. Beklenen: gürültü arttıkça en iyi derece küçülür (variance baskın); *n* arttıkça en iyi derece büyür (daha karmaşık model desteklenir). Bu makinede ölçülen (Chebyshev, tam bias-variance): *n* = 20 için *σ* = 0,1; 0,3; 0,6 → *d* = 5; 3; 3; *n* = 60 için 5; 5; 3. Eğilim zayıf monotondur (bazı hücrelerde eşit). Sonuçları bir tabloya yaz.
3. **Medium yazısı.** Başlık önerisi: "Test hatası neden iki kez düşer? Double descent'i sıfırdan yeniden üretmek". Üç şekil fikri: (1) Şekil 1 gibi üç panelli sekiz eğri (bias, denge, variance); (2) U eğrisinin bias^2 ve variance bileşenleriyle çizimi (logaritmik eksen); (3) kendi ölçümünle double descent eğrisi ve yanında ‖*θ̂*‖ (norm) paneli.

## Konu 2: Düzenlileştirme: L2, dropout, label smoothing, early stopping

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 1).** MSE için beklenen test hatası hangi üç terimin toplamıdır? Kapasite artınca hangisi düşer, hangisi artar?

**Soru 2 (Ders 3.3).** SGD'de L2 cezası ile ağırlık sönümü neden eşdeğerdir, Adam'da neden değildir?

**Soru 3 (Ders 3.2).** Softmax ve çapraz entropi birleşince logit gradyanı nedir? Hedef bir olasılık dağılımı ise (one-hot değilse) sonuç değişir mi?

### Neden gerekli

Konu 1'de gördün: yeterince büyük bir sinir ağı (neural network) eğitim kümesini ezberler. Eğitim kaybı (loss) sıfıra iner, doğrulama kaybı yükselir. Aradaki fark genelleme açığıdır (generalization gap).

Düzenlileştirme (regularization), bu açığı kapatmak için öğrenmeyi kısıtlayan her değişikliğe verilen addır. Eğitim kaybı biraz kötüleşir; test kaybı iyileşir. Bu dersin dört aracı:

- **Norm cezası (L2, L1):** ağırlıklar (weight) küçük kalsın.
- **Dropout:** eğitimde birimleri rastgele sustur; ağ tek bir birime yaslanamasın.
- **Label smoothing:** hedefi sertlikten çıkar; ağ aşırı güvenli olmasın.
- **Early stopping:** doğrulama kaybı kötüleşmeye başlayınca eğitimi kes.

Veri artırma (data augmentation) beşinci araçtır; Konu 3'te ayrı işlenir.

Her aracın tek bir sayısı vardır (λ, dropout oranı, ε, sabır) ve doğru değeri sana kimse söylemez. Bu ders hem formülleri türetir hem de değeri nasıl seçeceğini gösterir.

### Sezgi

#### L2 ve L1: kısıt bölgesi görüşü

Cezalı problemi, eşdeğer bir kısıtlı problem gibi düşünebilirsin: "kaybı en aza indir, ama ağırlık vektörü şu bölgenin içinde kalsın". L2 için bölge bir daire (küre), L1 için bir baklava (köşeleri eksenler üzerinde). Kayıp yüzeyinin eş-yükselti çizgileri elips olur. Çözüm, elipsin bölgeye ilk değdiği noktadır.

Baklavanın köşeleri eksenlerdedir. Elips çoğu zaman köşeye değer; köşede bir bileşen tam sıfırdır. Daire için böyle ayrıcalıklı nokta yoktur; bileşenler küçülür ama sıfır olmaz. Şekil 1 bunu gerçek bir ikinci dereceden kayıpla gösterir.

![L2 dairesi ve L1 baklavası ile kayıp elipsinin değme noktaları](gorsel/k2-sek-01.png)

*Şekil 1. Aynı kayıp (H = [[1; 0,5]; [0,5; 1]], w\* = (2; 0,5)) ve aynı yarıçap (1). L2'de çözüm (0.89; 0.46), iki bileşen de sıfırdan farklı. L1'de çözüm (1; 0): elips baklavaya köşede değiyor ve w₂ tam sıfır. Çözümler çevre üzerinde sayısal aramayla bulundu.*

#### Dropout: her adımda başka bir alt ağ

Dropout, eğitimde her adımda her birimi *p* olasılıkla susturur; birim *q* = 1 − *p* olasılıkla tutulur. Susan birimin çıktısı sıfır olur; bağlantıları o adımda yok sayılır. Her adım, aynı ağırlıkları paylaşan farklı bir "ince" ağı eğitir. Çıkarımda (inference) bütün birimler açıktır.

![Dropout eğitimde bazı gizli birimleri susturur, çıkarımda hepsini açar](gorsel/k2-sek-02.png)

*Şekil 2. Orta katmanda dropout. Eğitimde (solda) 2. ve 4. birim bu adımda susturuldu: bağlantıları yok sayılır. Çıkarımda (sağda) bütün birimler açık ve çıktı ölçeklenmez.*

Bir birim komşularının varlığına güvenemez. Bu, birimlerin birlikte uyum sağlayıp ezberlemesini (co-adaptation) zorlaştırır.

#### Label smoothing: hedefi yumuşat

One-hot hedefle çapraz entropiyi sıfıra indirmek için doğru sınıfın olasılığı 1'e, yani logit farkı sonsuza gitmelidir. Ağ logit'leri büyütmeye devam eder; aşırı güvenli olur. Label smoothing hedefi (0,92; 0,02; …) gibi bir dağılıma çevirir. Hedefe ulaşmak için sonlu logit farkı yeter.

#### Early stopping: zaman da bir düzenlileştiricidir

Gradyan inişi (gradient descent) sıfırdan başlar. Başta büyük eğrilikli (öğrenmesi kolay) yönler, sonra küçük eğrilikli (gürültüye yakın) yönler öğrenilir. Eğitimi erken kesersen ağırlıklar sıfıra yakın kalır. Bu, L2 ile benzer bir etkidir (bu derste ikinci dereceden kayıp için yaklaşık olarak gösterilir).

### Matematik: adım adım

#### 1. L2 cezası = Gauss önseli ile MAP

Simgeler: *D* veri kümesi, *w* ağırlık vektörü, *N* örnek sayısı. Bayes kuralı ile ağırlıkların sonsal (posterior) dağılımı:

![Formül: p(w \mid D) = \frac{p(D \mid w)\,p(w)}{p(D)}](gorsel/k2-form-01.png)

*p*(*D* | *w*) olabilirlik (likelihood), *p*(*w*) önsel (prior), *p*(*D*) *w*'dan bağımsız bir sabittir. En büyük sonsal (maximum a posteriori, MAP) tahmin, sonsalı en büyük yapan *w*'dır. Logaritma monoton olduğu için log sonsalı büyütmek aynıdır:

![Formül: \hat w_{\text{MAP}} = \arg\max_w \big[\ln p(D\mid w) + \ln p(w)\big] = \arg\min_w \big[-\ln p(D\mid w) - \ln p(w)\big]](gorsel/k2-form-02.png)

Birinci terim Ders 3.1'deki negatif log-olabilirliktir. İkinci terim önsele bağlıdır. Her ağırlığın birbirinden bağımsız ve sıfır ortalamalı Gauss önseline sahip olduğunu varsay: *w**j* ∼ 𝒩(0, *σ**w*²), yani `σ_w^2` önselin varyansı.

![Türetme kartı: 1. L2 cezası = Gauss önseli ile MAP](gorsel/k2-tur-01.png)

*Türetme kartı: L2 cezası = Gauss önseli ile MAP (adımlar numaralı, sonuç kutusu en altta).*

Şekil 3, iki önseli ve negatif logaritmalarını (ceza eğrilerini) yan yana gösterir.

![Gauss ve Laplace önsel yoğunlukları ve negatif logaritmaları](gorsel/k2-sek-03.png)

*Şekil 3. Solda eşit varyanslı (1) iki önsel: Laplace sıfırda sivri, uçlarda ağır kuyruklu. Sağda negatif logaritmaları (sabit çıkarılmış): Gauss parabol, Laplace V biçimi (b = 1/√2). V'nin sıfırdaki köşesi L1'in seyreklik üretmesinin nedeni.*

#### 2. L1 cezası = Laplace önseli ve seyreklik

Laplace önseli: *p*(*w*ⱼ) = (1/2*b*) exp(−(|*w*ⱼ|/*b*)), *b* ölçek parametresi.

![Türetme kartı: 2. L1 cezası = Laplace önseli ve seyreklik](gorsel/k2-tur-02.png)

*Türetme kartı: L1 cezası = Laplace önseli ve seyreklik (adımlar numaralı).*

**Neden sıfır çıkar?** Önce en basit durumu al: tek ağırlık, tek sayı *a* (en küçük kareler çözümü). Problem:

![Formül: \min_w\ \tfrac12 (w-a)^2 + \lambda\,|w|](gorsel/k2-form-03.png)

![Türetme kartı: 2. L1 cezası = Laplace önseli ve seyreklik](gorsel/k2-tur-03.png)

*Türetme kartı: L1 cezası = Laplace önseli ve seyreklik (adımlar numaralı).*

**Çok boyutlu durum.** Tasarım matrisi *X* ortonormal sütunlara sahipse (*X*ᵀ*X* = *I*) problem bileşenlere ayrılır. *w*ₒₗₛ = *X*ᵀ*y* en küçük kareler çözümü olsun.

![Türetme kartı: 2. L1 cezası = Laplace önseli ve seyreklik](gorsel/k2-tur-04.png)

*Türetme kartı: L1 cezası = Laplace önseli ve seyreklik (adımlar numaralı).*

Gradyan açısından: L2'nin gradyanı *λw*, sıfıra yaklaştıkça küçülür; çekim zayıflar ve ağırlık sıfıra asimptotik yaklaşır. L1'in gradyanı *λ* sign(*w*), büyüklüğü sabittir; ağırlığı sıfıra kadar iter.

**Derin ağda L1.** SGD ile L1 cezası ağırlığı tam sıfıra oturtmaz. Alt gradyan adımı sıfırın iki yanında salınır. Tam seyreklik için yakınsal (proximal) adım, yani her adımdan sonra yumuşak eşikleme gerekir. Bu yüzden derin öğrenmede ağırlık cezası olarak çoğunlukla L2 kullanılır. L1 daha çok öznitelik seçimi ve budama (Konu 4) bağlamında görülür.

> **Sonuç.** L1 = Laplace önseli; tek boyutta çözüm yumuşak eşiklemedir: *w*\* = sign(*a*) max(|*a*| − *λ*, 0). Küçük |*a*| ≤ *λ* bileşenler tam sıfır olur (seyreklik). L2'de *w*\* = *a*/(1 + *λ*); bileşenler küçülür, sıfır olmaz.

#### 3. Dropout: ters ölçekleme ve beklenen değerin korunması

Simgeler: *x* ∈ ℝ*n* katmanın çıktısı (dropout'un girdisi), *q* bir birimin tutulma olasılığı, *p* = 1 − *q* düşme olasılığı (PyTorch'ta `nn.Dropout(p)` bu *p*'dir). *m*ⱼ ∼ Bernoulli(*q*) birimler arası bağımsız maske.

Eğitimde ters ölçekli (inverted) dropout:

![Formül: y_j = \frac{m_j}{q}\,x_j](gorsel/k2-form-04.png)

![Türetme kartı: 3. Dropout: ters ölçekleme ve beklenen değerin korunması](gorsel/k2-tur-05.png)

*Türetme kartı: Dropout: ters ölçekleme ve beklenen değerin korunması (adımlar numaralı, sonuç kutusu en altta).*

#### 3b. Dropout'un topluluk yorumu (ensemble)

*n* birimli bir katmanda 2ⁿ farklı maske vardır; her maske, ağırlıkları paylaşan bir alt ağdır. Eğitim, her adımda rastgele bir alt ağa bir SGD adımı atmaktır. Çıkarımda ağ, bu alt ağların "ortalamasını" tahmin eder.

Basit bir durumda bu ortalama tam hesaplanabilir. Girdiye dropout uygula, ardından tek bir softmax katmanı koy: *z*⁽ᵐ⁾ = *W*(*m*⊙*x*/*q*). Alt ağın olasılığı `p_c^((m)) = exp(z_c^((m)))/Σ_k exp(z_k^((m)))`.

![Türetme kartı: 3b. Dropout'un topluluk yorumu (ensemble)](gorsel/k2-tur-06.png)

*Türetme kartı: 3b. Dropout'un topluluk yorumu (ensemble) (adımlar numaralı).*

Derin ağlarda doğrusal olmayan aktivasyonlar araya girer ve eşitlik yaklaşık kalır. Kod bölümü bu küçük durumu 64 alt ağın hepsini sayarak doğrular.

#### 3c. Dropout girdide neye benzer? (doğrusal regresyon)

Doğrusal modelde *z* = Σⱼ *w*ⱼ*x*ⱼ*m*ⱼ/*q*. *E*[*z*] = *w*ᵀ*x* (üstteki ispat) ve Var(*z*) = Σⱼ *w*ⱼ²*x*ⱼ² (1 − *q*)/*q* (maskeler bağımsız). Kare hatanın beklentisi, "ortalamanın karesi + varyans" ayrışımıyla:

![Formül: E\big[(y - z)^2\big] = (y - w^\top x)^2 + \frac{1-q}{q}\sum_{j} w_j^2 x_j^2](gorsel/k2-form-05.png)

Yani dropout, ağırlıkları girdi büyüklüğüne göre ağırlıklandırılmış bir L2 cezasına benzer. Gürültü ekleyerek düzenlileştirme, norm cezasıyla ilişkilidir. Veri artırma dersinde (22) aynı fikri girdi gürültüsü için göreceksin.

#### 4. Dropout ile BatchNorm: varyans kayması

Bu sorunu "varyans kayması" (variance shift) adıyla Li ve ark. (2019) inceledi. Aşağıdaki hesap onların formülüyle aynıdır. Bir birimin dropout'a giren değeri *x* olsun; ortalaması *μ*, varyansı *σ*². Maske *x*'ten bağımsızdır.

![Türetme kartı: 4. Dropout ile BatchNorm: varyans kayması](gorsel/k2-tur-07.png)

*Türetme kartı: Dropout ile BatchNorm: varyans kayması (adımlar numaralı).*

BatchNorm (Ders 3.4) dropout'tan sonra gelirse, hareketli varyansı eğitimdeki (büyük) varyanstan öğrenir. Çıkarımda veri daha küçük varyansla gelir; normalleştirme yanlış ölçeklenir ve sonraki katmanlar eğitimde görmediği dağılımla karşılaşır. Şekil 4 oranı *q*'ya göre gösterir.

![Dropout sonrası eğitim varyansının çıkarım varyansına oranı, tutma olasılığına göre](gorsel/k2-sek-04.png)

*Şekil 4. Çizgiler formül: 1/q + (μ/σ)²(1/q − 1). Noktalar 400 000 örnekle yapılan ölçüm (σ = 1). q = 1 (dropout yok) iken oran 1 (kayma yok); q küçüldükçe ve ortalama büyüdükçe artar.*

> **Sonuç.** Dropout çıktısının eğitim varyansı *σ*²/*q* + *μ*²(1/*q* − 1); çıkarımdaki *σ*²'den büyüktür. BatchNorm'dan *önce* dropout koyma. LayerNorm hareketli istatistik tutmaz; her örneği kendi istatistiğiyle normalleştirir ve bu uyuşmazlık orada oluşmaz.

#### 5. Label smoothing

*C* sınıf, *y* one-hot hedef, *ε* ∈ [0, 1) yumuşatma katsayısı, *u* = (1/*C*, …, 1/*C*) düzgün dağılım.

![Formül: \tilde y_k = (1-\varepsilon)\,y_k + \frac{\varepsilon}{C}](gorsel/k2-form-06.png)

![Türetme kartı: 5. Label smoothing](gorsel/k2-tur-08.png)

*Türetme kartı: Label smoothing (adımlar numaralı).*

Pratikte yumuşatma, eğitim kaybının tabanını sıfırdan yükseltir: asgari kayıp *H*(*ỹ*), hedefin entropisidir. Şekil 5 hem hedefi hem logit farkını gösterir.

![Yumuşatılmış hedef ve en iyi logit farkı](gorsel/k2-sek-05.png)

*Şekil 5. Solda sınıf 3 doğru iken yumuşatılmış hedef (çubuklar) ve sert hedef (turuncu çizgi). Sağda en iyi çözümdeki logit farkı ln((1−ε+ε/C)/(ε/C)): ε küçüldükçe hızla büyür; ε = 0'da sonsuz.*

> **Sonuç.** *ỹ* = (1 − *ε*)*y* + *ε*/*C*; *L* = (1 − *ε*)CE(*y*, *p*) + *ε* CE(*u*, *p*); ∂*L*/∂*z* = *p* − *ỹ*; en iyi logit farkı ln((1 − *ε* + *ε*/*C*)/(*ε*/*C*)). PyTorch'ta `nn.CrossEntropyLoss(label_smoothing=ε)`; belgeye göre hedef, gerçek etiketin düzgün dağılımla karışımıdır.

#### 6. Early stopping ve sabır

Algoritma:

1. Her epoch sonunda doğrulama kaybını ölç.
2. Şimdiye kadarki en iyi değerden (en az `min_delta` kadar) daha iyi ise: en iyi değeri güncelle, ağırlıkların kopyasını sakla, sabır sayacını sıfırla.
3. Değilse sayacı bir artır. Sayaç *sabır* (patience) değerine ulaşınca eğitimi durdur.
4. Durunca saklanan en iyi ağırlıkları geri yükle. Son epoch'taki ağırlık en iyisi değildir.

Doğrulama kümesi burada karar verir (hangi epoch). Bu yüzden doğrulama kaybı artık tarafsız bir tahmin değildir; son sayıyı ayrı bir test kümesinde raporla (Konu 1, veri sızıntısı).

**Early stopping ile L2'nin ilişkisi (ikinci dereceden kayıp).** *J*(*w*) = ½ (*w* − *w*\*)ᵀ *H* (*w* − *w*\*) olsun; *H* simetrik pozitif tanımlı, *w*\* en iyi nokta. *H* = *Q*Λ*Q*ᵀ özayrışımı ve *u* = *Q*ᵀ*w*, *u*\* = *Q*ᵀ*w*\* tanımla; *λ*ᵢ Λ'nın köşegen elemanları (eğrilikler). Bu alt bölümde *λ*ᵢ özdeğerdir; karışmasın diye L2 katsayısına burada *α* diyoruz (başka yerde *λ*).

![Türetme kartı: 6. Early stopping ve sabır](gorsel/k2-tur-09.png)

*Türetme kartı: Early stopping ve sabır (adımlar numaralı, sonuç kutusu en altta).*

![Early stopping deneyi: eğitim ve doğrulama kaybı, en iyi epoch ve durma epoch'u](gorsel/k2-sek-06.png)

*Şekil 6. Kod bölümündeki deney (derece 12 polinom, 20 eğitim noktası, tam batch gradyan inişi). Doğrulama kaybı 22. epoch'ta en düşük (0.1356); sabır 200 ile 222. epoch'ta dururduk. Eğitim kaybı düşmeye devam eder, doğrulama kaybı yükselir.*

#### 7. Düzenlileştirme gücünü seçmek

Yöntem sırası:

![Türetme kartı: 7. Düzenlileştirme gücünü seçmek](gorsel/k2-tur-10.png)

*Türetme kartı: Düzenlileştirme gücünü seçmek (adımlar numaralı).*

![Tablo](gorsel/k2-tab-01.png)

### Elle örnek

#### Dropout: bir maske, bir geri geçiş

*q* = 0,5 (yani *p* = 0,5), *x* = (2, − 1, 4, 0,5), maske *m* = (1, 0, 1, 0).

![Türetme kartı: Dropout: bir maske, bir geri geçiş](gorsel/k2-tur-11.png)

*Türetme kartı: Dropout: bir maske, bir geri geçiş (adımlar numaralı).*

#### L2 ve L1: tek ağırlık

*a* = 1,5, *λ* = 0,5: L2 → 1,5/1,5 = 1,0. L1 → max(1,5 − 0,5, 0) = 1,0. Aynı sayı çıktı; küçük bir *a* ile farkı gör: *a* = 0,3: L2 → 0,3/1,5 = 0,2; L1 → max(0,3 − 0,5, 0) = 0. L1 küçük ağırlığı tam sıfırladı, L2 yalnız küçülttü.

#### Label smoothing: C = 5, ε = 0,1, doğru sınıf 3

![Türetme kartı: Label smoothing: C = 5, ε = 0,1, doğru sınıf 3](gorsel/k2-tur-12.png)

*Türetme kartı: Label smoothing: C = 5, ε = 0,1, doğru sınıf 3 (adımlar numaralı).*

#### Early stopping: sabır = 3

Doğrulama kayıpları (epoch 0'dan başlayarak): 0,90; 0,70; 0,60; 0,62; 0,61; 0,63; 0,65; 0,70.

- Epoch 0 (0,90), 1 (0,70), 2 (0,60): her biri öncekinden iyi. En iyi = 0,60 (epoch 2). Sayaç 0.
- Epoch 3 (0,62): 0,60'tan iyi değil. Sayaç 1.
- Epoch 4 (0,61): hâlâ 0,60'tan kötü. Sayaç 2. (Önceki epoch'tan iyi olması sayacı sıfırlamaz; ölçüt *şimdiye kadarki en iyi*dir.)
- Epoch 5 (0,63): sayaç 3 = sabır. Dur.
- Epoch 2'de saklanan ağırlıkları geri yükle.

### Kod: sıfırdan

Aşağıdaki dosya tek başına çalışır (yalnız NumPy). Her bölüm yukarıdaki bir sonucu sayısal olarak doğrular. Dosyayı `duzenlilestirme.py` olarak kaydet.

```
import itertools
import numpy as np

# ====================== 1. Dropout katmanı (ters ölçekli) ======================
class Dropout:
    """q = tutma olasılığı. Düşme olasılığı p = 1 - q (PyTorch'ta nn.Dropout(p) bu p'dir)."""
    def __init__(self, p=0.5, rng=None):
        self.q = 1.0 - p                              # bir birimin tutulma olasılığı
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.egitim = True                            # True: eğitim kipi, False: çıkarım kipi
        self.maske = None                             # geri geçiş için sakla

    def ileri(self, x):
        if not self.egitim:                           # çıkarımda hiçbir şey yapma
            return x
        tut = self.rng.random(x.shape) < self.q       # her eleman için bağımsız Bernoulli(q)
        self.maske = tut / self.q                     # tutulanlar 1/q, düşenler 0 (ters ölçekleme)
        return x * self.maske

    def geri(self, dy):
        return dy * self.maske                        # y = x * maske  =>  dL/dx = dL/dy * maske


def beklenen_deger_olc(x, p, tekrar, seed=0):
    """Aynı x'e çok sayıda maske uygula; çıktıların ortalaması x'e yaklaşmalı."""
    katman = Dropout(p, np.random.default_rng(seed))
    toplam = np.zeros_like(x)
    for _ in range(tekrar):
        toplam += katman.ileri(x)
    return toplam / tekrar


def varyans_kaymasi(mu, sigma, p, n=1_000_000, seed=0):
    """x ~ N(mu, sigma^2). Eğitimde dropout çıktısının varyansı çıkarımdakinden büyüktür."""
    rng = np.random.default_rng(seed)
    x = rng.normal(mu, sigma, n)
    q = 1.0 - p
    y = x * (rng.random(n) < q) / q
    olculen = y.var()
    kuram = sigma**2 / q + mu**2 * (1 / q - 1)        # türetilen formül
    return olculen, kuram


def sayisal_gradyan_denetimi():
    """L(x) = sum(c * dropout(x)) ve maske sabitken geri() sayısal türevle uyuşmalı."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=6)
    c = rng.normal(size=6)
    katman = Dropout(0.5, np.random.default_rng(2))
    katman.ileri(x)                                   # maskeyi üret ve sakla
    analitik = katman.geri(c)                         # dL/dx = c * maske
    sayisal = np.zeros_like(x)
    h = 1e-6
    for i in range(6):
        xa, xb = x.copy(), x.copy()
        xa[i] += h
        xb[i] -= h
        sayisal[i] = (np.sum(c * xa * katman.maske) - np.sum(c * xb * katman.maske)) / (2 * h)
    return np.max(np.abs(analitik - sayisal))


def topluluk_yorumu():
    """Girdiye dropout + tek softmax katmanı. 2^6 = 64 maskenin hepsini say."""
    rng = np.random.default_rng(3)
    d, C, q = 6, 3, 0.5
    W = rng.normal(size=(C, d))
    x = rng.normal(size=d)
    olasiliklar = []
    for m in itertools.product([0, 1], repeat=d):     # bütün alt ağlar
        m = np.array(m)
        agirlik = np.prod(np.where(m == 1, q, 1 - q))  # bu maskenin olasılığı
        z = W @ (x * m / q)                           # bu alt ağın logit'i
        p = np.exp(z - z.max())
        p /= p.sum()
        olasiliklar.append((agirlik, p))
    aritmetik = sum(a * p for a, p in olasiliklar)    # olasılıkların ağırlıklı ortalaması
    log_ort = sum(a * np.log(p) for a, p in olasiliklar)
    geometrik = np.exp(log_ort)
    geometrik /= geometrik.sum()                      # normalleştirilmiş geometrik ortalama
    z = W @ x                                         # çıkarım: maske yok, ölçek yok
    cikarim = np.exp(z - z.max())
    cikarim /= cikarim.sum()
    return aritmetik, geometrik, cikarim


# ====================== 2. L2 ve L1: tek boyutlu kapalı çözümler ======================
def ridge_cozum(a, lam):
    """min  0.5 (w - a)^2 + 0.5 * lam * w^2   ->  w = a / (1 + lam)"""
    return a / (1.0 + lam)

def lasso_cozum(a, lam):
    """min  0.5 (w - a)^2 + lam * |w|          ->  yumuşak eşikleme"""
    return np.sign(a) * np.maximum(np.abs(a) - lam, 0.0)

def kaba_kuvvet(a, lam, tur):
    """Kapalı çözümü ızgara araması ile doğrula."""
    w = np.linspace(-5, 5, 200001)
    if tur == "l2":
        J = 0.5 * (w - a) ** 2 + 0.5 * lam * w**2
    else:
        J = 0.5 * (w - a) ** 2 + lam * np.abs(w)
    return w[np.argmin(J)]


# ====================== 3. Label smoothing ======================
def etiket_yumusat(y_tek_sicak, eps):
    C = y_tek_sicak.shape[-1]
    return (1 - eps) * y_tek_sicak + eps / C          # (1-eps)*one-hot + eps*uniform

def capraz_entropi(p, hedef):
    return -np.sum(hedef * np.log(p), axis=-1)

def optimal_logit_farki(eps, C):
    """Yumuşatılmış hedefin en iyi çözümünde doğru sınıf ile yanlış sınıf logit farkı."""
    p_dogru = 1 - eps + eps / C
    p_yanlis = eps / C
    return np.log(p_dogru / p_yanlis)


# ====================== 4. Early stopping ======================
def legendre_ozellik(x, derece):
    return np.polynomial.legendre.legvander(2 * x - 1, derece)   # x in [0,1] -> [-1,1]

def erken_durdurma_deneyi(derece=12, epoch=20000, sabir=200, seed=0):
    rng = np.random.default_rng(seed)
    f = lambda x: np.sin(2 * np.pi * x)
    xe, xv = rng.random(20), rng.random(400)
    ye = f(xe) + rng.normal(0, 0.3, 20)
    yv = f(xv) + rng.normal(0, 0.3, 400)
    Pe, Pv = legendre_ozellik(xe, derece), legendre_ozellik(xv, derece)
    H = Pe.T @ Pe / len(xe)                           # MSE'nin Hessian'ı
    lr = 1.0 / np.linalg.eigvalsh(H).max()            # kararlı oran (eta < 2/lambda_max)
    w = np.zeros(derece + 1)
    egitim, dogrulama = [], []
    en_iyi, en_iyi_w, en_iyi_epoch, bekle = np.inf, w.copy(), 0, 0
    durdu = None
    for e in range(epoch):
        w -= lr * (Pe.T @ (Pe @ w - ye) / len(xe))    # tam batch gradyan inişi
        egitim.append(np.mean((Pe @ w - ye) ** 2))
        dogrulama.append(np.mean((Pv @ w - yv) ** 2))
        if dogrulama[-1] < en_iyi - 1e-9:             # iyileşme var mı?
            en_iyi, en_iyi_w, en_iyi_epoch, bekle = dogrulama[-1], w.copy(), e, 0
        else:
            bekle += 1                                # iyileşme yok: sabır sayacı artar
            if bekle >= sabir and durdu is None:
                durdu = e                             # burada dururduk
    return dict(egitim=egitim, dogrulama=dogrulama, en_iyi=en_iyi,
                en_iyi_epoch=en_iyi_epoch, durdu=durdu)


def main():
    np.set_printoptions(precision=4, suppress=True)
    print("== Dropout beklenen değer ==")
    x = np.array([1.0, -2.0, 0.5, 3.0, 0.0])
    ort = beklenen_deger_olc(x, p=0.5, tekrar=200_000)
    print("x           :", x)
    print("E[çıktı]    :", ort)
    print("en büyük fark:", float(np.max(np.abs(ort - x))) < 0.02)

    print("== Varyans kayması (q = 0.5, mu = 1, sigma = 1) ==")
    ol, ku = varyans_kaymasi(1.0, 1.0, 0.5)
    print(f"eğitim varyansı ölçülen {ol:.3f}  kuram {ku:.3f}  çıkarım varyansı 1.000")

    print("== Dropout geri geçiş sayısal denetim ==")
    print("en büyük mutlak fark:", f"{sayisal_gradyan_denetimi():.2e}")

    print("== Topluluk yorumu (64 alt ağ) ==")
    ar, ge, ci = topluluk_yorumu()
    print("aritmetik ortalama  :", ar)
    print("geometrik ortalama  :", ge)
    print("çıkarım (ölçek yok) :", ci)

    print("== L2 ve L1 tek boyutlu çözüm (a = 1.5, lam = 0.5) ==")
    a, lam = 1.5, 0.5
    print("ridge kapalı", ridge_cozum(a, lam), "ızgara", round(kaba_kuvvet(a, lam, "l2"), 3))
    print("lasso kapalı", lasso_cozum(a, lam), "ızgara", round(kaba_kuvvet(a, lam, "l1"), 3))
    a = 0.3
    print("a = 0.3  ridge", round(ridge_cozum(a, lam), 4), " lasso", lasso_cozum(a, lam), "(tam sıfır)")

    print("== Label smoothing (C = 5, eps = 0.1) ==")
    y = np.eye(5)[2]
    ys = etiket_yumusat(y, 0.1)
    print("yumuşatılmış hedef:", ys, "toplam", ys.sum())
    p = np.array([0.1, 0.1, 0.5, 0.2, 0.1])
    sol = capraz_entropi(p, ys)
    sag = 0.9 * capraz_entropi(p, y) + 0.1 * capraz_entropi(p, np.full(5, 0.2))
    print("CE(yumuşak) =", round(float(sol), 6), " 0.9*CE(y)+0.1*CE(u) =", round(float(sag), 6))
    print("gradyan p - hedef:", p - ys)
    for C, eps in [(10, 0.1), (1000, 0.1), (10, 0.2)]:
        print(f"C={C:4d} eps={eps}: en iyi logit farkı = {optimal_logit_farki(eps, C):.4f}")

    print("== Early stopping (derece 12, 20 eğitim noktası) ==")
    s = erken_durdurma_deneyi()
    print("en iyi doğrulama kaybı :", round(s["en_iyi"], 4), "epoch", s["en_iyi_epoch"])
    print("durma epoch'u (sabır 200):", s["durdu"])
    print("son epoch eğitim kaybı :", round(s["egitim"][-1], 4))
    print("son epoch doğrulama    :", round(s["dogrulama"][-1], 4))


if __name__ == "__main__":
    main()
```

Beklenen çıktı (bu makinede çalıştırıldı; NumPy 2.x, tohumlar sabit):

```
== Dropout beklenen değer ==
x           : [ 1.  -2.   0.5  3.   0. ]
E[çıktı]    : [ 1.0011 -2.0031  0.5007  2.9982  0.    ]
en büyük fark: True
== Varyans kayması (q = 0.5, mu = 1, sigma = 1) ==
eğitim varyansı ölçülen 3.001  kuram 3.000  çıkarım varyansı 1.000
== Dropout geri geçiş sayısal denetim ==
en büyük mutlak fark: 4.80e-11
== Topluluk yorumu (64 alt ağ) ==
aritmetik ortalama  : [0.3351 0.5712 0.0936]
geometrik ortalama  : [0.1102 0.8723 0.0175]
çıkarım (ölçek yok) : [0.1102 0.8723 0.0175]
== L2 ve L1 tek boyutlu çözüm (a = 1.5, lam = 0.5) ==
ridge kapalı 1.0 ızgara 1.0
lasso kapalı 1.0 ızgara 1.0
a = 0.3  ridge 0.2  lasso 0.0 (tam sıfır)
== Label smoothing (C = 5, eps = 0.1) ==
yumuşatılmış hedef: [0.02 0.02 0.92 0.02 0.02] toplam 1.0
CE(yumuşak) = 0.808039  0.9*CE(y)+0.1*CE(u) = 0.808039
gradyan p - hedef: [ 0.08  0.08 -0.42  0.18  0.08]
C=  10 eps=0.1: en iyi logit farkı = 4.5109
C=1000 eps=0.1: en iyi logit farkı = 9.1051
C=  10 eps=0.2: en iyi logit farkı = 3.7136
== Early stopping (derece 12, 20 eğitim noktası) ==
en iyi doğrulama kaybı : 0.1356 epoch 22
durma epoch'u (sabır 200): 222
son epoch eğitim kaybı : 0.0516
son epoch doğrulama    : 1.7109
```

Çıktıyı oku:

- Dropout çıktısının ortalaması *x*'e 0,01 mertebesinde yaklaştı: beklenen değer korunuyor.
- Eğitim varyansı 3,001; kuram 3,000. Çıkarımdaki varyans 1. Oran 3, yukarıdaki örnekle aynı.
- Geri geçiş ile sayısal gradyan arasındaki fark 10⁻¹¹ mertebesinde: `geri()` doğru.
- Geometrik ortalama ile çıkarım çıktısı basamak basamak aynı. Aritmetik ortalama farklıdır; çıkarım, olasılıkların aritmetik değil geometrik ortalamasını yapar.
- Label smoothing: iki hesap yolu aynı kaybı verdi (0,808039).
- Early stopping: doğrulama kaybı 22. epoch'ta en düşük (0,1356). Sabır 200 ile 222. epoch'ta dururduk. Eğitime devam edilseydi eğitim kaybı 0,05'e iner, doğrulama kaybı 1,71'e çıkardı.

PyTorch karşılıkları (PyTorch 2.15 CPU ile denendi: `Dropout(0.2)` girdi 4 için çıktıyı {0; 5} yaptı, `eval()` kipinde 4 verdi; `label_smoothing=0.1` aynı örnekte 0,808039 verdi): `torch.nn.Dropout(p)` (`p` düşme olasılığıdır, ters ölçeklidir, `model.eval()` ile kapanır), `torch.nn.CrossEntropyLoss(label_smoothing=0.1)`, ağırlık sönümü için `torch.optim.AdamW(params, weight_decay=0.01)`.

### Sık yapılan hatalar

**Hata 1.** Doğrulamada `model.eval()` çağırmamak. Belirti: doğrulama kaybı gürültülü ve her çalıştırmada farklı. Neden: dropout çıkarımda da maske uyguluyor. Düzeltme: doğrulamadan önce `eval()`, eğitime dönerken `train()`.

**Hata 2.** Ters ölçeklemeyi iki kez saymak. Belirti: çıkarım çıktıları eğitimdekinden *q* kat küçük. Neden: ters ölçekli dropout kullanıp çıkarımda ayrıca *q* ile çarpmak. Düzeltme: PyTorch'ta çıkarımda hiçbir şey yapma; kendi katmanını yazıyorsan hangi sürümü yazdığını bil.

**Hata 3.** Dropout'u BatchNorm'dan önce koymak. Belirti: eğitim doğruluğu yüksek, `eval()`'de doğruluk düşer. Neden: varyans kayması (bölüm 4). Düzeltme: dropout'u BatchNorm'dan sonraya, sınıflandırıcıdan hemen öncesine al ya da kaldır.

**Hata 4.** Ağırlık sönümünü sapmaya ve normalizasyon parametrelerine uygulamak (Ders 3.3). Belirti: gereksiz eksik öğrenme. Düzeltme: parametre gruplarıyla bunları ayır.

**Hata 5.** Early stopping'i seçtiğin doğrulama kümesinden raporlamak. Belirti: rapordaki sayı gerçek testten iyimser. Neden: epoch'u doğrulamada seçtin; doğrulama artık eğitimin parçası gibi. Düzeltme: son sayıyı hiç dokunmadığın test kümesinde ver.

**Hata 6.** Label smoothing ile kaybı eski kayıpla karşılaştırmak. Belirti: kayıp sıfıra inmiyor, "bozuk" sanıyorsun. Neden: asgari kayıp hedefin entropisi. *C* = 10, *ε* = 0,1 için *H*(*ỹ*) = −0,91 ln 0,91 − 9·0,01 ln 0,01 ≈ 0,500. Düzeltme: doğruluğa bak ya da kaybı sert hedefle hesapla.

**Hata 7.** Düzenlileştirmeyi çok erken açmak. Belirti: eğitim kaybı da yüksek. Neden: model henüz ezberlemiyor. Düzeltme: önce eğitim kaybını düşür; açık oluşunca düzenlileştir.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Ters ölçekli dropout, düşme olasılığı p = 0,2 ile eğitimde çalışıyor. Girdisi x = 4 olan birim tutuldu (maske 1). Çıktısı kaçtır?

a) 3,2 değerine inen bir çıktı

b) 4,0 değerinde aynı kalan çıktı

c) 5,0 değerine çıkan bir çıktı

d) 20,0 değerine çıkan çıktı

**Soru 2.** Gauss önselinin varyansı σw² küçültülürse (σ² sabit) L2 katsayısı λ = σ²/σw² ve çözüm nasıl değişir?

a) λ küçülür; ağırlıklar büyür, düzenlileştirme zayıflar

b) λ büyür; ağırlıklar sıfıra çekilir, düzenlileştirme güçlenir

c) λ değişmez; yalnız ağırlıkların işareti rastgele değişir

d) λ büyür; ağırlıklar tam sıfır olur, seyreklik oluşur

**Soru 3.** Bir birimin dropout'a giren değeri μ = 2, σ² = 1 (ortalama ve varyans). q = 0,5. Eğitimdeki çıktı varyansı kaçtır?

a) 2 (yalnız σ²/q terimi)

b) 4 (yalnız μ²(1/q − 1) terimi)

c) 5 (σ² + μ² toplamı, maskesiz)

d) 6 (σ²/q + μ²(1/q − 1) toplamı)

**Soru 4.** Tek ağırlık için min ½(w − a)² + λ|w| problemi a = 0,8 ve λ = 1,0 ile çözülürse w nedir?

a) 0,0 (|a| ≤ λ olduğu için tam sıfır)

b) 0,4 (a/(1+λ), L2 çözümü gibi)

c) 0,8 (ceza hiçbir şeyi değiştirmez)

d) −0,2 (a − λ, eşik uygulanmadan)

**Soru 5.** C = 4 sınıf, ε = 0,2 ile label smoothing. Doğru sınıfın yumuşatılmış hedef olasılığı nedir?

a) 0,80 (yalnız 1 − ε)

b) 0,95 (1 − ε/C)

c) 0,85 (1 − ε + ε/C)

d) 0,75 (1 − ε − ε/C)

### Kendin yap

1. **Kaynağa bakmadan yaz.** `Dropout` sınıfını (ileri, geri, eğitim/çıkarım kipi) sıfırdan yaz. Beklenen: 200 000 maskeyle ortalama çıktı *x*'e 0,01 içinde yaklaşır; sayısal gradyan farkı 10⁻⁸'den küçük.
2. **Bozup ölç.** Ters ölçeklemeyi sil (*y* = *m*⊙*x*) ve çıkarımda *q* ile çarpmayı unut. Ortalama çıktıyı ölç: *qx* çıkmalı. Sonra BatchNorm'dan önce dropout koy ve eğitim ile çıkarım varyansı oranını ölç (*q* = 0,5, *μ* = *σ* = 1 için 3).
3. **Medium yazısı.** Başlık: "Dropout neden çıkarımda kapanır ve BatchNorm ile neden kavga eder". Üç şekil fikri: (1) 2ⁿ alt ağın ortak ağırlıklarla çizimi ve çıkarımın geometrik ortalama olduğu; (2) kendi ölçtüğün varyans oranı eğrisi (formül çizgisi, ölçüm noktaları); (3) L1 baklavası ile L2 dairesinin aynı elipsle kesişimi.

## Konu 3: Veri artırma: mixup, CutMix, RandAugment

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 2).** Ters ölçekli dropout'ta *E*[*y*] = *x* neden doğrudur? Maske olasılığı *q* ise ölçek ne olur?

**Soru 2 (Konu 1).** Veri artırmayı eğitim/test bölmesinden *önce* yapsan ne olur?

**Soru 3 (Ders 3.1).** Çapraz entropi hedefte doğrusaldır. Bu, hedef iki one-hot etiketin karışımı ise kaybı nasıl yazdırır?

### Neden gerekli

Bir evrişimli ağ (convolutional network) öteleme karşısında neredeyse eşdeğişkendir; ama ışık değişimine, döndürmeye, ölçeğe ya da kısmi örtmeye kendiliğinden dayanıklı değildir. Eğitim kümesi bu değişimlerin hepsini göstermiyorsa model ezberler: belirli bir parlaklıkta çekilmiş belirli bir görüntünün piksel düzenini öğrenir.

Örnek: üretim hattında kusur tespiti. Eğitim görüntüleri sabah çekildi. Öğleden sonra ışık değişir. Model kusuru değil ışığı öğrenmiş olabilir. Çözüm: aynı görüntünün parlaklığı, kontrastı ve konumu değişmiş kopyalarını eğitime koymak.

Veri artırma (data augmentation) bu yüzden bir düzenlileştirme (regularization) yöntemidir. Modele "şu değişiklik cevabı değiştirmez" bilgisini örnekle öğretir; yani değişmezlik (invariance) öğretir. Bedeli yoktur denecek kadar azdır: ek parametre ve çıkarım maliyeti sıfırdır. Riski tek: değişikliğin gerçekten cevabı değiştirmediğinden emin olmak.

### Sezgi

Artırma yöntemleri dört ailede toplanır. Şekil 1 haritayı verir.

![Veri artırma yöntemlerinin dört ailesi](gorsel/k3-sek-01.png)

*Şekil 1. Dört aile: geometrik, renk, silme, karıştırma. Yalnız karıştırmada etiket de dönüşür; geometrik dönüşümler tespit ve bölütlemede etiketi de taşır.*

Her yöntemin tek bir sorusu vardır: **etiket dönüşümden sonra hâlâ doğru mu?** Şekil 2 etiketin bozulduğu üç klasik örneği gösterir. Aynı dönüşüm bir görevde güvenli, öbüründe zararlıdır. Dönüşümü görevle birlikte seç.

![Etiketi bozan üç dönüşüm örneği](gorsel/k3-sek-02.png)

*Şekil 2. Etiketi bozan dönüşümler: döndürülmüş 6 bir 9'a, çevrilmiş b bir d'ye, çevrilmiş yön oku ters yöne döner. Görev bu değişmezliği istemiyorsa dönüşümü kullanma.*

İkinci sezgi: mixup ve CutMix iki görüntüyü birleştirir ve *etiketi de birleştirir*. Model "yüzde 70 kedi, yüzde 30 köpek" gibi yumuşak bir cevabı öğrenir. Bu, Konu 2'deki label smoothing'e benzer: sert hedef yerine yumuşak hedef.

### Matematik: adım adım

#### 1. Artırma neden düzenlileştirmedir?

Simgeler: (*x*ᵢ, *y*ᵢ) eğitim örneği, ℓ kayıp, *f* model, 𝒯 dönüşümlerin kümesi, *t* ∼ 𝒯 rastgele seçilen bir dönüşüm. Artırmasız eğitim, eğitim kümesi üzerindeki ortalama kaybı en aza indirir. Artırmayla amaç şudur:

![Formül: R_{\text{art}}(f) = \frac1N\sum_{i=1}^{N}E_{t\sim\mathcal T}\big[\ell\big(f(t(x_i)),\,y_i\big)\big]](gorsel/k3-form-01.png)

Model her *x*ᵢ'nin *çevresindeki* bütün *t*(*x*ᵢ) için doğru cevabı vermek zorundadır. Tek bir noktayı ezberlemek yetmez. Eğer *f*(*t*(*x*)) = *f*(*x*) ise ek bir ceza yoktur; değilse ceza vardır. Model değişmezliği, mimariye dokunmadan, veriden öğrenir.

**Gürültü artırması = L2 (tam türetme).** En basit artırma, girdiye Gauss gürültüsü eklemektir: *t*(*x*) = *x* + *ε*, *ε* ∼ 𝒩(0, *s*²*I*) ve *s* gürültünün standart sapması. Doğrusal model *f*(*x*) = *w*ᵀ*x* ve kare kayıp için:

![Türetme kartı: 1. Artırma neden düzenlileştirmedir?](gorsel/k3-tur-01.png)

*Türetme kartı: Artırma neden düzenlileştirmedir? (adımlar numaralı, sonuç kutusu en altta).*

#### 2. Etiketi koruma koşulu

*g* görevin doğru etiketleme fonksiyonu olsun (insan uzmanın vereceği etiket). *t* dönüşümü bu görev için *etiket koruyucu* demek: veri dağılımındaki her *x* için *g*(*t*(*x*)) = *g*(*x*). Dönüşüm bu koşulu sağlamazsa artırılmış örnek yanlış etiketlidir: etiket gürültüsü ekler ve model yanlış bir değişmezlik öğrenir.

- **Rakamlar:** 180° döndürme (ya da dikey çevirme) 6'yı 9'a çevirir. Sınıf değişir.
- **Harf ve metin:** yatay çevirme "b"yi "d"ye çevirir; yazıyı ayna yazısı yapar. Plaka ve OCR görevinde kullanma.
- **Yön bilgisi taşıyan nesneler:** "sola dön" işareti çevrilince "sağa dön" olur. Medikal görüntüde organın tarafı (sol/sağ akciğer) tanıya dahilse yatay çevirme etiketi bozar.
- **Renk:** ton (hue) kaydırma "olgun domates" ya da trafik ışığı rengini bozar. Kusur tespitinde kusurun rengi sinyalse renk artırmayı kıs.
- **Kırpma ve silme:** küçük kusuru görüntüden kırpıp atarsan etiket "kusurlu" kalır ama kanıt kalmaz. Model gürültüyü ezberler. Cutout ve rastgele kırpma küçük nesnede aynı riski taşır.

Kural: "Uzman bu dönüşmüş görüntüye bakıp aynı etiketi verir mi?" Hayırsa dönüşümü kapat ya da şiddetini düşür.

#### 3. Geometrik ve renk dönüşümleri

Geometrik dönüşümler, homojen koordinatlarda *p* = (*x*, *y*, 1)ᵀ üzerinde 3×3 matrisle yazılır. Simgeler: `t_x, t_y` öteleme, `s_x, s_y` ölçek, *φ* açı, *W* görüntü genişliği.

![Formül: T = \begin{pmatrix}1&0&t_x\\0&1&t_y\\0&0&1\end{pmatrix},\quad S = \begin{pmatrix}s_x&0&0\\0&s_y&0\\0&0&1\end{pmatrix},\quad R(\varphi) = \begin{pmatrix}\cos\varphi&-\sin\varphi&0\\\sin\varphi&\cos\varphi&0\\0&0&1\end{pmatrix},\quad F_x = \begin{pmatrix}-1&0&W\\0&1&0\\0&0&1\end{pmatrix}](gorsel/k3-form-02.png)

![Türetme kartı: 3. Geometrik ve renk dönüşümleri](gorsel/k3-tur-02.png)

*Türetme kartı: Geometrik ve renk dönüşümleri (adımlar numaralı).*

Renk dönüşümleri piksel değerini değiştirir; geometriyi değiştirmez. *x* ∈ [0, 1], *μ* görüntünün ortalama parlaklığı, `x_gri` pikselin gri düzeyi:

- Parlaklık: *x*′ = clip(*x* + *b*) ya da *x*′ = clip(*bx*).
- Kontrast: *x*′ = clip(*μ* + *c* (*x* − *μ*)). *c* > 1 farkları açar.
- Doygunluk: `x′ = clip(x_gri + s (x − x_gri))`. *s* = 0 gri görüntü.
- Gama: `x′ = x^γ`.

Rastgele kırpmada torchvision'ın `RandomResizedCrop` sınıfı alan oranını (0,08; 1), en-boy oranını (3/4; 4/3) aralığından örnekler (varsayılanlar) ve çıktıyı sabit boyuta ölçekler.

#### 4. mixup

Simgeler: (*x*ᵢ, *y*ᵢ), (*x*ⱼ, *y*ⱼ) iki örnek (*y* tek-sıcak), *λ* ∈ [0, 1] karışım oranı, *α* > 0 Beta dağılımının parametresi.

![Formül: \tilde x = \lambda x_i + (1-\lambda)x_j,\qquad \tilde y = \lambda y_i + (1-\lambda)y_j,\qquad \lambda\sim\mathrm{Beta}(\alpha,\alpha)](gorsel/k3-form-03.png)

Uygulamada her batch için tek *λ* örneklenir; eşler batch'in rastgele permütasyonudur (ek veri okumaya gerek yok). Makale bu kolaylığı açıkça önerir: tek veri yükleyiciden gelen batch'i karıştırıp kendisiyle karıştırmak, iki yükleyici kullanmak kadar iyi çalışır; makalenin Şekil 1'deki kodu her adımda tek bir *λ* örnekler. Makale ayrıca üç ya da daha çok örneği karıştırmanın ek kazanç getirmediğini ve yalnız aynı sınıftan örnekleri karıştırmanın aynı kazancı sağlamadığını bildirir. *α* → 0 iken mixup sıradan eğitime (ERM) döner.

![Türetme kartı: 4. mixup](gorsel/k3-tur-03.png)

*Türetme kartı: mixup (adımlar numaralı, sonuç kutusu en altta).*

![Beta(α, α) yoğunlukları](gorsel/k3-sek-03.png)

*Şekil 3. Beta(α, α) yoğunluğu, gerçek formülden. α küçükse λ çoğu zaman 0 ya da 1'e yakın (az karışım); α = 1 düzgün; α büyükse λ ≈ 0,5 (güçlü karışım). α = 0,2 eğrisi uçlarda sonsuza gider; çizimde 3,45'te kesildi.*

![mixup elle örnek: iki 2x2 görüntünün 0,7 ve 0,3 ile karışımı](gorsel/k3-sek-04.png)

*Şekil 4. mixup elle örneği (λ = 0,7). Karışık piksel değerleri ve karışık etiket kod çıktısıyla aynıdır.*

#### 5. CutMix

mixup pikselleri tek tek karıştırır; sonuç doğal olmayan "hayalet" görüntüdür. CutMix bir görüntünün dikdörtgen bir bölgesini öbürünün pikselleriyle *değiştirir*. Simgeler: `x_A, x_B` iki görüntü; *M* ∈ {0, 1}ᴴˣᵂ ikili maske (kutu içinde 0, dışında 1); ⊙ eleman çarpımı; *H*, *W* yükseklik ve genişlik.

![Formül: \tilde x = M\odot x_A + (1-M)\odot x_B,\qquad \tilde y = \lambda\,y_A + (1-\lambda)\,y_B,\qquad \lambda = \frac{\sum M}{HW}](gorsel/k3-form-04.png)

![Türetme kartı: 5. CutMix](gorsel/k3-tur-04.png)

*Türetme kartı: CutMix (adımlar numaralı, sonuç kutusu en altta).*

![CutMix: kutu içi B pikselleri ile değiştirilir ve kenarda kırpılır](gorsel/k3-sek-05.png)

*Şekil 5. CutMix, 8×8 örnek (λ = 0,4, merkez (6, 2)). Kenar oranı √0,6 = 0,775 → ⌊8·0,775⌋ = 6, ama kutu üst ve sağ kenardan taştığı için 5×5'e kırpıldı. Etiket ağırlığı kırpılmış alandan hesaplanır: A için 0.609.*

#### 6. Cutout ve Random Erasing

Cutout (DeVries ve Taylor, 2017): görüntüde sabit boyutlu bir kare sıfırlanır (CIFAR-10'da 16×16). Merkez görüntü içinde düzgün rastgele seçilir; makaleye göre karenin kısmen görüntü dışına taşmasına izin vermek iyi sonuç için kritiktir. Ana deneylerde her eğitim görüntüsüne uygulanır. Girdi sıfır ortalamaya normalleştirildiği için sıfır, yaklaşık veri ortalamasıdır. Random Erasing (Zhong ve ark., 2020) makalesi: olasılık *p* = 0,5, alan oranı *s* ∈ [0,02; 0,4], en-boy oranı *r* ∈ [0,3; 1/0,3] aralığından seçilir; kutu görüntü içinde kalmalıdır (kalmazsa yeniden seçilir) ve bölge rastgele piksel değerleriyle doldurulur. Genel tanım: kutunun alan oranı *s* ∼ *U*(*s*ₘᵢₙ, *s*ₘₐₓ), en-boy oranı *r* (torchvision gerçeklemesinde) log-düzgün seçilir; *h* = √(*s* *HW* *r*), *w* = √(*s* *HW*/*r*) (böylece *hw* = *s* *HW* ve *h*/*w* = *r*). Silinen bölge 0, ortalama değer ya da gürültüyle doldurulur. torchvision `RandomErasing` varsayılanları: *p* = 0,5, alan (0,02; 0,33), oran (0,3; 3,3), değer 0.

İkisinde de **etiket değişmez**. Fikir "bölgesel dropout"tur: model tek bir ayırt edici parçaya bağımlı kalamaz. Risk: silinen bölge nesnenin tamamını ya da tek kanıtı kapatırsa etiket yanlış olur.

#### 7. RandAugment

AutoAugment gibi yöntemler dönüşüm ilkelerini (hangi işlem, hangi olasılık, hangi şiddet) ayrı bir arama ile öğrenir. RandAugment aramayı iki sayıya indirir:

- *N*: her görüntüye art arda uygulanacak işlem sayısı.
- *M*: bütün işlemler için ortak şiddet (magnitude).

Algoritma: her görüntü için *N* kez, *K* işlemlik listeden birini *düzgün rastgele* seç ve şiddeti *M* ile uygula. Orijinal makale *K* = 14 işlem kullanır (özdeşlik, otomatik kontrast, eşitleme, döndürme, solarize, renk, posterize, kontrast, parlaklık, keskinlik, x ve y yönünde kesme, x ve y yönünde öteleme). Makalede her işlemin şiddeti 0 ile 10 arası tam sayı ölçeğindedir (bazı deneylerde 0 ile 30); ImageNet'te ResNet-50 için en iyi değerler *N* = 2, *M* = 9. Makale yönlü işlemlerde işaretin nasıl seçildiğini yazmaz; torchvision gerçeklemesi işareti rastgele seçer. Burada *M* şiddettir; CutMix'teki maske değildir. Böylece arama uzayı yalnız (*N*, *M*) ızgarasıdır; küçük bir ızgara doğrulama doğruluğuyla taranır. torchvision `RandAugment` varsayılanları: `num_ops=2`, `magnitude=9`, `num_magnitude_bins=31`.

Her işlem etiketi koruyor mu? Hayır ve bilemez: RandAugment görevden habersizdir. Görevde etiketi bozan işlem varsa (örnek: OCR'da çevirme) listeden çıkar.

#### 8. Test zamanı artırma (TTA)

Çıkarımda tek bir görüntü yerine *T* dönüşmüş kopya (çevrilmiş, kırpılmış, ölçeklenmiş) modele verilir ve olasılıkları ortalanır: *p̄* = (1/*T*) Σₜ₌₁ᵀ softmax(*f*(*a*ₜ(*x*))), *a*ₜ *t*'inci dönüşüm. Neden işe yarar? Her kopyanın tahmini gerçek değer *p*\* artı bir hatadır: *p**t* = *p*\* + *e**t*. *E*[*e*ₜ] = 0, Var(*e*ₜ) = *σ*² ve *s* ≠ *t* için Corr(*e*ₛ, *e*ₜ) = *ρ* olsun.

![Türetme kartı: 8. Test zamanı artırma (TTA)](gorsel/k3-tur-05.png)

*Türetme kartı: Test zamanı artırma (TTA) (adımlar numaralı, sonuç kutusu en altta).*

![TTA ortalamasının hata varyansı, kopya sayısına ve korelasyona göre](gorsel/k3-sek-06.png)

*Şekil 6. Çizgiler σ²[ρ + (1−ρ)/T] formülü; noktalar 100 000 örnekle yapılan benzetim. Hatalar bağımsızsa (ρ = 0) varyans 1/T ile düşer; korelasyon varsa ρσ² tabanında durur.*

#### 9. Tespit ve bölütlemede etiketin de dönüşmesi

Sınıflandırmada etiket görüntünün tamamına aittir; geometrik dönüşüm etiketi değiştirmez. Tespitte (detection) etiket kutulardır; bölütlemede (segmentation) piksel maskesidir. Bunlar görüntüyle *birlikte* dönüşmelidir. Aksi halde kutu nesneyi göstermez.

- **Yatay çevirme:** kutu (*x*₁, *y*₁, *x*₂, *y*₂) → (*W* − *x*₂, *y*₁, *W* − *x*₁, *y*₂). Uçlar yer değiştirir; çünkü *x*₁ < *x*₂ düzenini korumak gerekir.
- **Ölçekleme:** *x* koordinatları *s*ₓ, *y* koordinatları `s_y` ile çarpılır.
- **Kırpma:** kutuyu kırpma kutusunun orijinine göre ötele, sınırlara kes. Görünen alan çok küçüldüyse (örneğin %25'in altına) kutuyu at.
- **Döndürme:** kutunun dört köşesini (*x*′, *y*′)ᵀ = *R*(*φ*) (*x* − *c*) + *c* ile döndür; yeni kutu, bu dört noktayı kapsayan eksene hizalı en küçük dikdörtgendir. Kutu *kabarır*: nesne gerçekten büyümedi, kutu gevşedi (Şekil 7). Büyük açıda tespit etiketi gürültülü olur.
- **Maske:** görüntüye uygulanan aynı geometrik dönüşüm maskeye de uygulanır; enterpolasyon *en yakın komşu* olmalıdır (ara sınıf indeksi üretmesin). Renk dönüşümleri yalnız görüntüye uygulanır, maskeye uygulanmaz.
- **Anahtar noktalar:** yatay çevirmede sol ve sağ göz gibi çiftlerin etiketleri *yer değiştirir* (kod bölümündeki kutu işlemine ek bir adım).
- **mixup/CutMix ile tespit:** kutular iki görüntüden birleştirilir; CutMix'te kutuları maskeye göre kesmek gerekir. Bu dersin kodu sınıflandırma içindir.

![Kutunun yatay çevirmede ve 30 derece döndürmede dönüşümü](gorsel/k3-sek-07.png)

*Şekil 7. Solda yatay çevirme: kutunun uçları yer değiştirir, boyut aynı kalır. Sağda 30° döndürme (merkez çevresinde): nesnenin dönmüş köşeleri (yeşil) yeni, eksene hizalı kutunun (turuncu) içinde kalır; kutunun alanı yaklaşık 1,9 kat artar.*

### Elle örnek

#### mixup: 2×2 görüntü, *λ* = 0,7

`A = [[0,2, 0,8], [0,5, 0,1]]` (sınıf 1), `B = [[1,0, 0], [0,4, 0,6]]` (sınıf 3), *C* = 3 sınıf.

![Türetme kartı: mixup: 2×2 görüntü, λ = 0,7](gorsel/k3-tur-06.png)

*Türetme kartı: mixup: 2×2 görüntü, λ = 0,7 (adımlar numaralı).*

#### CutMix: 4×4, *λ* = 0,5625

*A* her yerde 1 (etiket sınıf 1), *B* her yerde 0 (sınıf 2).

![Türetme kartı: CutMix: 4×4, λ = 0,5625](gorsel/k3-tur-07.png)

*Türetme kartı: CutMix: 4×4, λ = 0,5625 (adımlar numaralı).*

Kırpılma örneği: *λ* = 0,5, merkez (3, 0). Kenar oranı √(0,5) = 0,7071, `r_w = r_h = ⌊2,83⌋ = 2`. Kutu: *x* ∈ [2, 4], *y* ∈ [−1, 1] → [0, 1]. Alan 2×1 = 2. Gerçek *λ* = 1 − 2/16 = 0,875, istenen 0,5. Düzeltmeyi unutursan etiket *B*'ye 0,5 verir, görüntüde *B*'nin payı yalnız 0,125.

#### Kutu: yatay çevirme ve 30° döndürme

Görüntü 200×150, kutu (30, 40, 110, 100).

![Türetme kartı: Kutu: yatay çevirme ve 30° döndürme](gorsel/k3-tur-08.png)

*Türetme kartı: Kutu: yatay çevirme ve 30° döndürme (adımlar numaralı).*

### Kod: sıfırdan

Aşağıdaki dosya tek başına çalışır (yalnız NumPy). `artirma.py` olarak kaydet. Bütün ölçümler yukarıdaki türetmelerle ve elle örneklerle karşılaştırılır.

```
import math
import numpy as np


# ====================== 1. mixup ======================
def mixup(x, y, alpha, rng, lam=None):
    """x: (N, ...) görüntüler, y: (N, C) tek-sıcak etiketler.
    Her batch için tek bir lambda ~ Beta(alpha, alpha); eşi batch'in karıştırılmış kopyası."""
    if lam is None:
        lam = rng.beta(alpha, alpha) if alpha > 0 else 1.0   # alpha = 0: mixup kapalı
    perm = rng.permutation(len(x))                            # her örneğe bir eş seç
    x_k = lam * x + (1.0 - lam) * x[perm]                     # piksel piksel doğrusal karışım
    y_k = lam * y + (1.0 - lam) * y[perm]                     # etiketler de aynı oranda
    return x_k, y_k, lam, perm


# ====================== 2. CutMix ======================
def kutu_ornekle(H, W, lam, rng, cx=None, cy=None):
    """Alanı yaklaşık (1 - lam) olan, en-boy oranı görüntüyle aynı kutuyu seç."""
    kesme_orani = math.sqrt(1.0 - lam)                        # r_w / W = r_h / H = sqrt(1 - lam)
    kw, kh = int(W * kesme_orani), int(H * kesme_orani)       # kutunun genişliği ve yüksekliği
    if cx is None:
        cx, cy = rng.integers(0, W), rng.integers(0, H)       # merkez görüntü içinde her yerde olabilir
    x1, x2 = np.clip([cx - kw // 2, cx + kw // 2], 0, W)      # kenara taşan kısmı kes
    y1, y2 = np.clip([cy - kh // 2, cy + kh // 2], 0, H)
    return int(x1), int(y1), int(x2), int(y2)


def cutmix(x, y, alpha, rng, lam=None, cx=None, cy=None):
    """x: (N, H, W) ya da (N, H, W, kanal); y: (N, C) tek-sıcak."""
    N, H, W = x.shape[:3]
    if lam is None:
        lam = rng.beta(alpha, alpha)
    perm = rng.permutation(N)
    x1, y1, x2, y2 = kutu_ornekle(H, W, lam, rng, cx, cy)
    x_k = x.copy()
    x_k[:, y1:y2, x1:x2] = x[perm][:, y1:y2, x1:x2]           # kutunun içini eşin pikselleriyle değiştir
    lam_gercek = 1.0 - (x2 - x1) * (y2 - y1) / (H * W)        # kırpılmış kutunun GERÇEK alanından lambda
    y_k = lam_gercek * y + (1.0 - lam_gercek) * y[perm]
    return x_k, y_k, lam_gercek, (x1, y1, x2, y2), perm


# ====================== 3. Cutout ve Random Erasing ======================
def cutout(img, boyut, rng):
    """Boyutu sabit kare; merkezi rastgele; etiket değişmez."""
    H, W = img.shape[:2]
    cy, cx = rng.integers(0, H), rng.integers(0, W)
    y1, y2 = max(cy - boyut // 2, 0), min(cy + boyut // 2, H)
    x1, x2 = max(cx - boyut // 2, 0), min(cx + boyut // 2, W)
    cikti = img.copy()
    cikti[y1:y2, x1:x2] = 0.0
    return cikti


def random_erasing(img, rng, p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3)):
    """Rastgele alan ve en-boy oranlı dikdörtgen sil (torchvision RandomErasing varsayılanlarına benzer)."""
    if rng.random() >= p:                                      # olasılık 1-p ile hiçbir şey yapma
        return img
    H, W = img.shape[:2]
    for _ in range(10):                                        # uygun kutu bulana kadar en çok 10 deneme
        alan = H * W * rng.uniform(*scale)                     # silinecek alan
        oran = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))   # log-düzgün en-boy oranı
        h, w = int(round(math.sqrt(alan * oran))), int(round(math.sqrt(alan / oran)))
        if 0 < h < H and 0 < w < W:
            y1, x1 = rng.integers(0, H - h + 1), rng.integers(0, W - w + 1)
            cikti = img.copy()
            cikti[y1:y1 + h, x1:x1 + w] = 0.0
            return cikti
    return img


# ====================== 4. Kutu (bounding box) dönüşümleri ======================
def kutu_cevir(kutu, W):
    x1, y1, x2, y2 = kutu
    return (W - x2, y1, W - x1, y2)                            # yatay çevirme: x -> W - x, uçlar yer değiştirir

def kutu_dondur(kutu, aci_derece, merkez):
    """Dört köşeyi döndür, yeni eksene hizalı en küçük kutuyu döndür."""
    x1, y1, x2, y2 = kutu
    a = math.radians(aci_derece)
    c, s = math.cos(a), math.sin(a)
    kose = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=float) - merkez
    R = np.array([[c, -s], [s, c]])
    yeni = kose @ R.T + merkez                                 # (x', y') = R (x - c) + c
    return (*yeni.min(0), *yeni.max(0))


# ====================== 5. Ölçümler ======================
def beta_istatistik(alpha, n=400_000, seed=0):
    rng = np.random.default_rng(seed)
    l = rng.beta(alpha, alpha, n)
    return l.mean(), l.var(), 1.0 / (4 * (2 * alpha + 1))     # ölçülen ort., ölçülen var., kuramsal var.

def cutmix_lambda_kaymasi(alpha=1.0, H=32, W=32, n=20000, seed=0):
    """Kutu kırpılınca gerçek lambda, örneklenen lambda'dan ne kadar büyük?"""
    rng = np.random.default_rng(seed)
    fark = []
    for _ in range(n):
        lam = rng.beta(alpha, alpha)
        x1, y1, x2, y2 = kutu_ornekle(H, W, lam, rng)
        fark.append((1 - (x2 - x1) * (y2 - y1) / (H * W)) - lam)
    return float(np.mean(fark))

def gurultu_ve_l2(seed=0):
    """Girdiye N(0, s^2) gürültü eklemek = (y - w.x)^2 + s^2 ||w||^2 beklenen kaybı = ridge."""
    rng = np.random.default_rng(seed)
    N, d, s = 30, 5, 0.3
    X = rng.normal(size=(N, d))
    y = X @ rng.normal(size=d) + rng.normal(0, 0.2, N)
    w_ridge = np.linalg.solve(X.T @ X + N * s**2 * np.eye(d), X.T @ y)   # kapalı çözüm
    kopya = 4000                                              # her örnek için bu kadar gürültülü kopya
    Xa = np.repeat(X, kopya, axis=0) + rng.normal(0, s, (N * kopya, d))
    ya = np.repeat(y, kopya)
    w_aug, *_ = np.linalg.lstsq(Xa, ya, rcond=None)            # artırılmış veride sıradan en küçük kareler
    return w_ridge, w_aug

def tta_varyansi(rho, T, n=200_000, seed=0):
    """Hata ilişkisi rho olan T tahminin ortalamasının varyansı: sigma^2 (rho + (1-rho)/T), sigma = 1."""
    rng = np.random.default_rng(seed)
    ortak = rng.normal(size=n)
    e = np.sqrt(rho) * ortak[:, None] + np.sqrt(1 - rho) * rng.normal(size=(n, T))
    return e.mean(1).var(), rho + (1 - rho) / T


def main():
    np.set_printoptions(precision=4, suppress=True)
    rng = np.random.default_rng(0)

    print("== mixup: elle örnek (2x2 görüntü, lambda = 0.7) ==")
    A = np.array([[0.2, 0.8], [0.5, 0.1]]); B = np.array([[1.0, 0.0], [0.4, 0.6]])
    x = np.stack([A, B]); y = np.array([[1.0, 0, 0], [0, 0, 1.0]])
    xk = 0.7 * A + 0.3 * B
    print(xk)
    yk = 0.7 * y[0] + 0.3 * y[1]
    print("karışık etiket:", yk)
    p = np.array([0.5, 0.2, 0.3])
    print("CE =", round(float(-(yk * np.log(p)).sum()), 4), " gradyan p - y:", p - yk)

    print("== mixup: toplu çağrı, lambda = 1 ise girdi değişmez ==")
    xb = rng.random((4, 8, 8)); yb = np.eye(4)
    xk, yk, lam, perm = mixup(xb, yb, 1.0, np.random.default_rng(1), lam=1.0)
    print("fark:", float(np.abs(xk - xb).max()), "etiket toplamı:", yk.sum(1))

    print("== Beta(alpha, alpha): ortalama, varyans (ölçülen / kuram) ==")
    for a in [0.2, 1.0, 4.0]:
        m, v, kv = beta_istatistik(a)
        print(f"alpha={a}: ort={m:.4f}  var={v:.4f}  kuram var={kv:.4f}")

    print("== CutMix: elle örnek (4x4, A hep 1, B hep 0) ==")
    xa = np.stack([np.ones((4, 4)), np.zeros((4, 4))]); ya = np.eye(2)
    # lambda = 0.5625 -> kesme oranı 0.6614 -> int(4*0.6614) = 2; merkez (cx=2, cy=2): kutu x 1..3, y 1..3
    xk, yk, lg, kutu, perm = cutmix(xa, ya, 1.0, rng, lam=0.5625, cx=2, cy=2)
    print("kutu (x1,y1,x2,y2):", kutu, " gerçek lambda:", lg)
    print(xk[0])
    print("etiket (A için):", yk[0])
    # lambda = 0.5, merkez köşede: kutu kırpılır
    xk, yk, lg, kutu, perm = cutmix(xa, ya, 1.0, rng, lam=0.5, cx=3, cy=0)
    print("kırpılan kutu:", kutu, " örneklenen lambda 0.5, gerçek lambda:", lg)

    print("== CutMix: gerçek lambda ortalama olarak örneklenenden büyük (32x32, alpha = 1) ==")
    print("E[lam_gercek - lam] =", round(cutmix_lambda_kaymasi(), 4))

    print("== Cutout ve Random Erasing ==")
    img = np.ones((32, 32))
    r1 = cutout(img, 16, np.random.default_rng(3))
    print("Cutout silinen piksel:", int((r1 == 0).sum()))
    sil = [int((random_erasing(img, np.random.default_rng(s)) == 0).sum()) for s in range(2000)]
    sil = np.array(sil)
    print("Random Erasing: silinmeyen oran:", round(float((sil == 0).mean()), 3),
          " silineni ortalama alan oranı:", round(float(sil[sil > 0].mean() / 1024), 3))

    print("== Kutu dönüşümleri (görüntü 200x150, kutu (30,40,110,100)) ==")
    k = (30, 40, 110, 100)
    print("yatay çevirme:", kutu_cevir(k, 200))
    d = kutu_dondur(k, 30, np.array([100.0, 75.0]))
    print("30 derece döndürme:", tuple(round(float(v), 2) for v in d))
    print("alan: önce", 80 * 60, " sonra", round(float((d[2] - d[0]) * (d[3] - d[1])), 1))

    print("== Girdi gürültüsü = L2 (ridge) ==")
    wr, wa = gurultu_ve_l2()
    print("ridge      :", wr)
    print("gürültülü  :", wa)
    print("en büyük fark:", round(float(np.abs(wr - wa).max()), 4))

    print("== TTA varyansı: ölçülen / kuram ==")
    for rho in [0.0, 0.5]:
        for T in [1, 4, 16]:
            o, ku = tta_varyansi(rho, T)
            print(f"rho={rho} T={T:2d}: ölçülen {o:.4f}  kuram {ku:.4f}")


if __name__ == "__main__":
    main()
```

Beklenen çıktı (bu makinede çalıştırıldı):

```
== mixup: elle örnek (2x2 görüntü, lambda = 0.7) ==
[[0.44 0.56]
 [0.47 0.25]]
karışık etiket: [0.7 0.  0.3]
CE = 0.8464  gradyan p - y: [-0.2  0.2  0. ]
== mixup: toplu çağrı, lambda = 1 ise girdi değişmez ==
fark: 0.0 etiket toplamı: [1. 1. 1. 1.]
== Beta(alpha, alpha): ortalama, varyans (ölçülen / kuram) ==
alpha=0.2: ort=0.4996  var=0.1785  kuram var=0.1786
alpha=1.0: ort=0.5007  var=0.0833  kuram var=0.0833
alpha=4.0: ort=0.4998  var=0.0278  kuram var=0.0278
== CutMix: elle örnek (4x4, A hep 1, B hep 0) ==
kutu (x1,y1,x2,y2): (1, 1, 3, 3)  gerçek lambda: 0.75
[[1. 1. 1. 1.]
 [1. 0. 0. 1.]
 [1. 0. 0. 1.]
 [1. 1. 1. 1.]]
etiket (A için): [0.75 0.25]
kırpılan kutu: (2, 0, 4, 1)  örneklenen lambda 0.5, gerçek lambda: 0.875
== CutMix: gerçek lambda ortalama olarak örneklenenden büyük (32x32, alpha = 1) ==
E[lam_gercek - lam] = 0.201
== Cutout ve Random Erasing ==
Cutout silinen piksel: 150
Random Erasing: silinmeyen oran: 0.496  silineni ortalama alan oranı: 0.174
== Kutu dönüşümleri (görüntü 200x150, kutu (30,40,110,100)) ==
yatay çevirme: (90, 40, 170, 100)
30 derece döndürme: (26.88, 9.69, 126.16, 101.65)
alan: önce 4800  sonra 9130.1
== Girdi gürültüsü = L2 (ridge) ==
ridge      : [-0.1299  0.0575 -0.7089 -0.4362 -0.0402]
gürültülü  : [-0.1298  0.0581 -0.7076 -0.4369 -0.0401]
en büyük fark: 0.0013
== TTA varyansı: ölçülen / kuram ==
rho=0.0 T= 1: ölçülen 1.0032  kuram 1.0000
rho=0.0 T= 4: ölçülen 0.2501  kuram 0.2500
rho=0.0 T=16: ölçülen 0.0625  kuram 0.0625
rho=0.5 T= 1: ölçülen 1.0002  kuram 1.0000
rho=0.5 T= 4: ölçülen 0.6262  kuram 0.6250
rho=0.5 T=16: ölçülen 0.5328  kuram 0.5312
```

Çıktıyı oku:

- mixup matrisi ve kaybı elle örnekle aynı (0,44; 0,56; 0,47; 0,25; CE 0,8464).
- *λ* = 1 iken girdi hiç değişmez: mixup'ın sınır durumu.
- Beta varyansı ölçülen ve kuramsal değerlerle uyuşuyor (0,1785 / 0,1786 gibi).
- CutMix elle örneği: ortada 2×2 sıfır bloğu ve etiket (0,75; 0,25). Kırpılan kutuda gerçek *λ* 0,875.
- `E[λ_(gerçek) − λ] ≈ 0,20`: CutMix'te düzeltmeyi atlamak etiketi ciddi biçimde bozar.
- Cutout 16×16 karenin kenara taşmadığı durumda 256 piksel siler; bu çalıştırmada merkez kenara yakın seçildiği için 150 piksel silindi (kenar kırpması).
- Random Erasing: 2000 denemenin yaklaşık yarısında hiçbir şey silinmedi (*p* = 0,5); silindiğinde ortalama alan oranı 0,174 (aralık 0,02–0,33 içinde).
- Girdi gürültüsü ile eğitilen doğrusal model, ridge kapalı çözümüne 10⁻³ içinde yaklaştı: bölüm 1'in ispatı.
- TTA varyansı kuramla örtüşüyor; *ρ* = 0,5 iken *T* = 16 bile 0,53'ün altına inmiyor (sınır *ρσ*² = 0,5).

**PyTorch karşılıkları** (RTX 5070 Ti makinesinde, PyTorch 2.15 (CUDA 13.2) ve torchvision 0.29 ile çalıştırıldı; dönüşümler CPU'da koştu; imzalar ve varsayılanlar çıktıyla doğrulandı): `torchvision.transforms.v2.RandomResizedCrop` (`scale=(0.08, 1.0)`, `ratio=(3/4, 4/3)`), `RandomHorizontalFlip`, `ColorJitter`, `RandomErasing` (`p=0.5`, `scale=(0.02, 0.33)`, `ratio=(0.3, 3.3)`, `value=0`; oran log-düzgün örneklenir), `RandAugment` (`num_ops=2`, `magnitude=9`, `num_magnitude_bins=31`; 14 işlem). mixup ve CutMix için `torchvision.transforms.v2.MixUp` ve `v2.CutMix` (`alpha=1.0`). Etiket tamsayı (`(batch_size,)`) ise `num_classes` zorunludur: yapıcıda `None` kalabilir, ama çağrıda `ValueError: num_classes must be passed if the labels are index-based (1D)` çıkar. Etiket tek-sıcağa dönüşür. `CutMix` *batch* üzerinde çalışır; tek görüntü ve skaler etiketle çağırınca `ValueError` verir. Eşler batch içinde ardışık örneklerdir (`x.roll(1, 0)`: örnek *i*, örnek *i* − 1 ile eşlenir); belge bunun bir uygulama ayrıntısı olduğunu, garanti olmadığını söyler. Bu yüzden batch karıştırılmış olmalı. `MixUp` çıkışı *λx* + (1 − *λ*) *x*.roll(1, 0) ile aynıdır (fark 0,0). CutMix etiket ağırlığı kırpılmış gerçek alan oranıdır (aşağıdaki denemede 0,75 = 0,75). Aynı koşulda gerçek *λ*, örneklenenden büyük çıkar: 32×32 görüntü ve *α* = 1 için torchvision'ın düzeltilmiş *λ* ortalaması 0,70 (örneklenen *λ* ortalaması 0,5).

```
﻿import torch, torchvision
from torchvision.transforms import v2
torch.manual_seed(0)
x = torch.rand(8, 3, 32, 32); y = torch.arange(8) % 4
for sinif in (v2.MixUp, v2.CutMix):
    xo, yo = sinif(alpha=1.0, num_classes=4)(x, y)
    print(sinif.__name__, tuple(xo.shape), tuple(yo.shape), "satır toplamı 1:", bool(torch.allclose(yo.sum(1), torch.ones(8))))
    print("  ilk iki etiket satırı:", [[round(v, 3) for v in r] for r in yo[:2].tolist()])
    try: sinif(alpha=1.0)(x, y)
    except ValueError as e: print("  num_classes yok:", e)
    try: sinif(alpha=1.0, num_classes=4)(x[0], y[0])
    except ValueError as e: print("  tek görüntü:", str(e)[:60], "...")
# MixUp: lam*x + (1-lam)*x.roll(1,0)
xo, yo = v2.MixUp(alpha=1.0, num_classes=4)(x, y)
lam = yo[0, y[0]].item()
print("MixUp fark:", float((xo - (lam * x + (1 - lam) * x.roll(1, 0))).abs().max()))
# CutMix: etiket ağırlığı = görünen alan oranı
xa = torch.arange(4).float().view(4, 1, 1, 1).expand(4, 1, 8, 8) + 1
ya = torch.arange(4)
xo, yo = v2.CutMix(alpha=1.0, num_classes=4)(xa, ya)
for i in range(2):
    print(f"  örnek {i}: kendi piksel oranı {(xo[i] == xa[i]).float().mean().item():.4f}  etiket ağırlığı {yo[i, ya[i]].item():.4f}")
# RandomErasing
re = v2.RandomErasing(p=1.0); img = torch.ones(3, 100, 100)
al = []
for _ in range(2000):
    al.append((re(img)[0] == 0).float().mean().item())
al = torch.tensor(al); print("RandomErasing alan min/ort/maks:", round(al.min().item(), 4), round(al.mean().item(), 3), round(al.max().item(), 4))
# RandAugment
ra = v2.RandAugment(); u = (torch.rand(3, 32, 32) * 255).to(torch.uint8)
o = ra(u); print("RandAugment", tuple(o.shape), o.dtype, ra.num_ops, ra.magnitude, ra.num_magnitude_bins)
rr = v2.RandomResizedCrop(24); print("RandomResizedCrop", rr.scale, rr.ratio)
```

```
MixUp (8, 3, 32, 32) (8, 4) satır toplamı 1: True
  ilk iki etiket satırı: [[0.476, 0.0, 0.0, 0.524], [0.524, 0.476, 0.0, 0.0]]
  num_classes yok: num_classes must be passed if the labels are index-based (1D)
  tek görüntü: labels should be index based with shape (batch_size,) or pro ...
CutMix (8, 3, 32, 32) (8, 4) satır toplamı 1: True
  ilk iki etiket satırı: [[0.902, 0.0, 0.0, 0.098], [0.098, 0.902, 0.0, 0.0]]
  num_classes yok: num_classes must be passed if the labels are index-based (1D)
  tek görüntü: labels should be index based with shape (batch_size,) or pro ...
MixUp fark: 0.0
  örnek 0: kendi piksel oranı 0.7500  etiket ağırlığı 0.7500
  örnek 1: kendi piksel oranı 0.7500  etiket ağırlığı 0.7500
RandomErasing alan min/ort/maks: 0.0196 0.176 0.3348
RandAugment (3, 32, 32) torch.uint8 2 9 31
RandomResizedCrop (0.08, 1.0) (0.75, 1.3333333333333333)
```

Okuma: `RandomErasing(p=1.0)` silinen alanı 0,02-0,33 aralığında bırakır (tam sayı yuvarlaması uçta küçük taşma yapar: 0,0196 ve 0,3348); ortalama 0,176, bölüm 6'daki NumPy sonucuna (0,174) yakındır. `RandAugment` çıkışı uint8 kalır. Çıktıdaki sayılar tohum 0 içindir; tohum değişince etiket oranları değişir, yapı aynı kalır.

### Sık yapılan hatalar

**Hata 1.** Artırmayı bölmeden önce yapmak. Belirti: test doğruluğu gerçeğinden yüksek. Neden: aynı görüntünün kopyaları eğitimde de testte de. Düzeltme: önce böl; artırmayı yalnız eğitim akışına koy.

**Hata 2.** Doğrulama ve teste rastgele artırma uygulamak. Belirti: doğrulama kaybı her çalıştırmada değişir. Düzeltme: doğrulamada yalnız deterministik ön işleme (yeniden boyutlandırma, ortalama çıkarma). TTA kullanıyorsan bilinçli ve sabit dönüşümlerle yap.

**Hata 3.** Etiketi bozan dönüşüm. Belirti: eğitim doğruluğu yükselmiyor ya da belirli sınıflar karışıyor. Neden: 6/9, b/d, sağ/sol. Düzeltme: dönüşüm listesini görevle birlikte denetle (bölüm 2).

**Hata 4.** Tespitte görüntüyü çevirip kutuyu çevirmemek. Belirti: kutular nesnenin yerine göre yansıma konumunda. Düzeltme: geometrik dönüşümleri görüntü ve kutuya *aynı* parametrelerle uygula; kutuyu da dönüştüren bir artırma kitaplığı kullan ve çıktıyı çizerek gözle denetle.

**Hata 5.** CutMix'te *λ*'yı kırpılmış alandan hesaplamamak. Belirti: yok denecek kadar sessiz; model biraz daha kötü. Neden: etiket ağırlığı ile görünür alan uyuşmuyor. Düzeltme: kod bölümündeki `lam_gercek`.

**Hata 6.** Artırmayı çok güçlü seçmek. Belirti: eğitim kaybı yüksek kalır, eksik öğrenme. Neden: artırılmış dağılım gerçek dağılımdan çok uzak. Düzeltme: şiddeti düşür; mixup *α* ve RandAugment *M* için doğrulama taraması yap.

**Hata 7.** mixup/CutMix ile kaybı yanlış okumak. Belirti: kayıp hiç sıfıra yaklaşmıyor. Neden: karışık hedefin entropisi sıfır değil (label smoothing gibi). Düzeltme: doğruluğu karışımsız doğrulama kümesinde ölç.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** mixup'ta λ = 0,8 seçildi. A görüntüsünde bir pikselin değeri 0,5, B'de 0,9. Karışık pikselin değeri nedir?

a) 0,70 (iki değerin basit ortalaması)

b) 0,58 (0,8·0,5 + 0,2·0,9 toplamı)

c) 0,82 (0,2·0,5 + 0,8·0,9 toplamı)

d) 0,40 (0,8·0,5, B hesaba girmeden)

**Soru 2.** 32×32 görüntüde CutMix kutusu 16×8 piksel (kırpmadan sonra) ve B'den yapıştırıldı. A etiketinin ağırlığı nedir?

a) 0,125 (kutunun alan oranı)

b) 0,500 (yarım yarıya karışım)

c) 0,750 (kenar oranı hesabından)

d) 0,875 (1 − 128/1024, alan oranından)

**Soru 3.** Hangi görevde yatay çevirme etiketi bozabilir?

a) Plaka okuma: karakterler ayna görüntüsüne dönüşür

b) Kedi/köpek sınıflandırma: hayvan sola ya da sağa bakar

c) Doku sınıflandırma: desen yatay çevrilince benzer kalır

d) Gökyüzü/deniz ayrımı: bölge sınırı yatay çizgidir

**Soru 4.** TTA'da T = 4 kopya kullanılıyor; her tahminin hata varyansı σ² = 1 ve çiftler arası korelasyon ρ = 0,5. Ortalamanın hata varyansı kaçtır?

a) 0,250 (1/T, kopyalar bağımsız imiş gibi)

b) 0,500 (yalnız ρσ², T'yi yok sayarak)

c) 0,625 (ρ + (1−ρ)/T ile hesaplanan)

d) 1,000 (TTA varyansı hiç değiştirmez)

**Soru 5.** Genişliği W = 200 olan görüntüde kutu (x₁,y₁,x₂,y₂) = (30,40,110,100) yatay çevriliyor. Yeni kutu nedir?

a) (170, 40, 90, 100) — x₁' = W − x₁, x₂' = W − x₂

b) (90, 40, 170, 100) — x₁' = W − x₂, x₂' = W − x₁

c) (30, 60, 110, 120) — y koordinatları çevrilir

d) (−110, 40, −30, 100) — x'in işareti değişir

### Kendin yap

1. **Kaynağa bakmadan yaz.** `mixup` ve `cutmix` fonksiyonlarını yaz. Beklenen: *λ* = 1 iken girdi değişmez; etiket toplamı her satırda 1; elle örnekteki sayılar (0,44; 0,56; 0,47; 0,25 ve `λ_(gerçek) = 0,75`) birebir çıkar.
2. **Bozup ölç.** CutMix'te *λ* düzeltmesini kaldır (örneklenen *λ*'yı etikete ver). Her örnek için |*λ*ₑₜᵢₖₑₜ − *λ*ₐₗₐₙ| değerini 10 000 kez ölç ve ortalamasını yaz. Kendi görüntü boyutunda (örneğin 224×224) *α* = 1 ile sonucu 32×32 ile karşılaştır.
3. **Medium yazısı.** Başlık: "mixup ve CutMix etiketi nasıl karıştırır: gerçek λ'yı hesaplamak". Üç şekil fikri: (1) iki görüntü ve karışık etiket çubuğu (kendi görüntülerinle); (2) CutMix'te kırpılan kutu için örneklenen *λ* ve gerçek *λ* dağılımları (10 000 örnek histogramı); (3) 6'nın 9'a dönmesi gibi, görevine özgü etiketi bozan dönüşüm örnekleri.

## Konu 4: Kayıp yüzeyi: keskinlik, SAM, grokking, lottery ticket

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 3.3).** Eğrilik (özdeğer) *λ* olan ikinci dereceden bir kayıpta sabit öğrenme oranı *η* ile gradyan inişi hangi koşulda yakınsar?

**Soru 2 (Ders 3.1).** Gradyan vektörü neden en dik artış yönüdür?

**Soru 3 (Konu 2).** Ağırlık sönümü her adımda ağırlıklara ne yapar? Büyük normlu ağırlıklar için bunun anlamı nedir?

### Neden gerekli

Derslerde hep şunu yaptık: kaybı en aza indir. Ama aynı eğitim kaybına ulaşan iki çözüm çok farklı test kaybı verebilir. Eniyileyici (optimizer), öğrenme oranı ve batch boyutu *hangi* minimuma gideceğimizi etkiler.

Kayıp yüzeyinin (loss landscape) şeklini anlamak şu soruları cevaplar:

- Eğitim neden bazen durmuş gibi görünür? (eyer noktaları, düz bölgeler)
- Öğrenme oranını artırınca neden ıraksar? (en büyük eğrilik)
- Küçük batch neden bazen daha iyi genelleştirir? (gürültü, keskinlik)
- SAM gibi yöntemler neyi eniyiler?
- Neden eğitim kaybı sıfırken doğrulama doğruluğu ancak çok sonra yükselebilir (grokking)?
- Büyük ağın içinde küçük bir ağ var mı (lottery ticket)?

Uyarı: bu ders, kesin sonuçlarla açık araştırma sorularını ayrı tutar. "Düz minimum iyi genelleşir" görüşü sezgisel olarak çekicidir ama kanıtlanmış bir yasa değildir; bölüm 3'te nedenini hesapla göreceksin.

### Sezgi

Kayıp yüzeyi, *n* parametreli ağda *n* boyutlu bir manzaradır; yükseklik kayıptır. Bir kritik noktada (gradyan sıfır) yüzey her yönde farklı eğilebilir. Eğrilik, o yönde yüzeyin ne kadar hızlı kıvrıldığıdır. Şekil 1 üç eğriliği gösterir: eğrilik büyükse vadi dar (keskin), küçükse geniş (düz).

![Üç farklı eğrilikte minimum çevresi](gorsel/k4-sek-01.png)

*Şekil 1. L = ½ λ δ² parabolleri. Eğrilik λ büyüdükçe vadi daralır. Aynı sapma δ için kayıp artışı λ ile orantılıdır (formülden çizildi; 4'te kesildi).*

Eyer noktasında bir yönde yüzey yukarı, bir yönde aşağı kıvrılır. Gradyan sıfırdır ama bu nokta minimum değildir. Şekil 2, *f*(*x*, *y*) = *x*² + 3*xy* + *y*² fonksiyonunun iki özyöndeki kesitini gösterir.

![x²+3xy+y² fonksiyonunun iki özyöndeki kesiti](gorsel/k4-sek-02.png)

*Şekil 2. f(x,y) = x² + 3xy + y² fonksiyonunun iki özvektör yönünde kesiti: f = ½ λ t² (λ = 5 ve λ = −1). Bir yönde yukarı, bir yönde aşağı: eyer noktası.*

### Matematik: adım adım

#### 1. Minimum, maksimum, eyer: Hessian ile

Simgeler: *L*(*θ*) kayıp, *θ* ∈ ℝ*n* parametreler, *g* = ∇*L*(*θ*) gradyan, *H* = ∇²*L*(*θ*) Hessian (*H*ᵢⱼ = ∂²*L*/∂*θ*ᵢ∂*θ*ⱼ; simetrik *n*×*n* matris).

![Türetme kartı: 1. Minimum, maksimum, eyer: Hessian ile](gorsel/k4-tur-01.png)

*Türetme kartı: Minimum, maksimum, eyer: Hessian ile (adımlar numaralı).*

- Bütün *λ*ᵢ > 0: yerel minimum (her yönde yukarı).
- Bütün *λ*ᵢ < 0: yerel maksimum.
- İşaretler karışık: eyer noktası. Negatif *λ*ᵢ yönünde kayıp azalır; gradyan sıfır olsa da orada kalmak zorunda değilsin.
- Bazı *λ*ᵢ = 0: bu yönde ikinci mertebe bilgi yok; düz yön. Aşırı parametreli ağlarda çok sayıda sıfıra yakın özdeğer gözlenir.

**Elle örnek.** *f*(*x*, *y*) = *x*² + 3*xy* + *y*². Gradyan (2*x* + 3*y*, 3*x* + 2*y*); (0, 0) kritik nokta. Hessian `H = [[2, 3], [3, 2]]`. Özdeğer denklemi det(*H* − *λI*) = (2 − *λ*)² − 9 = 0 ⇒ 2 − *λ* = ±3 ⇒ *λ* = 5 ve *λ* = −1. Özvektörler: *λ* = 5 için (1, 1)/√2; *λ* = −1 için (1, −1)/√2. İşaretler karışık: eyer. Denetim: (1, −1)/√2 yönünde *x* = *t*/√2, *y* = −*t*/√2: *f* = *t*²/2 + *t*²/2 − 3*t*²/2 = −*t*²/2 = (1/2)(−1)*t*². Formülle uyuşuyor. Kod çıktısı da [−1, 5] verir.

**Yüksek boyutta eyer sezgisi.** Her özdeğerin işaretini bağımsız yazı-tura gibi düşünürsen *n* boyutta hepsinin pozitif olma olasılığı 2⁻ⁿ'dir; kritik noktaların çoğu eyer çıkar. Bu bir *sezgi* (işaretler gerçekte bağımsız değil); yine de pratikte "tuzak" olan şey çoğunlukla yerel minimum değil, eyer ve düz bölgelerdir.

**Hessian'ı hesaplamak.** *n* milyonlarca ise *H* kurulamaz (*n*² eleman). En büyük özdeğer yine bulunur:

![Türetme kartı: 1. Minimum, maksimum, eyer: Hessian ile](gorsel/k4-tur-02.png)

*Türetme kartı: Minimum, maksimum, eyer: Hessian ile (adımlar numaralı).*

Not: güç yinelemesi |*λ*|'nın en büyüğünü bulur. Minimumda bu çoğunlukla *λ*ₘₐₓ'tır.

#### 2. Keskinlik, öğrenme oranı ve genelleme açığı

**Öğrenme oranı üst sınırı.** Ders 3.3: *η* < 2/*λ*ₘₐₓ gerekir. Yani sabit *η* ile tam batch gradyan inişi yalnız *λ*ₘₐₓ < 2/*η* olan minimumlarda kararlı kalabilir. Keskin minimumlar (büyük *λ*ₘₐₓ) büyük *η* ile erişilemez. Gözlem (kesin teorem değil): tam batch eğitimde *λ*ₘₐₓ çoğunlukla 2/*η* civarına kadar yükselir ve orada salınır (Cohen ve ark., 2021, "kararlılığın kıyısı", edge of stability).

**Neden düz minimum genellemeyi iyileştirebilir? (heuristik model).** Test kaybı yüzeyini, eğitim yüzeyinin küçük bir *δ* kadar kaymış hâli say: `L_(test) (θ) ≈ L_(eğitim) (θ + δ)`. Veri örnekleme farkı *δ*'yı üretir.

![Türetme kartı: 2. Keskinlik, öğrenme oranı ve genelleme açığı](gorsel/k4-tur-03.png)

*Türetme kartı: Keskinlik, öğrenme oranı ve genelleme açığı (adımlar numaralı, sonuç kutusu en altta).*

#### 3. "Düz minimum" görüşüne eleştiri: yeniden ölçekleme

Keskinlik parametrelerin ölçeğine bağlıdır. En küçük örnek: iki parametreli, tek hedefli model. Simgeler: *a*, *b* iki skaler ağırlık, model çıktısı *a* *b* *x*, hedef *x* için *L*(*a*, *b*) = (1/2)(*ab* − 1)².

![Türetme kartı: 3. "Düz minimum" görüşüne eleştiri: yeniden ölçekleme](gorsel/k4-tur-04.png)

*Türetme kartı: "Düz minimum" görüşüne eleştiri: yeniden ölçekleme (adımlar numaralı, sonuç kutusu en altta).*

![ab=1 hiperbolü ve üzerindeki en büyük özdeğer](gorsel/k4-sek-03.png)

*Şekil 3. L(a,b) = ½(ab−1)². Solda minimumlar kümesi (hiperbol); noktalarda λ\_maks = a² + 1/a². Sağda aynı hiperbol boyunca λ\_maks: γ = 1'de 2, γ = 4'te 16,06. Hepsi aynı fonksiyonu ve aynı kaybı (0) verir.*

Bu eleştiri, "düz ve keskin minimum" arasında ilişki olmadığı anlamına gelmez. Gözlemlenen ilişkiler (ör. küçük batch ile daha küçük *λ*ₘₐₓ) gerçektir; yalnız tanım ölçeğe dikkatle verilmelidir. Bu dersteki kod, aynı mimari ve aynı ilklendirme dağılımı içinde ölçüm yaptığı için karşılaştırma adildir.

#### 4. Batch boyutu ve öğrenme oranının etkisi

Minimumun yakınında kaybı ikinci dereceden al: *L* = (1/2)*λw*². Mini-batch gradyanı *λw* + *ξ*; *ξ* sıfır ortalamalı gürültü, varyansı *σ*²/*B* (*B* batch boyutu, *σ*² tek örnek gradyan varyansı; Ders 3.3).

![Türetme kartı: 4. Batch boyutu ve öğrenme oranının etkisi](gorsel/k4-tur-05.png)

*Türetme kartı: Batch boyutu ve öğrenme oranının etkisi (adımlar numaralı, sonuç kutusu en altta).*

![Dört eğitim biçimi için en büyük özdeğer ve test kaybı](gorsel/k4-sek-04.png)

*Şekil 4. 5 tohumun ortalaması ve ±1 standart sapma (çubuk). Mavi: SGD, turuncu: SAM. Batch 8 ve SAM, λ\_maks'ı düşürür; test kaybı aynı sırayı izler ama fark küçüktür (sağ eksen 0,12–0,15). Etiketler ortalamadır.*

#### 5. SAM: keskinliğe duyarlı en küçükleme

Amaç, yalnız *θ* noktasında değil, çevresindeki bir top içinde de düşük kayıp. Simgeler: *ρ* > 0 top yarıçapı, *ε* bozulma vektörü.

![Formül: \min_\theta\ \max_{\lVert\epsilon\rVert_2\le\rho}\ L(\theta+\epsilon)](gorsel/k4-form-01.png)

![Türetme kartı: 5. SAM: keskinliğe duyarlı en küçükleme](gorsel/k4-tur-06.png)

*Türetme kartı: SAM: keskinliğe duyarlı en küçükleme (adımlar numaralı).*

Bir SAM adımı:

![Türetme kartı: 5. SAM: keskinliğe duyarlı en küçükleme](gorsel/k4-tur-07.png)

*Türetme kartı: SAM: keskinliğe duyarlı en küçükleme (adımlar numaralı, sonuç kutusu en altta).*

![SAM adımı: bozulma ve güncelleme okları, L = ½(5w₁² + w₂²) eş yükselti çizgileri](gorsel/k4-sek-05.png)

*Şekil 5. L = ½(5w₁² + w₂²) eş yükselti çizgileri (eksenler eşit ölçekli değil). Mor ok: ε̂ = ρ g/‖g‖ bozulması (ρ = 0,5). Mavi: SGD adımı. Turuncu: SAM adımı (bozulmuş noktadaki gradyanla, orijinal w'dan). SAM keskin yönde (w₁) daha büyük adım atar.*

İki kuyulu tek boyutlu örnekte `L_SAM (w) = max_(|e|≤ρ) L(w + e)` doğrudan hesaplanır. Dar kuyu daha derindir (*L* ≈ 0); geniş kuyu biraz sığdır (*L* = 0,1). *ρ* = 0,3 ile en kötü komşu kaybı: dar kuyuda ≈ 1, geniş kuyuda 0,248. SAM'in seçtiği minimum değişir.

![İki kuyulu kayıp ve SAM kaybı](gorsel/k4-sek-06.png)

*Şekil 6. Dar ve derin kuyu (w = −1), geniş ve sığ kuyu (w = 1). L (mavi) dar kuyuyu seçer. ρ = 0,3 ile L\_SAM (turuncu, her w için ±ρ içindeki en yüksek kayıp) geniş kuyuyu seçer. Eğriler kod fonksiyonlarıyla hesaplandı.*

#### 6. Kayıp kesitleri nasıl çizilir

*n* boyutlu yüzey çizilemez; kesit alınır. Bir çözüm *θ*\* ve rastgele yönler *d*₁, *d*₂ için:

![Formül: \text{1B: } \alpha\mapsto L(\theta^\star+\alpha d_1),\qquad \text{2B: } (\alpha,\beta)\mapsto L(\theta^\star+\alpha d_1+\beta d_2)](gorsel/k4-form-02.png)

Yönler çok farklı ölçekte olursa karşılaştırma bozulur (bölüm 3). Bu yüzden normlama kullanılır: her ağırlık matrisi *W*ₗ için yön matrisi *D*ₗ ← *D*ₗ‖*W*ₗ‖/‖*D*ₗ‖. Böylece "yönün büyüklüğü, ağırlığın büyüklüğüne göre" ölçülür. Li ve ark. (2018) aynı fikri *filtre başına* (evrişimde her filtre, tam bağlı katmanda her nöronun ağırlık vektörü) uygular; buradaki kod daha kaba: matris başına. Makale formülü: `d_(i,j) ← (d_(i,j)/‖d_(i,j)‖)‖θ_(i,j)‖` (*i* katman, *j* filtre, Frobenius normu); BatchNorm parametrelerini bozmaz. Bu kodda sapma yönleri sıfırlanır (makale sapmalar için açık bir kural yazmaz). Makale ayrıca filtre normalizasyonuyla ölçülen keskinliğin farklı mimarilerde genelleme hatasıyla iyi ilişkili çıktığını bildirir; bu, bölüm 3'teki eleştiriye kısmi bir cevaptır. Tek bir rastgele yön en dik yönü kaçırabilir: bu derste 20 yönün ortalaması alınır. Şekil 7 ve 8, kodun ürettiği kesitleri gösterir.

![Filtre normlu rastgele yönler boyunca 1B kayıp kesitleri, iki çözüm için](gorsel/k4-sek-07.png)

*Şekil 7. İki çözümün 20 rastgele filtre normlu yön üzerindeki ortalama 1B kesiti. Batch 8 + SAM çözümünün kesiti iki yanda daha yavaş yükselir (daha düz), merkezdeki kaybı biraz daha yüksektir (0,035 ile 0,028).*

![Tam batch SGD çözümünün 2B kayıp kesiti](gorsel/k4-sek-08.png)

*Şekil 8. Tam batch SGD çözümünün 2B kesiti: 21×21 ızgara, α ve β ∈ [−1, 1]. Merkezdeki düşük kayıplı bölge dar bir vadi; vadi bir yönde diğerinden belirgin biçimde daha dar. En düşük hücre 0.028, en yüksek 11.7.*

#### 7. Grokking

Gözlem (Power ve ark., 2022): küçük algoritmik veri kümelerinde (örneğin *a* + *b* mod *p* tablosunun bir kısmı eğitimde) ağ eğitim kümesini kısa sürede ezberler (eğitim doğruluğu %100). Doğrulama doğruluğu çok uzun süre şans düzeyinde kalır, sonra çok sonraki adımlarda aniden yükselir. Yani genelleme, eğitim kaybı sıfırken gecikmeli gelir. Makaleye göre ağırlık sönümü bu gecikmeyi en çok kısaltan etkenlerden biridir ve eğitim kümesinin oranı büyüdükçe genelleme daha kolay olur.

Makalenin kurulumu: *a*∘*b* = *c* biçiminde ikili işlem tabloları (modüler toplama, çıkarma, bölme, polinomlar, *S*₅ permütasyon bileşimi); ana deneylerde *p* = 97. Her sembol ayrı bir belirteçtir; tablonun rastgele bir kesri eğitim, gerisi doğrulama kümesidir (örnek şekilde %50). Model 2 katmanlı, genişliği 128, 4 dikkat başlıklı bir transformer; eniyileyici AdamW, öğrenme oranı 10⁻³, ağırlık sönümü 1. Modüler bölmede eğitim doğruluğu 10³ adımdan önce yüksektir; doğrulama doğruluğu aynı düzeye yaklaşık 10⁶ adımda çıkar. Eğitim oranı azaldıkça genelleme için gereken adım sayısı hızla artar. Ağırlık sönümü denenen müdahaleler arasında veri verimliliğini en çok artıranıdır.

Yaygın (ama kesin olmayan) açıklama: ağ önce çok sayıda ağırlıkla bir *ezber çözümü* bulur; bu çözümün normu büyüktür. Ağırlık sönümü, eğitim kaybını sıfıra yakın tutan çözümler arasında normu küçük olanı yavaşça tercih eder. Küçük normlu çözüm kuralı (örneğin modüler toplamanın periyodik yapısını) gerçekten öğrenen çözüm olabilir. Bu bir hipotezdir.

**Önce başarısız oldum, sonra yeniden ürettim.** Geçmiş: ilk denemem NumPy ile yapıldı (*p* = 29, girdi iki tek-sıcak vektör, 256 gizli birimli ReLU MLP, AdamW tarzı ayrık sönüm 1, 5 ve 20, 15 000 tam batch adım, eğitim oranı 0,4). Eğitim doğruluğu 500 adımda 1,0 oldu; doğrulama doğruluğu sönüm 1'de 15 000. adımda yalnız %7'ye çıktı. Gecikmeli genelleme görmedim. Sonra kurulumu makaleye yaklaştırdım (transformer, modüler toplama, *p* = 97) ve PyTorch ile GPU'da grokking çıktı. Sonuç: grokking her kurulumda çıkmaz; bu küçük transformer + AdamW (sönüm 1) kurulumunda çıkar.

Kurulum (RTX 5070 Ti, PyTorch 2.15, CUDA 13.2):

- Veri: bütün (*a*, *b*) çiftleri, *p* = 97, 97×97 = 9409 örnek. Girdi 3 simge [*a*, *b*, "="]; hedef `(a + b) mod 97` (97 sınıf). Tohumla rastgele bölme: eğitim oranı %30 (2822 eğitim, 6587 doğrulama örneği).
- Model: gömme (98 simge, *d* = 128) ve öğrenilen konum gömmesi, 2 katmanlı `nn.TransformerEncoderLayer` (4 baş, ileri besleme 512, dropout 0, `norm_first=True`, nedensel maske), son LayerNorm, son simgenin çıkışından `Linear(128, 97)`. 422 241 parametre.
- Eniyileyici: `AdamW(lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))`; tam batch (her adımda bütün eğitim kümesi); en çok 25 000 adım; doğrulama doğruluğu ≥ 0,999 beş kayıt boyunca sürerse erken durdurma.
- Tohum: `torch.manual_seed(seed)` ve bölme için `Generator().manual_seed(seed)`; ana koşu tohum 0, ek koşular tohum 1 ve 2.
- Süre: sönüm 1 koşusu 8900 adımda 111 s; sönüm 0 koşusu 25 000 adımda 312 s.

Tam kod. Çalıştırma: `python grok.py 1.0 0.3 0 25000 g_wd1_f30.json` (sırayla: ağırlık sönümü, eğitim oranı, tohum, adım sayısı, çıktı dosyası).

```
import sys, time, json, torch, torch.nn as nn, torch.nn.functional as F
wd=float(sys.argv[1]); frac=float(sys.argv[2]); seed=int(sys.argv[3]); steps=int(sys.argv[4]); out=sys.argv[5]
p=97; dev="cuda"
torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
a=torch.arange(p).repeat_interleave(p); b=torch.arange(p).repeat(p)
X=torch.stack([a,b,torch.full_like(a,p)],1); Y=(a+b)%p
g=torch.Generator().manual_seed(seed); perm=torch.randperm(p*p,generator=g)
ntr=int(frac*p*p); tr,va=perm[:ntr],perm[ntr:]
Xtr,Ytr,Xva,Yva=[t.to(dev) for t in (X[tr],Y[tr],X[va],Y[va])]
class Net(nn.Module):
    def __init__(s,d=128,h=4,L=2):
        super().__init__(); s.emb=nn.Embedding(p+1,d); s.pos=nn.Parameter(torch.randn(3,d)*0.02)
        layer=nn.TransformerEncoderLayer(d,h,4*d,dropout=0.0,batch_first=True,norm_first=True,activation="relu")
        s.enc=nn.TransformerEncoder(layer,L,enable_nested_tensor=False); s.ln=nn.LayerNorm(d); s.out=nn.Linear(d,p)
        s.register_buffer("mask",torch.triu(torch.ones(3,3,dtype=torch.bool),1))
    def forward(s,x):
        h=s.emb(x)+s.pos; h=s.enc(h,mask=s.mask); return s.out(s.ln(h[:,-1]))
m=Net().to(dev)
opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=wd,betas=(0.9,0.98))
print(f"wd={wd} frac={frac} seed={seed} egitim={ntr} dogrulama={len(va)} parametre={sum(q.numel() for q in m.parameters())}",flush=True)
log=[]; t0=time.time()
def ev(step,loss_tr):
    m.eval()
    with torch.no_grad():
        ltr=F.cross_entropy(m(Xtr),Ytr).item(); atr=(m(Xtr).argmax(1)==Ytr).float().mean().item()
        lva=F.cross_entropy(m(Xva),Yva); ava=(m(Xva).argmax(1)==Yva).float().mean().item()
    m.train(); r=dict(step=step,tr_acc=atr,va_acc=ava,tr_loss=ltr,va_loss=lva.item(),t=round(time.time()-t0,1)); log.append(r); return r
ev(0,0)
for step in range(1,steps+1):
    opt.zero_grad(set_to_none=True); loss=F.cross_entropy(m(Xtr),Ytr); loss.backward(); opt.step()
    if step%100==0 or step in (1,3,10,30,300,1000):
        r=ev(step,loss.item())
        if step%2000==0 or step in (1,100,1000): print(r,flush=True)
        if r["tr_acc"]==1.0 and r["va_acc"]>=0.999 and step%100==0 and len([l for l in log if l["va_acc"]>=0.999])>=5: print("erken durdu: dogrulama ~1",flush=True); break
json.dump(log,open(out,"w"))
print("bitti",round(time.time()-t0,1),"s",flush=True)
```

Gerçek çıktıdan seçilmiş satırlar (sütunlar: adım, eğitim doğruluğu, doğrulama doğruluğu). Sönüm 1:

```
     1   0.0092   0.0131
    30   0.2473   0.0112
   100   1.0000   0.2831
  1100   1.0000   0.2991
  5600   1.0000   0.3091
  7000   1.0000   0.3539
  7600   1.0000   0.5994
  8000   0.9965   0.7445
  8200   1.0000   0.9920
  8400   0.9965   0.9353
  8600   1.0000   1.0000
  8900   1.0000   1.0000
```

Sönüm 0 (aynı kurulum, aynı tohum):

```
   100   1.0000   0.2714
  1100   1.0000   0.2877
  4100   1.0000   0.2883
 25000   1.0000   0.2954
```

Okuma:

- Sönüm 1: eğitim doğruluğu 100. adımda 1,0. Tabloda 8000. ve 8400. adımda bir an 0,9965'e düşer (Adam kararsızlığı), sonra yeniden 1,0 olur. Doğrulama doğruluğu 100-5700. adımlar arasında 0,28-0,31 platosunda kalır; 7600'de 0,60, 8200'de 0,99, 8600'de 1,0 olur. Doğrulama kaybı 4,7 civarından 0,001'e iner. Sıçrama, eğitim doğruluğu 1,0 olduktan yaklaşık 80 kat sonra gelir.
- Sönüm 0: doğrulama doğruluğu 25 000 adımda 0,26-0,30 arasında kalır (en yüksek 0,2957); eğitim kaybı 5×10⁻⁸ mertebesine iner, doğrulama kaybı 5,1'den 7,7'ye yükselir (aşırı öğrenme). Grokking yok.
- Öbür tohumlar (sönüm 1, eğitim %30): doğrulama doğruluğu tohum 1'de 10 000., tohum 2'de 7300. adımda %99'a geçer (tohum 0: 8200). Sıçrama her tohumda var; adımı tohuma göre yaklaşık ±%20 oynar.
- Eğitim oranı %50 (tohum 0): doğrulama doğruluğu 200. adımda %50'ye, 2800. adımda %99'a ulaşır. Gecikme çok daha kısa ve geçiş daha yumuşak; gecikmeli sıçrama %30'da en belirgindir.

![Grokking: adıma göre eğitim ve doğrulama doğruluğu, ağırlık sönümü 1 ve 0](gorsel/k4-sek-09.png)

*Şekil 9. Grokking: modüler toplama `(a + b) mod 97`, eğitim oranı %30, 2 katmanlı transformer, tam batch, tohum 0. Mavi ve turuncu: ağırlık sönümü 1 (eğitim ve doğrulama doğruluğu); kesikli mor: ağırlık sönümü 0 (doğrulama). Noktalar kayıt tablosundan alındı, aralar doğruyla birleştirildi. Sönüm 1'de eğitim doğruluğu 100. adımda 1,0; doğrulama %30 civarında 7000. adıma kadar durur, 8200. adımda %99'a, 8600'de %100'e çıkar. Sönüm 0'da 25 000 adımda %29,5'te kalır.*

Şekil 9'un eğrileri bu tablolardaki gerçek noktalardan çizildi. Sonuç: bu kurulumda grokking yalnız ağırlık sönümü büyükken (1,0) ve eğitim verisi küçükken çıktı. Denemediklerim: *p* = 97 ile tek katmanlı transformer; MLP + gömme (yalnız 2 katmanlı transformer denendi); sönüm 5 ve 20 (NumPy denemesindeki değerler bu kurulumda denenmedi); 25 000 adımdan uzun koşu (sıçrama 7300-10 000. adımlarda oldu, 25 000 yetti). Bu yüzden "başka mimaride de çıkar" ya da "sönüm 1 en iyisidir" demiyorum.

Grokking, dersin geri kalanıyla şu noktada bağlanır: eğitim kaybının sıfıra inmesi öğrenmenin bittiğini göstermez. Doğrulama kaybını eğitim kaybı sıfırlandıktan sonra da izle; early stopping (Konu 2) burada zararlı olabilir.

#### 8. Lottery ticket hipotezi ve yinelemeli budama

Hipotez (Frankle ve Carbin, 2019): rastgele ilklendirilmiş yoğun bir ağ, içinde öyle bir alt ağ barındırır ki bu alt ağ, *aynı ilk ağırlıklarla* tek başına eğitilirse, tam ağın test doğruluğuna en fazla aynı sayıda adımda yetişir. Bu alt ağa "kazanan bilet" (winning ticket) denir.

Yinelemeli büyüklük budaması (iterative magnitude pruning, IMP):

![Türetme kartı: 8. Lottery ticket hipotezi ve yinelemeli budama](gorsel/k4-tur-08.png)

*Türetme kartı: Lottery ticket hipotezi ve yinelemeli budama (adımlar numaralı).*

**Tek atışta ve yinelemeli budama.** Tek atışta (one-shot) budamada ağ bir kez eğitilir, hedef oranın tamamı bir kerede kapatılır ve sıfırlanır. Yinelemeli budamada aynı hedef *n* tura bölünür; makale her turda kalanların `p^(1/n)` kadarını budar (burada *p* toplam budama yüzdesi). Makaleye göre tek atış da kazanan bilet bulur; ama yinelemeli budama, tam ağın doğruluğunu *daha küçük* alt ağlarla yakalar. Bedeli: her tur tam bir eğitimdir. Makalede LeNet ve Conv-2/4/6 katman başına budanır (tam bağlı katmanlar %20, evrişim katmanları %10–15, çıkış katmanı diğerlerinin yarı oranıyla); VGG-19 ve ResNet-18 küresel budanır. MNIST ve CIFAR-10'da kazanan biletler çoğunlukla özgün ağın %10–20'sinden küçüktür.

![Yinelemeli büyüklük budaması akışı](gorsel/k4-sek-10.png)

*Şekil 10. Yinelemeli büyüklük budaması. Kritik adım dördüncü: eğitilmiş değerleri değil, ilk ilklendirmeyi geri yükle.*

Kontrol deneyi: aynı maskeyle ama *yeni rastgele* ilklendirmeyle eğit. İlk ilklendirmenin önemi buradan çıkar: makalede yeniden rastgele ilklendirilen biletler çok daha kötü sonuç verir. Özgün makale, VGG-19 ve ResNet-18'de yüksek öğrenme oranıyla (0,1) yinelemeli budamanın kazanan bilet bulamadığını; düşük öğrenme oranı ya da öğrenme oranı warmup'ı ile bulduğunu bildirir. Sonraki çalışmalar, büyük ağlarda sıfırlamanın *θ*₀'a değil çok erken bir eğitim adımına yapılmasını önerdi; ayrıntıya bu derste girmiyorum. Kodun deneyi küçük bir MLP'dedir; sonuçları bu ölçekle sınırlıdır (şekil 10).

![Yinelemeli budama: kalan ağırlık yüzdesine göre test doğruluğu](gorsel/k4-sek-11.png)

*Şekil 11. Küçük MLP (2-32-32-1), iki ay verisi, 5 tohumun ortalaması; her tur en küçük %20 ağırlık kapatılır. %7'ye kadar iki kural aynı; %3–4 aralığında bilet (mavi) birkaç puan üstte; %2'nin altında ikisi de çöker. Fark küçük ve dar aralıkta.*

### Elle örnek

#### SAM adımı: *L*(*w*) = (1/2)(5*w*₁² + *w*₂²)

*w* = (1, 2), *ρ* = 0,5, *η* = 0,1.

![Türetme kartı: SAM adımı: L(w) = (1/2)(5w₁² + w₂²)](gorsel/k4-tur-09.png)

*Türetme kartı: SAM adımı: L(w) = (1/2)(5w₁² + w₂²) (adımlar numaralı).*

SAM, keskin yönde (*w*₁, eğrilik 5) SGD'den daha büyük adım attı (0,73'e karşı 0,5): çünkü bozulma sert eğimli tarafa ittiği için orada gradyan büyüdü. Düz yönde (*w*₂, eğrilik 1) fark çok küçük (1,7814 ve 1,8). Kod çıktısı aynı sayıları verir.

#### SGD gürültü tabanı

*λ* = 1, *η* = 0,1, *σ*²/*B* = 1 ise *E*[*L*] = 0,1·1/(2 (2 − 0,1)) = 0,1/3,8 = 0,02632. *λ* = 10 ise 0,1/(2 (2 − 1)) = 0,05. Kod 400 000 adımlık benzetimle 0,0263 ve 0,0501 buldu.

#### IMP: 10 ağırlıklı oyuncak

İlk değerler *θ*₀ = (0,5; − 0,2; 0,8; 0,1; − 0,6; 0,3; 0,9; − 0,4; 0,2; − 0,7). Eğitimden sonra *θ* = (0,9; − 0,1; 0,4; 0,05; − 1,2; 0,7; − 0,3; 0,2; 0,6; − 0,8).

![Türetme kartı: IMP: 10 ağırlıklı oyuncak](gorsel/k4-tur-10.png)

*Türetme kartı: IMP: 10 ağırlıklı oyuncak (adımlar numaralı).*

### Kod: sıfırdan

Aşağıdaki dört parça tek bir dosyadır (`kayip_yuzeyi.py`); parçaları sırayla aynı dosyaya yapıştır ve en altta `main`'i çalıştır. Yalnız NumPy gerekir. Ağır eğitim yok; toplam süre bu makinede yaklaşık 35 saniyedir. Çıktılar parça parça verilmiştir.

#### Parça 1: veri, MLP, SGD ve SAM, keskinlik ölçümü

```
import numpy as np


# ======== PARÇA 1: veri, küçük MLP, eğitim (SGD ve SAM), keskinlik ölçümü ========
def aylar(n, gurultu, rng):
    """İki ay biçimli iki sınıflı yapay veri (n çift sayı)."""
    t = rng.uniform(0, np.pi, n // 2)
    a = np.stack([np.cos(t), np.sin(t)], 1)                   # üst ay
    b = np.stack([1 - np.cos(t), 0.5 - np.sin(t)], 1)         # alt ay
    X = np.vstack([a, b]) + rng.normal(0, gurultu, (n, 2))
    y = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    return X, y

H = 32                                                        # gizli birim sayısı
SEKILLER = [(2, H), (H,), (H, H), (H,), (H, 1), (1,)]         # W1, b1, W2, b2, W3, b3
BOYUTLAR = [int(np.prod(s)) for s in SEKILLER]

def ac(theta):
    """Düz parametre vektörünü katman şekillerine böl."""
    parcalar, i = [], 0
    for s, n in zip(SEKILLER, BOYUTLAR):
        parcalar.append(theta[i:i + n].reshape(s)); i += n
    return parcalar

def ilklendir(rng):
    p = []
    for s in SEKILLER:
        if len(s) == 2: p.append((rng.normal(size=s) * np.sqrt(1.0 / s[0])).ravel())   # varyans 1/fan_in
        else: p.append(np.zeros(s))                                                    # sapma 0
    return np.concatenate(p)

def kayip_gradyan(theta, X, y):
    """tanh'lı iki gizli katman, ikili çapraz entropi (logit üzerinden). Geri yayılım elle."""
    W1, b1, W2, b2, W3, b3 = ac(theta)
    h1 = np.tanh(X @ W1 + b1)
    h2 = np.tanh(h1 @ W2 + b2)
    z = (h2 @ W3 + b3)[:, 0]
    L = np.mean(np.logaddexp(0, z) - y * z)                   # kararlı: log(1+e^z) - y z
    dz = ((1 / (1 + np.exp(-z))) - y)[:, None] / len(y)       # dL/dz = (sigmoid(z) - y) / N
    gW3 = h2.T @ dz; gb3 = dz.sum(0)
    d2 = (dz @ W3.T) * (1 - h2 ** 2)                          # tanh' = 1 - tanh^2
    gW2 = h1.T @ d2; gb2 = d2.sum(0)
    d1 = (d2 @ W2.T) * (1 - h1 ** 2)
    gW1 = X.T @ d1; gb1 = d1.sum(0)
    return L, np.concatenate([g.ravel() for g in (gW1, gb1, gW2, gb2, gW3, gb3)])

def dogruluk(theta, X, y):
    W1, b1, W2, b2, W3, b3 = ac(theta)
    z = (np.tanh(np.tanh(X @ W1 + b1) @ W2 + b2) @ W3 + b3)[:, 0]
    return np.mean((z > 0) == (y > 0.5))

def egit(theta, X, y, lr, batch, adim, rng, rho=0.0):
    """rho = 0: sıradan SGD. rho > 0: SAM (iki ileri-geri geçiş)."""
    theta = theta.copy(); n = len(y)
    for _ in range(adim):
        idx = np.arange(n) if batch >= n else rng.choice(n, batch, replace=False)
        _, g = kayip_gradyan(theta, X[idx], y[idx])           # 1. geçiş: w noktasında gradyan
        if rho > 0:
            eps = rho * g / (np.linalg.norm(g) + 1e-12)       # en kötü yön: rho * g / ||g||
            _, g = kayip_gradyan(theta + eps, X[idx], y[idx]) # 2. geçiş: w + eps noktasında gradyan
        theta -= lr * g                                       # güncelleme, 2. geçişin gradyanı ile
    return theta

def hvp(theta, v, X, y, h=1e-4):
    """Hessian-vektör çarpımı: merkezi farkla (g(w+hv) - g(w-hv)) / 2h. Hessian kurulmaz."""
    return (kayip_gradyan(theta + h * v, X, y)[1] - kayip_gradyan(theta - h * v, X, y)[1]) / (2 * h)

def lambda_maks(theta, X, y, tekrar=60):
    """Güç yinelemesi: Hessian'ın mutlak değerce en büyük özdeğeri (minimumda genellikle pozitiftir)."""
    v = np.random.default_rng(0).normal(size=theta.size); v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(tekrar):
        w = hvp(theta, v, X, y); lam = v @ w; v = w / np.linalg.norm(w)
    return lam

def deney_keskinlik(tohum_sayisi=5):
    rng = np.random.default_rng(0)
    X, y = aylar(200, 0.2, rng); Xt, yt = aylar(4000, 0.2, rng)
    sonuc = {}
    for ad, batch, rho in [("tam batch, SGD ", 200, 0.0), ("batch 8,   SGD ", 8, 0.0),
                           ("tam batch, SAM ", 200, 0.1), ("batch 8,   SAM ", 8, 0.1)]:
        satir = []
        for s in range(tohum_sayisi):
            th0 = ilklendir(np.random.default_rng(100 + s))
            th = egit(th0, X, y, 0.1, batch, 3000, np.random.default_rng(s), rho)
            satir.append((kayip_gradyan(th, X, y)[0], kayip_gradyan(th, Xt, yt)[0],
                          dogruluk(th, Xt, yt), lambda_maks(th, X, y)))
        sonuc[ad] = np.array(satir)
    return sonuc, (X, y, Xt, yt)
```

#### Parça 2: küçük matematik denetimleri

```
# ======== PARÇA 2: küçük matematik denetimleri ========
def eyer_ornegi():
    Hs = np.array([[2.0, 3.0], [3.0, 2.0]])                   # f(x, y) = x^2 + 3xy + y^2 Hessian'ı
    return np.linalg.eigh(Hs)

def sayisal_hessian(f, w, h=1e-4):
    n = len(w); Hs = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            e_i = np.eye(n)[i] * h; e_j = np.eye(n)[j] * h
            Hs[i, j] = (f(w + e_i + e_j) - f(w + e_i - e_j) - f(w - e_i + e_j) + f(w - e_i - e_j)) / (4 * h * h)
    return Hs

def yeniden_olcekleme():
    """L(a, b) = 0.5 (a b - 1)^2: a b = 1 üzerindeki her nokta aynı fonksiyonu verir, ama keskinlik değişir."""
    f = lambda w: 0.5 * (w[0] * w[1] - 1) ** 2
    sonuc = []
    for a in [1.0, 2.0, 4.0]:
        w = np.array([a, 1 / a])
        sonuc.append((a, f(w), np.linalg.eigvalsh(sayisal_hessian(f, w)).max(), a * a + 1 / (a * a)))
    return sonuc

def sgd_gurultu_tabani(lam, eta, sigma2_B, adim=400000, seed=0):
    """w <- w - eta (lam w + gürültü). Durağan beklenen kayıp: eta sigma2_B / (2 (2 - eta lam))."""
    rng = np.random.default_rng(seed)
    gur = rng.normal(0, np.sqrt(sigma2_B), adim)
    w, toplam = 0.0, 0.0
    for t in range(adim):
        w = w - eta * (lam * w + gur[t])
        if t > 1000: toplam += 0.5 * lam * w * w
    return float(toplam / (adim - 1001)), eta * sigma2_B / (2 * (2 - eta * lam))

def sam_adimi_2b():
    """L(w) = 0.5 (5 w1^2 + w2^2). w = (1, 2), rho = 0.5, lr = 0.1."""
    grad = lambda w: np.array([5.0 * w[0], 1.0 * w[1]])
    w, rho, lr = np.array([1.0, 2.0]), 0.5, 0.1
    g = grad(w)
    eps = rho * g / np.linalg.norm(g)
    g2 = grad(w + eps)
    return g, eps, w + eps, g2, w - lr * g, w - lr * g2      # SGD adımı ve SAM adımı

def kuyular(w):
    """Dar ve derin kuyu w=-1'de (taban 0), geniş ve sığ kuyu w=+1'de (taban ~0.1)."""
    return 1 - np.exp(-(w + 1) ** 2 / (2 * 0.08 ** 2)) - 0.9 * np.exp(-(w - 1) ** 2 / (2 * 0.5 ** 2))

def sam_kaybi_1b(rho, w_izgara):
    """L_SAM(w) = max_{|e| <= rho} L(w + e), ızgarada."""
    e = np.linspace(-rho, rho, 201)
    return np.array([kuyular(w + e).max() for w in w_izgara])
```

#### Parça 3: 1B ve 2B kayıp kesitleri

```
# ======== PARÇA 3: kayıp kesitleri (1B ve 2B) ========
def filtre_normlu_yon(theta, rng):
    """Her ağırlık matrisi için rastgele yönü, o matrisin normuna ölçekle; sapma yönünü sıfırla."""
    d = rng.normal(size=theta.size)
    p, dd = ac(theta), ac(d)
    for i, (pi, di) in enumerate(zip(p, dd)):
        if len(pi.shape) == 2: di *= np.linalg.norm(pi) / (np.linalg.norm(di) + 1e-12)
        else: di *= 0.0
    return np.concatenate([x.ravel() for x in dd])

def kesit_1b(theta, X, y, d, alfalar):
    return np.array([kayip_gradyan(theta + a * d, X, y)[0] for a in alfalar])

def kesit_ortalama(theta, X, y, alfalar, yon_sayisi=20):
    """Tek bir rastgele yön en dik yönü kaçırabilir; birçok yönün ortalamasını al."""
    toplam = np.zeros(len(alfalar))
    for s in range(yon_sayisi):
        toplam += kesit_1b(theta, X, y, filtre_normlu_yon(theta, np.random.default_rng(1000 + s)), alfalar)
    return toplam / yon_sayisi

def kesit_2b(theta, X, y, d1, d2, alfalar):
    return np.array([[kayip_gradyan(theta + a * d1 + b * d2, X, y)[0] for a in alfalar] for b in alfalar])

def ascii_harita(Z, esikler, karakterler=" .:-=+*#%@"):
    """2B kesiti terminalde göster: kayıp büyüdükçe karakter 'koyulaşır'."""
    satirlar = []
    for satir in Z[::-1]:
        satirlar.append("".join(karakterler[min(int(np.searchsorted(esikler, v)), len(karakterler) - 1)] * 2 for v in satir))
    return "\n".join(satirlar)
```

#### Parça 4: yinelemeli budama deneyi

```
# ======== PARÇA 4: yinelemeli büyüklük budaması (lottery ticket deneyi) ========
def budanabilir():
    """Yalnız ağırlık matrisleri budanır; sapmalar budanmaz."""
    return np.concatenate([np.ones(n) if len(s) == 2 else np.zeros(n) for s, n in zip(SEKILLER, BOYUTLAR)]).astype(bool)

def adam_egit(theta0, maske, X, y, adim, lr=0.01):
    th = theta0 * maske; m = np.zeros_like(th); v = np.zeros_like(th)
    for t in range(1, adim + 1):
        _, g = kayip_gradyan(th, X, y)
        g = g * maske                                         # budanan ağırlığın gradyanı yok sayılır
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        th = th - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        th = th * maske                                       # budanan ağırlık sıfırda kalır
    return th

def yinelemeli_buda(tohum, mod, X, y, Xt, yt, tur=18, oran=0.2, adim=600):
    """mod = 'bilet': kalan ağırlıkları ilk ilklendirmeye sıfırla. mod = 'rastgele': yeni rastgele ilklendirme."""
    th_ilk = ilklendir(np.random.default_rng(100 + tohum))
    can = budanabilir(); maske = np.ones(th_ilk.size, bool); sonuc = []
    for r in range(tur + 1):
        baslangic = th_ilk if mod == "bilet" else ilklendir(np.random.default_rng(5000 + tohum * 100 + r))
        th = adam_egit(baslangic, maske, X, y, adim)
        sonuc.append((maske[can].mean(), dogruluk(th, Xt, yt)))
        yasayan = np.where(maske & can)[0]                    # hâlâ canlı ağırlıklar
        k = int(round(oran * len(yasayan)))                   # %20'sini at
        maske = maske.copy(); maske[yasayan[np.argsort(np.abs(th[yasayan]))[:k]]] = False
    return np.array(sonuc)

def deney_bilet(tohum_sayisi=5):
    rng = np.random.default_rng(0)
    X, y = aylar(200, 0.2, rng); Xt, yt = aylar(4000, 0.2, rng)
    return {mod: np.array([yinelemeli_buda(s, mod, X, y, Xt, yt) for s in range(tohum_sayisi)]) for mod in ("bilet", "rastgele")}
```

#### Ana program

```
def main():
    np.set_printoptions(precision=4, suppress=True)
    print("== PARÇA 1 ==")
    sonuc, (X, y, Xt, yt) = deney_keskinlik()
    print("5 tohum ortalaması: eğitim kaybı | test kaybı | test doğruluğu | lambda_maks")
    for ad, r in sonuc.items():
        print(ad, r.mean(0))

    print("== PARÇA 2 ==")
    ozdeger, ozvektor = eyer_ornegi()
    print("x^2 + 3xy + y^2 Hessian özdeğerleri:", ozdeger, " -> eyer noktası")
    print("özvektörler (sütun):\n", ozvektor)
    print("yeniden ölçekleme: a | L(a,1/a) | lambda_maks (sayısal) | a^2 + 1/a^2")
    for a, L, lm, kuram in yeniden_olcekleme():
        print(f"  a={a:.0f}: L={L:.1f}  {lm:.4f}  {kuram:.4f}")
    print("SGD gürültü tabanı (lam=1, eta=0.1, sigma2/B=1):", [round(v, 4) for v in sgd_gurultu_tabani(1.0, 0.1, 1.0)], "(ölçülen, kuram)")
    print("SGD gürültü tabanı (lam=10, eta=0.1, sigma2/B=1):", [round(v, 4) for v in sgd_gurultu_tabani(10.0, 0.1, 1.0)], "(ölçülen, kuram)")
    g, eps, wk, g2, w_sgd, w_sam = sam_adimi_2b()
    print("SAM 2B: g =", g, " eps =", eps, " w+eps =", wk, " g' =", g2)
    print("        SGD yeni w =", w_sgd, "  SAM yeni w =", w_sam)
    wi = np.linspace(-2, 2.5, 4501)
    L, Ls = kuyular(wi), sam_kaybi_1b(0.3, wi)
    print(f"iki kuyu: L'nin en küçüğü w = {wi[L.argmin()]:.2f} (dar), L_SAM'in en küçüğü w = {wi[Ls.argmin()]:.2f} (geniş)")
    print(f"  L(-1) = {kuyular(-1.0):.4f}, L(1) = {kuyular(1.0):.4f}; L_SAM(-1) = {Ls[np.argmin(abs(wi + 1))]:.3f}, L_SAM(1) = {Ls[np.argmin(abs(wi - 1))]:.3f}")

    print("== PARÇA 3 ==")
    th_a = egit(ilklendir(np.random.default_rng(100)), X, y, 0.1, 200, 3000, np.random.default_rng(0))
    th_b = egit(ilklendir(np.random.default_rng(100)), X, y, 0.1, 8, 3000, np.random.default_rng(0), rho=0.1)
    alfalar = np.linspace(-1, 1, 9)
    print("alfa (20 rastgele yönün ortalaması):", alfalar)
    print("tam batch SGD    :", kesit_ortalama(th_a, X, y, alfalar))
    print("batch 8 + SAM    :", kesit_ortalama(th_b, X, y, alfalar))
    d = filtre_normlu_yon(th_a, np.random.default_rng(7))
    d2 = filtre_normlu_yon(th_a, np.random.default_rng(8))
    al2 = np.linspace(-1, 1, 15)
    Z = kesit_2b(th_a, X, y, d, d2, al2)
    print("2B kesit (tam batch SGD çözümü), koyu = yüksek kayıp:")
    print(ascii_harita(Z, np.array([0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.2, 2.0])))

    print("== PARÇA 4 ==")
    R = deney_bilet()
    sp = R["bilet"][0][:, 0]
    print("kalan ağırlık % | test doğruluğu: bilet (ilk ilklendirme) | rastgele yeniden ilklendirme")
    for i in [0, 3, 6, 9, 12, 15, 16, 17, 18]:
        print(f"  {sp[i]*100:6.2f}% | {R['bilet'][:, i, 1].mean():.4f} | {R['rastgele'][:, i, 1].mean():.4f}")


if __name__ == "__main__":
    main()
```

Beklenen çıktı (bu makinede çalıştırıldı; tohumlar sabit):

```
== PARÇA 1 ==
5 tohum ortalaması: eğitim kaybı | test kaybı | test doğruluğu | lambda_maks
tam batch, SGD  [0.0291 0.1401 0.9558 5.8036]
batch 8,   SGD  [0.0369 0.134  0.9585 2.3925]
tam batch, SAM  [0.0319 0.1314 0.9586 2.0736]
batch 8,   SAM  [0.036  0.1286 0.9595 1.0498]
== PARÇA 2 ==
x^2 + 3xy + y^2 Hessian özdeğerleri: [-1.  5.]  -> eyer noktası
özvektörler (sütun):
 [[-0.7071  0.7071]
 [ 0.7071  0.7071]]
yeniden ölçekleme: a | L(a,1/a) | lambda_maks (sayısal) | a^2 + 1/a^2
  a=1: L=0.0  2.0000  2.0000
  a=2: L=0.0  4.2500  4.2500
  a=4: L=0.0  16.0625  16.0625
SGD gürültü tabanı (lam=1, eta=0.1, sigma2/B=1): [0.0263, 0.0263] (ölçülen, kuram)
SGD gürültü tabanı (lam=10, eta=0.1, sigma2/B=1): [0.0501, 0.05] (ölçülen, kuram)
SAM 2B: g = [5. 2.]  eps = [0.4642 0.1857]  w+eps = [1.4642 2.1857]  g' = [7.3212 2.1857]
        SGD yeni w = [0.5 1.8]   SAM yeni w = [0.2679 1.7814]
iki kuyu: L'nin en küçüğü w = -1.00 (dar), L_SAM'in en küçüğü w = 1.00 (geniş)
  L(-1) = -0.0003, L(1) = 0.1000; L_SAM(-1) = 0.999, L_SAM(1) = 0.248
== PARÇA 3 ==
alfa (20 rastgele yönün ortalaması): [-1.   -0.75 -0.5  -0.25  0.    0.25  0.5   0.75  1.  ]
tam batch SGD    : [2.7162 2.0648 1.0885 0.2203 0.0278 0.1198 0.5379 1.1392 1.6292]
batch 8 + SAM    : [1.6575 1.1197 0.4654 0.0747 0.0351 0.0653 0.3144 0.799  1.2857]
2B kesit (tam batch SGD çözümü), koyu = yüksek kayıp:
++++++++======----::--==++####
++++========------::--==**##%%
++++======------::::--==**##%%
**++====----::::::::--++##%%@@
##**++==--::::::....::++##%%@@
##**++--::::::..    ::**%%@@@@
##**++--::....    ..==##@@@@@@
##**++--..        --##@@@@@@@@
****++--::    ..--**%%@@@@@@@@
++**++++--::::==##%%@@@@@@@@@@
****####******##@@@@@@@@@@@@@@
####%%%%%%%%%%@@@@@@@@@@@@@@@@
##%%%%%%%%@@@@@@@@@@@@@@@@@@@@
%%%%@@@@@@@@@@@@@@@@@@@@@@@@@@
%%@@@@@@@@@@@@@@@@@@@@@@@@@@@@
== PARÇA 4 ==
kalan ağırlık % | test doğruluğu: bilet (ilk ilklendirme) | rastgele yeniden ilklendirme
  100.00% | 0.9498 | 0.9516
   51.25% | 0.9485 | 0.9490
   26.25% | 0.9494 | 0.9501
   13.39% | 0.9512 | 0.9525
    6.88% | 0.9536 | 0.9557
    3.57% | 0.9561 | 0.9314
    2.86% | 0.9386 | 0.9159
    2.32% | 0.9033 | 0.9037
    1.88% | 0.8901 | 0.8926
```

Çıktıyı oku:

- **Keskinlik.** Tam batch SGD *λ*ₘₐₓ ≈ 5,8; batch 8 ile 2,4. SAM her ikisinde de *λ*ₘₐₓ'ı düşürür (2,1 ve 1,0). Test kaybı SAM'de biraz daha düşük, doğruluk farkı küçük (%95,6 ile %96 arası). Bu sayılar 5 tohumun ortalaması; farkın büyüklüğü küçük, yönü tutarlı.
- **Eğitim kaybı.** Düz çözümler eğitim kaybında biraz geride (0,032 ile 0,037; tam batch SGD 0,029). Düzlük bedelsiz değil.
- **Eyer ve ölçek.** Özdeğerler [−1, 5]. Yeniden ölçeklemede *λ*ₘₐₓ 2, 4,25, 16,06: aynı fonksiyonun üç farklı keskinliği.
- **SAM adımı** elle hesapla aynı: (0,2679; 1,7814).
- **İki kuyu.** *L*'nin en küçüğü dar kuyuda, `L_SAM`'ınki geniş kuyuda.
- **Kesitler.** 20 yönün ortalamasında SAM+batch 8 çözümü her iki yöne de daha yavaş yükselir. Sıfır noktasındaki kaybı biraz yüksektir (0,035 ile 0,028).
- **Budama.** %7'ye kadar iki kural arasında fark yok; %3,6 ve %2,9'da ilk ilklendirmeye sıfırlama (bilet) rastgele ilklendirmeden birkaç puan iyi; %2'nin altında ikisi de çöker. 5 tohumlu küçük bir MLP deneyi; "bilet" etkisi gözlenir ama zayıf ve dar bir aralıktadır. Özgün makalenin büyük ağlardaki bulgusunu bu deney kanıtlamaz.

2B kesitte (ASCII haritada) ortadaki boşluk (düşük kayıp) düzgün bir vadi oluşturur; sağ ve alt köşeler yüksek kayıp. Kayıp, kesitte bir yönde diğerinden çok daha hızlı artar: yüzey izotropik değil.

### Sık yapılan hatalar

**Hata 1.** "Düz minimum her zaman iyidir" demek. Belirti: yeniden ölçekleme ile keskinliği değiştirip aynı modelin "daha iyi" göründüğünü sanmak. Neden: *λ*ₘₐₓ ölçeğe bağlı (bölüm 3). Düzeltme: karşılaştırmayı aynı mimari, aynı ilklendirme ve normalizasyon altında yap; mümkünse ölçek değişmez ölçü kullan.

**Hata 2.** Tek bir rastgele yönden kesit çizip sonuç çıkarmak. Belirti: kesit simetrik değil, iki çözüm farklı sıralanıyor. Neden: tek yön en dik yönü kaçırabilir. Düzeltme: birçok yönün ortalaması ve *λ*ₘₐₓ birlikte rapor edilir.

**Hata 3.** SAM'de ikinci gradyanı yanlış noktada hesaplamak ya da güncellemeyi bozulmuş noktaya uygulamak. Belirti: eğitim kaybı beklenenden çok kötü. Neden: *g*′, *θ* + *ε̂*'da hesaplanmalı, ama güncelleme orijinal *θ*'ya uygulanmalı. Düzeltme: kodun `egit` fonksiyonundaki sıra.

**Hata 4.** SAM maliyetini unutmak. Belirti: eğitim iki kat uzun sürer. Düzeltme: bütçeyi adım sayısı değil geçiş sayısıyla karşılaştır; adil karşılaştırma için SGD'ye de 2 kat adım ver.

**Hata 5.** Lottery ticket deneyinde eğitilmiş değerlere sıfırlamak. Belirti: "bilet" etkisi görünmüyor. Neden: kural kalan ağırlıkların *ilk* değerlerine dönmeyi ister. Düzeltme: *θ*₀'ı saklayıp her turda onunla başla.

**Hata 6.** Grokking'i erken durdurmayla kaçırmak. Belirti: eğitim kaybı sıfır, doğrulama düşük; sabrın bitti. Neden: gecikmeli genelleme çok uzun sürebilir. Düzeltme: bu rejimde eğitimi uzun sürdür, doğrulamayı izle; ama gecikmeli genellemenin *her* problemde olmadığını da bil (bölüm 7'deki NumPy denemesi ve sönüm 0 koşusu).

**Hata 7.** Budanmış ağırlıkların gradyanını yok saymamak. Belirti: kapanan ağırlıklar yeniden canlanır. Düzeltme: gradyanı ve her güncellemeden sonra ağırlığı maskeyle çarp (kodda `adam_egit`).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Kayıp yüzeyinde gradyanı sıfır olan bir noktanın Hessian özdeğerleri 4, 1 ve −0,5 çıktı. Bu nokta nedir?

a) Yerel minimum, çünkü gradyan sıfır

b) Yerel maksimum, çünkü bir özdeğer negatif

c) Eyer noktası, çünkü işaretler karışık

d) Düz minimum, çünkü özdeğerler küçük

**Soru 2.** Bir minimumda λ\_max = 50 ve tam batch gradyan inişi η = 0,05 ile çalışıyor. Minimuma çok yakın bir noktadan başlarsak ne olur?

a) Yakınsar: adım küçük olduğundan çarpan 1'den küçüktür

b) Iraksar: |1 − ηλ| = 1,5 olduğundan sapma her adımda büyür

c) Sönümlü salınır: çarpan negatif ama mutlak değeri 1'den küçük

d) Tam minimumda kalır: gradyan sıfıra çok yakındır

**Soru 3.** SAM'de θ noktasında gradyan g = (3, 4) ve ρ = 0,1. Bozulma vektörü ε̂ nedir?

a) (0,3; 0,4), g'nin 0,1 ile çarpılmış hâli

b) (0,6; 0,8), birim gradyan g/‖g‖ (ρ ile çarpılmadan)

c) (0,1; 0,1), her bileşen için ρ

d) (0,06; 0,08), ρ·g/‖g‖ hesabı sonucu

**Soru 4.** L(a,b) = ½(ab − 1)² için (a,b) = (3, 1/3) noktasında λ\_max nedir? Bu sonuç keskinlik ölçüsü hakkında ne söyler?

a) ≈ 9,11; aynı fonksiyon için ölçek değişince keskinlik değişir

b) 2; ab = 1 olan her noktada keskinlik aynıdır

c) 3,33; keskinlik a ile b'nin ortalamasıdır

d) 0; minimumda eğrilik her zaman sıfırdır

**Soru 5.** Lottery ticket deneyinde (IMP) her turda bir ağırlık maskesi kapatıldıktan sonra kalan ağırlıklar hangi değerlerle eğitime başlar?

a) Rastgele yeni bir ilklendirmeyle; böylece bilet etkisi ölçülür

b) Sıfırla; budanan yapı kendi başına öğrensin

c) İlk ilklendirmedeki (θ₀) kendi değerleriyle; maske korunur

d) Bir önceki turun eğitilmiş değerleriyle; eğitim kaldığı yerden sürer

### Kendin yap

1. **Kaynağa bakmadan yaz.** Kendi küçük ağın için Hessian-vektör çarpımını (merkezi fark) ve güç yinelemesini yaz, *λ*ₘₐₓ'ı ölç. Beklenen: eğitilmiş ağda pozitif bir sayı; *η* > 2/*λ*ₘₐₓ yaptığında tam batch kayıp ıraksar, *η* < 2/*λ*ₘₐₓ iken yakınsar.
2. **Bozup ölç.** Sapmasız bir ReLU ağı kur. Birinci katman ağırlığını *γ* ile, ikinciyi 1/*γ* ile çarp (*γ* = 1, 2, 4). Çıktının değişmediğini ve *λ*ₘₐₓ'ın değiştiğini ölç. Bonus: bölüm 7'deki `grok.py`'yi kendin çalıştır (GPU'da sönüm 1 için yaklaşık 2 dakika) ve eğitim ile doğrulama doğruluğunu ayrı çiz. Sonra bu derste denenmeyenleri dene: sönüm 5 ve 20, tek katmanlı transformer, MLP.
3. **Medium yazısı.** Başlık: "Düz minimum efsanesi: keskinlik neden ölçekle değişir". Üç şekil fikri: (1) *ab* = 1 hiperbolü ve üzerinde *λ*ₘₐₓ'ın değişimi; (2) iki kuyulu 1B örnekte *L* ve `L_SAM` eğrileri; (3) kendi ağının 20 yönlü ortalama kesiti, SGD ve SAM yan yana.

## Cevaplar

### Konu 1: Aşırı öğrenme, bias-variance ve double descent

#### Önce hatırla

**Soru 1.** ‖*g*‖ = 10 > 5. Katsayı *s* = 5/10 = 0,5. *g*′ = (3, 4); normu 5, yönü aynı. Değere göre kırpma *c* = 5 ise (5, 5) verir ve yönü değiştirir.

**Soru 2.** Kayba *λ*/2‖*θ*‖² eklenirse gradyana *λθ* eklenir; güncelleme *θ*ₜ = (1 − *ηλ*)*θ*ₜ₋₁ − *η*∇*L*(*θ*ₜ₋₁) olur. Yani her adımda ağırlıklar (1 − *ηλ*) ile küçülür. Düz SGD'de L2 ile ağırlık sönümü eşdeğerdir; Adam'da değildir (AdamW bu yüzden var). Bu derste "küçük norm" fikri genelleme açısından önem kazanacak.

**Soru 3.** *y* = *f*(*x*) + *ε*, *ε* ∼ 𝒩(0, *σ*²) varsayılırsa *p*(*y* ∣ *x*) = 𝒩(*f*(*x*), *σ*²). Negatif log-olabilirlik ((*y* − *f*(*x*))²)/2*σ*² + sabit; toplam üzerinden en küçük karelere (MSE) denk. Bu derste de aynı gürültü modelini kullanacağız; *σ*² ayrıştırmada "indirgenemez hata" olarak çıkacak.

#### Kendini sına

**Soru 1: c)** Doğru: 0,016. 2*σ*²*p*/*n* = 2·0,04·10/50 = 0,8/50 = 0,016. 0,008 çarpan 2'yi unutmak. 0,040 yalnız *σ*². 0,080 2*σ*²*p*/5 gibi yanlış bir böleni kullanmak.

**Soru 2: b)** Doğru: 0,38. Ayrıştırma bias^2+variance+*σ*² = 0,04 + 0,09 + 0,25. 0,13 indirgenemez gürültüyü unutur. 0,29 variance'ı, 0,34 bias^2'yi unutur. Gürültü, hiçbir modelin azaltamadığı bir tabandır.

**Soru 3: d)** Doğru: *p* = *n* = 40 (interpolasyon eşiği). Bu noktada tek bir interpolasyon çözümü vardır ve gürültüyü büyük bir normla ezberler; yalnız-gürültü varyansı *σ*²*p*/(*n* − *p* − 1) ve *σ*²*n*/(*p* − *n* − 1) bu noktada sonsuzdur. *p* = 20'de hata düşüktür; *p* = 80'de ikinci inişe girilmiştir; *p* = 1'de model yetersizdir (bias).

**Soru 4: a)** Doğru: ilk seçenek. Kodda %78,4 ölçüldü. Seçim test etiketlerini de görür; 2000 öznitelikten tesadüfen korelasyonlu olanlar test etiketleriyle de uyuşur. Doğru yöntem (seçim yalnız eğitimle) %49,7 verdi. Test doğruluğu şanstan düşük çıkmaz; sızıntı onu yükseltir.

**Soru 5: c)** Doğru: en küçük ℓ₂ normlu. Gradyan *F*ᵀ(·) biçimindedir, yani row(*F*) içindedir; *θ*₀ = 0 ile başlayınca bütün iterasyonlar satır uzayında kalır. Satır uzayındaki tek interpolasyon çözümü *F*⁺*y*'dir; başka çözümler sıfır uzayından *v* ekler ve ‖*θ*‖² = ‖*θ*\*‖² + ‖*v*‖² büyür. ℓ₁ tercihi GD'nin değil, ℓ₁ cezasının özelliğidir.

### Konu 2: Düzenlileştirme: L2, dropout, label smoothing, early stopping

#### Önce hatırla

**Soru 1.** Beklenen hata = bias² + varyans + indirgenemez gürültü. Kapasite artınca bias² düşer, varyans artar. Düzenlileştirme varyansı bastırır; karşılığında bir miktar bias ekler.

**Soru 2.** SGD'de L2 cezasının gradyanı *λw* olur ve güncelleme *w* ← (1 − *ηλ*)*w* − *η*∇*L* biçimine girer: bu ağırlık sönümüdür. Adam'da *λw* terimi de gradyana katılır ve ikinci momente bölünür. Sönüm parametre başına farklı ölçeklenir. AdamW sönümü Adam adımının dışında uygular.

**Soru 3.** ∂*L*/∂*z* = *p* − *y*. Türetmede yalnız Σₖ *y*ₖ = 1 kullanılır; hedef toplamı 1 olan herhangi bir dağılım olabilir. Sonuç aynı kalır: *p* − *ỹ*. Bu dersin label smoothing bölümü bunu kullanır.

#### Kendini sına

**Soru 1: c)** Doğru: 5,0. Tutma olasılığı q = 1 − 0,2 = 0,8; tutulan birim 1/q = 1,25 ile çarpılır: 4 · 1,25 = 5. 3,2 değeri 4·0,8'dir (yanlış yönde ölçekleme). 4,0 ölçeklemenin hiç yapılmamış hâlidir; o zaman beklenen değer 3,2 olurdu. 20, 1/p ile çarpmaktır; ölçek 1/q'dur, 1/p değil.

**Soru 2: b)** Doğru: ikinci seçenek. σw² küçük = önsel dar = "ağırlık sıfıra yakın" inancı güçlü; λ = σ²/σw² büyür. Birinci seçenek tersini söyler. Dördüncü seçenek L1'e özgüdür: L2'de ağırlıklar küçülür ama tam sıfır olmaz (a/(1+λ)). Üçüncü seçenek λ'nın σw²'ye bağlı olduğunu yok sayar.

**Soru 3: d)** Doğru: 6. Var = σ²/q + μ²(1/q − 1) = 1/0,5 + 4·(2 − 1) = 2 + 4 = 6. Çıkarımdaki varyans 1 olduğundan oran 6. 2 yalnız birinci terimdir; 4 yalnız ikincisidir; 5 maskeyi hiç hesaba katmadan iki terimi toplar (σ²+μ² = E[x²]'dir, varyans değil). Bu fark BatchNorm'un hareketli varyansını bozar.

**Soru 4: a)** Doğru: 0. Yumuşak eşikleme: sign(a)·max(|a| − λ, 0) = max(0,8 − 1, 0) = 0. 0,4 L2 çözümüdür (0,8/2); L1 değil. 0,8 cezanın etkisini yok sayar. −0,2 ham farktır; eşiklemenin max(·,0) adımı atlanmış (ve işaret de yanlış olurdu).

**Soru 5: c)** Doğru: 0,85. ỹ\_t = (1 − ε)·1 + ε/C = 0,8 + 0,05. Diğer üç sınıfın her biri ε/C = 0,05; toplam 0,85 + 3·0,05 = 1. 0,80 düzgün dağılımdan gelen payı unutur (o zaman toplam 1 olmaz). 0,95 ve 0,75 formülü yanlış işaretle kurar.

### Konu 3: Veri artırma: mixup, CutMix, RandAugment

#### Önce hatırla

**Soru 1.** Maske *m* ∼ Bernoulli(*q*) ve *y* = *mx*/*q*. *E*[*m*] = *q* olduğundan *E*[*y*] = (*q*/*q*) *x* = *x*. Ölçek 1/*q*.

**Soru 2.** Aynı görüntünün artırılmış kopyaları hem eğitime hem teste düşer. Bu veri sızıntısıdır (data leakage): test, eğitimde görülmüş içerikle ölçülür ve doğruluk olduğundan iyi çıkar. Önce böl; artırmayı yalnız eğitim kümesine uygula.

**Soru 3.** CE(*p*, *ỹ*) = −Σₖ *ỹ*ₖ ln *p*ₖ. `ỹ = λy_a + (1 − λ)y_b` ise `CE = λ CE(p, y_a) + (1 − λ) CE(p, y_b)`. Bu dersin mixup bölümü bunu kullanır.

#### Kendini sına

**Soru 1: b)** Doğru: 0,58. `x̃ = λx_A + (1 − λ)x_B = 0,4 + 0,18`. 0,70 λ'yı yok sayar (λ = 0,5 gibi davranır). 0,82 ağırlıkları ters yerleştirir (B'ye 0,8 verir). 0,40 yalnız A'nın payıdır; (1−λ)x\_B terimi eksik.

**Soru 2: d)** Doğru: 0,875. Kutu alanı 16·8 = 128; toplam 32·32 = 1024; B'nin payı 0,125, A'nın payı 1 − 0,125 = 0,875. 0,125 B'nin ağırlığıdır, A'nın değil. 0,5 alanı hesaba katmaz. 0,75 kenar oranından gelen rastgele bir sayıdır; etiket kenar değil alan oranıyla belirlenir.

**Soru 3: a)** Doğru: plaka okuma. Çevrilmiş karakter başka bir karakter ya da anlamsız bir şekil olur; etiket (metin) artık görüntüyle uyuşmaz. Öbür üç görevde yatay çevirme içerik anlamını değiştirmez; kedi köpek örneğinde bakış yönü etikete bağlı değildir.

**Soru 4: c)** Doğru: 0,625. σ²[ρ + (1−ρ)/T] = 0,5 + 0,5/4 = 0,625. 0,25 ρ=0 sonucudur. 0,5 T sonsuz olunca varılan sınırdır; T = 4 için henüz ulaşılmaz. 1,0 tek kopyanın varyansıdır; ρ<1 iken ortalama varyansı düşürür.

**Soru 5: b)** Doğru: (90, 40, 170, 100). Çevirmeden sonra eski sağ kenar yeni sol kenar olur: x₁' = 200 − 110 = 90, x₂' = 200 − 30 = 170. Birinci seçenekte x₁' > x₂' olur: geçersiz kutu. Üçüncü seçenek dikey çevirmedir. Dördüncü seçenek W'yi ekleyen ötelemeyi unutur; kutu görüntünün dışına düşer.

### Konu 4: Kayıp yüzeyi: keskinlik, SAM, grokking, lottery ticket

#### Önce hatırla

**Soru 1.** *L* = (1/2)*λw*² için güncelleme *w* ← (1 − *ηλ*)*w*. Yakınsama için |1 − *ηλ*| < 1, yani 0 < *η* < 2/*λ*. Çok boyutta koşul en büyük özdeğer için sağlanmalı: *η* < 2/*λ*ₘₐₓ.

**Soru 2.** *u* birim vektör iken yönlü türev ∇*L*·*u*. Cauchy–Schwarz eşitsizliğine göre ∇*L*·*u* ≤ ‖∇*L*‖, eşitlik yalnız *u* gradyanla aynı yöndeyken. SAM'in "en kötü yön" hesabı bu eşitsizliği kullanır.

**Soru 3.** Güncellemede ağırlık (1 − *ηλ*) ile çarpılır; norm küçülür. Büyük normlu (ezberleyen) çözümler zamanla cezalandırılır, daha küçük normlu çözüm tercih edilir. Grokking bölümü bunu kullanır.

#### Kendini sına

**Soru 1: c)** Doğru: eyer noktası. İşaretler karışık: iki yönde yukarı, bir yönde (−0,5 özvektörü) aşağı kıvrılma. Gradyanın sıfır olması minimum olduğunu göstermez (ilk seçenek). Maksimum için bütün özdeğerler negatif olmalı. Düz minimum için bütün özdeğerler küçük ve pozitif olmalı; −0,5 negatiftir.

**Soru 2: b)** Doğru: ıraksar. Sapma her adımda (1 − ηλ) = 1 − 2,5 = −1,5 ile çarpılır; |−1,5| > 1. Koşul η < 2/λ = 0,04; 0,05 bunu aşıyor. Yakınsama çarpanın mutlak değerine bağlıdır, adım küçüklüğüne değil. Sönümlü salınım |çarpan| < 1 ister. Gradyan sıfıra yakınsa da sapma büyüdükçe gradyan da büyür.

**Soru 3: d)** Doğru: (0,06; 0,08). ‖g‖ = 5; ε̂ = 0,1·(3,4)/5. ‖ε̂‖ = 0,1 = ρ, yani top yüzeyinde. (0,3; 0,4) normu 0,5; yani ρ·g (norm bölünmemiş) hatası. (0,6; 0,8) birim gradyandır (norm 1); ρ ile çarpma adımı unutulmuş. (0,1; 0,1) gradyan yönünü kullanmaz.

**Soru 4: a)** Doğru: λ\_max = a² + b² = 9 + 1/9 ≈ 9,11. (3,1/3) ile (1,1) aynı fonksiyonu (ab = 1) ve aynı kaybı (0) verir, ama λ\_max 9,11'e karşı 2. İkinci seçenek bunun tersini söyler. 3,33 (a + b) bir hesap hatasıdır. Sıfır özdeğer ab = 1 eğrisi boyunca olan yönde; diğer yönde eğrilik a² + b².

**Soru 5: c)** Doğru: θ₀'daki ilk değerler. Hipotez, alt ağın *aynı ilk ağırlıklarla* iyi eğitildiğini söyler. Rastgele yeniden ilklendirme kontrol deneyidir (ilk seçenek), bilet değil. Sıfır ilklendirme simetri sorunu yaratır (Ders 3.4). Eğitilmiş değerlerle devam, standart "budama ve ince ayar"dır; bilet deneyi değil.

## Ders özeti

- Beklenen test MSE'si bias² + varyans + *σ*² toplamıdır. Kapasite arttıkça bias² düşer, varyans artar; test hatası U çizer. *p* = *n* interpolasyon eşiğinde hata tepe yapar, en küçük normlu çözümle *p* büyüdükçe yeniden düşer: double descent.
- Düzenlileştirme öğrenmeyi kısıtlar ve genelleme açığını kapatır. L2 Gauss önselinden, L1 Laplace önselinden çıkar; L1 seyrek çözüm verir. Dropout ters ölçeklemeyle beklenen değeri korur, çıkarımda kapanır ve BatchNorm'dan önce konmaz. Label smoothing hedefi yumuşatır; early stopping doğrulama kaybının en düşük olduğu noktada durur.
- Veri artırma, değişikliğin etiketi bozmadığını varsayar; bu varsayım göreve bağlıdır. mixup girdileri ve etiketleri *λ* ile karıştırır. CutMix'te etiket ağırlığı kutunun gerçek alan oranından gelir. Tespitte kutu etiketi de dönüşümle birlikte hesaplanır.
- Gradyanı sıfır olan noktayı Hessian özdeğerleri sınıflandırır: hepsi pozitifse minimum, işaretler karışıksa eyer. *λ*ₘₐₓ ölçeğe bağlıdır; düz minimum tek başına iyi demek değildir. SAM, *ε̂* = *ρ**g*/‖*g*‖ noktasındaki gradyanla güncelleme yapar. Grokking ve lottery ticket her kurulumda çıkmaz.

## Gezinme

- Önceki ders: Derin Öğrenme 3.4 — Eğitimi kararlı kılmak (yakında)
- Sonraki ders: Derin Öğrenme 3.6 — PyTorch ve eğitim pratiği (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Deep Double Descent (2019)](https://arxiv.org/abs/1912.02292) — Konu 1: giriş ve etkin model karmaşıklığı (EMC) varsayımı; model, epoch ve örnek bazlı çift iniş şekilleri.

Kaynak 2: [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/) — Konu 1: Bölüm 8 (Measuring performance): gürültü, bias, variance ve double descent; ardından düzenlileştirme bölümü (örtük düzenlileştirme). Konu 2: düzenlileştirme bölümü: açık ve örtük düzenlileştirme, gürültü ekleme, erken durdurma. Konu 3: Bölüm 9 (düzenlileştirme): veri artırma kısmı; kitabın ilgili not defteri "Augmentation". Konu 4: Bölüm 20 ("Why does deep learning work?"): genelleme ve lottery ticket konuları (kitabın ilgili not defteri: "Lottery tickets").

Kaynak 3: [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/) — Konu 1: Bölüm 5.2 (kapasite, aşırı ve yetersiz öğrenme) ve 5.4 (bias ve variance). Konu 2: Bölüm 7, "Regularization for Deep Learning": norm cezaları, MAP yorumu, erken durdurma ve dropout alt bölümleri. Konu 3: Bölüm 7.4 (Dataset Augmentation) ve 7.5 (Noise Robustness). Konu 4: Bölüm 8.2.2 (Local Minima) ve 8.2.3 (Plateaus, Saddle Points and Other Flat Regions): kritik noktalar, eyer noktaları.

Kaynak 4: [Dive into Deep Learning](https://d2l.ai/) — Konu 1: 4.5 "Generalization in Deep Learning" (eski adıyla "Model Selection, Underfitting, and Overfitting"). Konu 2: 2.7 "Weight Decay" ve 4.6 "Dropout"; her ikisinin PyTorch kodu. Konu 3: Bölüm 32.1 "Image Augmentation" (32: Computer Vision); PyTorch kodu ile.

Kaynak 5: [MIT 6.7960 Deep Learning](https://deeplearning6-7960.github.io/) — Konu 1: genelleme ve örtük düzenlileştirme konulu dersler (ders listesinden ara). Konu 4: genelleme ve optimizasyon dersleri.

Kaynak 6: [Sharpness-Aware Minimization (2020)](https://arxiv.org/abs/2010.01412) — Konu 4: özet ve yöntem bölümü: min-max amaç, birinci mertebe yaklaşım, algoritma.

Kaynak 7: [The Lottery Ticket Hypothesis (2019)](https://arxiv.org/abs/1803.03635) — Konu 4: giriş ve yinelemeli budama algoritması bölümü.

Kaynak 8: [Grokking (2022)](https://arxiv.org/abs/2201.02177) — Konu 4: modüler aritmetik deneyleri ve ağırlık sönümü sonuçları.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
