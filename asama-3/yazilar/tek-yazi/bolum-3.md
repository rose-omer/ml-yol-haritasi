## 3. Optimizasyon: SGD'den AdamW'ye

Bölüm 2'de MLP'yi sıfırdan eğittik. Güncelleme satırı tek ve basitti: θ ← θ − η·g. Ama iki sayıyı gözümüz kapalı seçtik: öğrenme oranı η = 0,5 ve batch boyutu. Bu bölüm o iki seçimi hesaba döker. Sonra aynı satırı adım adım geliştirip AdamW'ye varır.

### Gradyan inişi, SGD ve mini-batch

Güncelleme kuralı birinci mertebe Taylor açılımından çıkar. Küçük bir Δ adımında kayıp L(θ+Δ) ≈ L(θ) + gᵀΔ olur. Cauchy–Schwarz eşitsizliği, sabit uzunluktaki adımlar içinde en çok azaltanın gradyanın tersi olduğunu söyler:

θₜ = θₜ₋₁ − η gₜ

Soru şu: η ne kadar büyük olabilir? İkinci dereceden bir yüzey al: L = ½ θᵀAθ. A'yı özdeğerlerine ayır. Her eksen ayrı ilerler:

uₜ,ᵢ = (1 − ηλᵢ)ᵗ · u₀,ᵢ

Her eksenin sıfıra gitmesi için |1 − ηλᵢ| < 1 gerekir. En sıkı koşulu en büyük özdeğer koyar:

η < 2 / λₘₐₓ

Bu sınır sayıyla doğrulandı. A = diag(1, 10) yüzeyinde sınır 0,200. η = 0,2'de dik eksenin çarpanı tam −1 olur ve kayıp 5'te takılır. η = 0,21'de kayıp ıraksar; 40 adımda 1,024·10⁴'e çıkar.

En iyi sabit oran da türetilir: η* = 2/(λₘᵢₙ + λₘₐₓ). Hız (κ − 1)/(κ + 1) olur; κ = λₘₐₓ/λₘᵢₙ koşul sayısıdır. Aynı yüzeyde η* = 0,1818 ve hız 0,8182. En iyi oranda bile dik eksen her adımda işaret değiştirir. Yörünge vadinin iki yamacı arasında zikzak çizer. κ = 100 olursa hız 0,98 olur; hatayı e kat küçültmek yaklaşık κ/2 = 50 adım sürer. Momentum bu zikzağı hedefler.

İkinci soru: her adımda bütün veriyi kullanmak şart mı? Değil. B örneklik bir mini-batch'in gradyanı yansızdır: E[ĝ] = g. Kovaryansı ise Σ/B olur. Gürültünün standart sapması 1/√B ile düşer. Batch'i 4 katına çıkarmak gürültüyü yarıya indirir, ama adım maliyetini 4 katına çıkarır.

Ölçüm bunu doğruladı. E‖ĝ − g‖² ile tr(Σ)/B oranı B = 1, 4, 16, 64, 256 için 0,97 ile 1,04 arasında çıktı. Aynı regresyonu η = 0,05 ile üç batch boyutunda çözdük. Son 100 adımda çözüme ortalama uzaklık: B = 1 için 0,143; B = 10 için 0,033; B = 2000 için 0,002.

Epoch ile adım farklı şeylerdir. n = 50 000 ve B = 128 için bir epoch 391 adım eder. Aynı epoch sayısıyla farklı batch boyutlarını karşılaştırmak, farklı sayıda güncellemeyi karşılaştırmaktır. Bir de veriyi her epoch başında karıştır: ardışık batch'ler aynı sınıftan gelirse gradyan yansız olmaktan çıkar.

Pratik kural: öğrenme oranı taramasını logaritmik ölçekte yap. Kaybın düzgün düştüğü en büyük değerin biraz altını seç. Kaybı toplam değil, ortalama al; yoksa η batch boyutuna bağlanır.

### Momentum ve Nesterov

Zikzak, gradyanın işaret değiştirmesinden doğar. Dik eksende gradyan her adımda yön değiştirir; düz eksende hep aynı yöndedir. Geçmiş gradyanları toplarsak işareti değişenler birbirini götürür, aynı yöndekiler birikir. Bu fikir momentumdur (PyTorch biçimi):

vₜ = β vₜ₋₁ + gₜ

θₜ = θₜ₋₁ − η vₜ

Sabit gradyanda v → g/(1 − β). Yani etkin öğrenme oranı η/(1 − β) olur: β = 0,9 için 10 kat. İşaret değiştiren gradyanda |v| yalnız 1/(1 + β) = 0,526 civarında kalır. Ölçüm de aynı: 10,000 ve 0,526.

Hızlanmanın kaynağı tek eksende görünür. v'yi eleyince xₜ = (1 + β − ηλ) xₜ₋₁ − β xₜ₋₂ çıkar. Karakteristik denklem r² − s·r + β = 0, s = 1 + β − ηλ. Jury koşulları kararlılık sınırını verir:

η < 2(1 + β) / λₘₐₓ

Kökler karmaşık eşlenikse |r| = √β olur ve hız λ'dan bağımsızdır. Bütün özdeğerler bu bölgeye sığacak biçimde seçilirse en iyi çarpan (√κ − 1)/(√κ + 1) olur. Adım sayısı κ yerine √κ ile büyür.

κ = 100 yüzeyinde ölçülen sonuç: SGD hızı 0,9802, momentum hızı 0,8182. Kayıp 10⁻³'ün altına SGD ile 213 adımda iner; momentum ve Nesterov ile 44 adımda. Kararlılık sınırı 0,02'den 0,038'e çıkar.

Nesterov gradyanı momentumun götüreceği noktada alır. Saklanan parametreyi ileri bakış noktası seçince kod şuna iner (PyTorch'un nesterov=True biçimi):

v = β v + g

p ← p − η (g + β v)

Üç adımlık elle örnek şu yüzeyde yapıldı: L = ½(θ₁² + 10θ₂²), η = 0,02, β = 0,9. Hızın dik bileşeni 10'dan 17'ye, sonra 19,9'a büyür; θ₂ koordinatı 0,8 → 0,46 → 0,062 diye düşer. Kayıp SGD'de 1,7536, momentumda 0,4150, Nesterov'da 0,5553 oldu. Üç adım kısa bir ufuktur; sıralama genel bir kural değildir.

Bir tuzak: kütüphaneler momentumu farklı yazar. EMA biçimi (1 − β) çarpanı taşır. Makaledeki η ile PyTorch'a yazdığın η arasında bu çarpan olabilir. Düz SGD için ayarladığın η'yı momentum eklerken aynen bırakırsan adımlar 10 kat büyür ve eğitim ıraksayabilir.

### RMSProp ve Adam

Momentum yönü düzeltir, ölçeği düzeltmez. Bir ağda ilk katman ağırlığının gradyanı 10⁻⁵, son katman sapmasınınki 10¹ olabilir. Tek η ikisine uymaz. Çözüm: her parametreyi kendi gradyan ölçeğine böl.

AdaGrad kare gradyanları toplar: Gₜ = Gₜ₋₁ + gₜ². Toplam hiç azalmaz, bu yüzden etkin oran yalnız düşer. Deney (η = 1): ilk gradyan 10, sonra hep 0,1. Adım yaklaşık 0,01'de takılır. İlk gradyan 0,1 olsaydı adım t = 10000'de 0,010000 olurdu; AdaGrad'da 0,007071.

RMSProp toplamı üstel ortalamayla değiştirir: vₜ = ρ vₜ₋₁ + (1 − ρ) gₜ². Geçmişi unutur. Ama v₀ = 0 olduğu için ilk adım η/√(1 − ρ) kadar büyüktür. η = 1 için: ρ = 0,9'da 3,1623; ρ = 0,99'da 10,0000.

Adam iki fikri birleştirir. Birinci moment yönü, ikinci moment ölçeği tahmin eder:

mₜ = β₁ mₜ₋₁ + (1 − β₁) gₜ

vₜ = β₂ vₜ₋₁ + (1 − β₂) gₜ²

m̂ₜ = mₜ / (1 − β₁ᵗ), v̂ₜ = vₜ / (1 − β₂ᵗ)

θₜ = θₜ₋₁ − η m̂ₜ / (√v̂ₜ + ε)

Bias düzeltmesinin kaynağı açık. Özyinelemeyi açınca E[mₜ] = (1 − β₁ᵗ) E[g] çıkar. Başlangıçta m ve v gerçek değerlerinden küçüktür; bölen bunu yansız yapar. Sonuç: ilk adım gradyanın ölçeğinden bağımsız olarak yaklaşık η olur. Gradyan 10⁻³, 1 ya da 10³ iken η = 0,1 için adım 0,09999900; 0,10000000; 0,10000000.

Elle örnek: f(θ) = θ², θ₀ = 1, η = 0,1. Üç adımda θ sırasıyla 0,900000; 0,800412; 0,701586 olur. Adım büyüklüğü 0,100000; 0,099588; 0,098826 kalır. Gradyan 2'den 1,6'ya düştü ama adım küçülmedi, çünkü m̂/√v̂ oranı 1'e yakındır. SGD ise gradyanla birlikte küçülür ve üstel iner.

Adam gradyan ölçeğine duyarsızdır. Kaybı 1000 ile çarptık. Adam'ın iki yörüngesi arasındaki en büyük fark 6,7·10⁻⁸ çıktı. SGD aynı öğrenme oranıyla 20 adımda 8,18·10³⁹'a patladı.

Adam'ın adımı kodda şöyle görünür:

```python
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g         # g'nin üstel ortalaması
        self.v = self.b2 * self.v + (1 - self.b2) * g * g     # g^2'nin üstel ortalaması
        m_hat = self.m / (1 - self.b1 ** self.t)              # bias düzeltmesi (birinci moment)
        v_hat = self.v / (1 - self.b2 ** self.t)              # bias düzeltmesi (ikinci moment)
        return theta - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
```

Varsayılanlar: η = 10⁻³, β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸. β₂ = 0,999 ölçeği yaklaşık 1000 adımın ortalamasıyla tahmin eder; bazı büyük model eğitimlerinde β₂ = 0,95 kullanılır, çünkü ani gradyan sıçramalarına daha çabuk tepki verir. ε yarım duyarlıkta da önemlidir: 10⁻⁸ float16'da sıfıra yuvarlanır. Bu yüzden eniyileyici durumu genellikle float32 tutulur. Adam parametre başına iki ek tensör tutar; float32'de bu 8 bayt ek bellektir. Kural: t sayacı 1'den başlasın. t = 0 olursa 1 − β⁰ = 0 olur ve bölme çöker.

### AdamW ve ağırlık sönümü

Büyük ağırlıklara ceza koymanın iki biçimi vardır. L2 düzenlileştirme kayba (λ/2)‖θ‖² ekler; gradyan ∇L + λθ olur. Ağırlık sönümü ise her adımda ağırlığı doğrudan küçültür.

SGD'de ikisi aynıdır. L2'li güncellemeyi aç: θₜ = θₜ₋₁ − η(gₜ + λθₜ₋₁) = (1 − ηλ) θₜ₋₁ − η gₜ. Bu, sönüm katsayısı ηλ olan ağırlık sönümüdür. 500 adımlık deneyde iki yörünge arasındaki fark 1,67·10⁻¹⁶ çıktı.

Adam'da eşdeğerlik bozulur. L2 terimi gradyana girer, m ve v'den geçer ve √v̂'ye bölünür. Sönüm payı ηλθ/(√v̂′ + ε) olur. Gradyanı büyük parametre az, küçük olan çok sönümlenir.

Elle örnek: iki parametre, ikisi de θ = 1, η = λ = 0,1. p1'in gradyan karesi ortalaması 100, p2'ninki 0,0004. AdamW'de ikisinin sönüm payı 0,010000. Adam+L2'de p1 için 0,000999, p2 için 0,089803. İki parametre arasındaki fark yaklaşık 90 kat. Üstelik p2'nin adımının neredeyse tamamı (0,0898 / 0,0988) sönümden gelir.

Daha çarpıcı bir deney: kayıp gradyanı sıfır, yalnız sönüm var. Adam+L2 ile λ = 0,1 ve λ = 0,001 aynı yörüngeyi verir; λ sadeleşir. t = 50'de ağırlık 0,5368'e düşer. AdamW (λ = 0,1) aynı noktada 0,9512'dedir. Yani Adam+L2'de λ'yı küçültmek sönümü küçültmez.

AdamW sönümü gradyandan ayırır:

θₜ = (1 − ηλ) θₜ₋₁ − η m̂ₜ / (√v̂ₜ + ε)

Moment hesabına yalnız kayıp gradyanı girer. Her koordinat aynı oranda küçülür. Sönümün zaman sabiti 1/(ηλ) adımdır: ηλ = 10⁻⁵ için 100 000 adım. PyTorch varsayılanları lr = 1e-3 ve weight_decay = 1e-2'dir. Tipik başlangıç noktaları: küçük ve orta modellerde 0,01; görü dönüştürücülerinde 0,05; büyük dil modellerinde 0,1. Bunlar kesin kural değildir; katsayıyı doğrulama kaybıyla ayarla.

Makaledeki AdamW ile PyTorch'unki aynı değildir. PyTorch sönümü öğrenme oranıyla çarpar. Makalenin λ değerini PyTorch'a taşırken temel öğrenme oranına böl.

Sönüm her parametreye uygulanmaz. Sapmayı sıfıra çekmek girdiye duyarlılığı azaltmaz; yalnız çıktının düzeyini bozar. Deneyde b = 5 olması gereken regresyonda sapmaya sönüm uygulayınca b = 1,9458 çıktı. Sönümsüz hâlde b = 5,0179 oldu. Pratik kural: ndim < 2 olan tensörlere (sapma, normalizasyon ölçeği) sönüm uygulama:

```python
decay, no_decay = [], []
for ad, p in model.named_parameters():
    if not p.requires_grad:
        continue
    (decay if p.ndim >= 2 else no_decay).append(p)
opt = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.05},
     {"params": no_decay, "weight_decay": 0.0}],
    lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
```

### Öğrenme oranı çizelgeleri

Sabit η iki işi birden yapamaz. Gürültülü gradyanla ağırlıklar en iyi noktanın çevresinde titrer. Tek parametreli L = (λ/2)θ² modelinde gradyan gürültüsünün varyansı σ² olsun. Kararlı durum varyansı şuna eşittir:

V = ησ² / (λ(2 − ηλ))

Taban η ile orantılıdır. Ölçüm formülü doğruladı: η = 0,5 için 0,33053 (formül 0,33333); η = 0,02 için 0,01012 (formül 0,01010). λ = σ = 1 alınca η = 0,5'in kayıp tabanı 0,167, η = 0,02'ninki 0,00505. Büyük oran yaklaşık 34 kat hızlıdır ama taban 33 kat yüksektir. Çözüm: η zamanla değişsin. Eğitimin sonunda küçük olsun.

Kosinüs azalma bunu düzgün yapar:

ηₜ = ηₘᵢₙ + ½ (η₀ − ηₘᵢₙ)(1 + cos(πt/T))

Eğri iki uçta yataydır: başta ve sonda yavaş, ortada hızlı iner. Önemli ayrıntı: T önceden bilinmelidir. Eğitimi erken kesersen oran henüz küçülmemiştir.

Başa küçük bir oran da gerekir. Saf gürültüde (gerçek gradyan sıfır) Adam'ın düzeltilmiş birinci momentinin varyansı kapalı biçimde çıkar:

Var(m̂ₜ) = σ² · (1 − β)/(1 + β) · (1 + βᵗ)/(1 − βᵗ)

t = 1'de RMS(m̂) = 1'dir. t = 100'de 0,2285'e iner (kuram 0,2294). Yani gürültü baskınken ilk adım, kararlı durumun yaklaşık 4,4 katıdır. Her parametre, sinyal olmasa bile η civarında rastgele oynar. Warmup bu sıçramayı yumuşatır. İki açıklama daha var: ilk adımlarda eğrilik büyük olabilir ve ilk büyük güncellemeler katman çıktılarının ölçeğini bozabilir. İkisi de gözlemdir, genel kuram değildir.

Yaygın tarif doğrusal warmup artı kosinüs azalmadır. T = 1000, Tw = 100, ηₘₐₓ = 0,1 için t = 0'da oran 0,001; t = 99'da 0,1; t = 550'de 0,05 olur. PyTorch'ta sıra önemlidir: önce opt.step(), sonra sched.step().

ηₘₐₓ'ı seçmek için oran aralık testi var. Oranı her adımda üstel artır, yumuşatılmış kaybı çiz. İki ay verisinde, 2-32-2 MLP ve 120 adımla: kayıp η ≈ 10⁻²'ye kadar 0,48 civarında kımıldamaz; en küçük değerine η ≈ 1,24'te ulaşır; η = 4,44'te 0,6610'a fırlar. Öneri dipteki oranın onda biridir: 0,124. Bu bir uygulama kuralıdır, kanıtlı sonuç değildir.

Son kural batch boyutuyla ilgilidir: batch k kat büyürse η'yı k kat büyüt. Türetme iki şeyi eşler: k küçük adımın beklenen yer değişimi k·η·g'dir, bir büyük adımınki η′·g. İkisi η′ = kη ile eşitlenir; gürültü varyansı da eşleşir. Doğrusal regresyonda sonuç: B = 16, η = 0,01 ile kayıp 0,1209. B = 128'de η = 0,01 bırakılırsa 0,2607. η = 0,08 yapılırsa tekrar 0,1209. Kural yalnız ağırlıklar k adımda az değişirse geçerlidir; bu yüzden büyük batch'te warmup gerekir.

Eniyileyici artık sağlam: Adam yönü ve ölçeği, AdamW sönümü, çizelge de oranı yönetiyor. Ama bu hesabın hepsi gradyanın ağın başına ulaştığını varsayıyor. Gradyan ilk katmana varmadan 10⁻⁵ civarına küçülürse ya da patlarsa, hangi eniyileyici onu kurtarır? Sonraki bölüm tam bunu sorar.

Bu bölümün tam dersleri: https://rose-omer.github.io/ml-yol-haritasi/asama-3/modul-3.html
