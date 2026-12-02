## 5. Genelleme

Gradyan kırpma eğitimi kararlı kıldı: kayıp artık patlamıyor, düşüyor. Ama düşen kayıp iyi bir model demek değil. Eğitim kaybı sıfıra inebilir ve model görmediği veride yine de kötü olabilir. Bu bölüm dört adımda bu boşluğu kapatıyor: önce ölçeriz, sonra kısıtlarız, sonra veriyi çoğaltırız, en sonda kayıp yüzeyine bakarız.

### Aşırı öğrenme, bias-variance ve double descent

Önce ölçüm. Veriyi üçe böl: eğitim kümesi parametreleri öğretir, doğrulama kümesi kararları verir (derece, öğrenme oranı, ne zaman durulacağı), test kümesi yalnız en sonda, bir kez ölçülür. Test sonucuna bakıp model değiştirirsen test kümesi doğrulama kümesine dönüşür.

Sızıntı (data leakage) bu ayrımı sessizce bozar. Derste bir deney var: etiketler tamamen rastgele, 2000 öznitelik, 50 eğitim ve 50 test örneği. Öznitelik seçimini tüm veriyle yaparsan test doğruluğu 0,784 çıkar. Seçimi yalnız eğitim kümesiyle yaparsan 0,497 çıkar. Şans 0,50. Seçim, test etiketlerini de görmüştür.

Peki test hatası neden eğitim hatasından büyüktür? Doğrusal modelde bunu tam hesaplayabiliriz. Etiketler y = f + ε, gürültü varyansı σ², n örnek, p parametre. Şapka matrisi H için tr(H) = p ve (I − H)H = 0. Toplam kare hatanın beklentisi eğitimde ‖(I − H)f‖² + σ²(n − p), testte ‖(I − H)f‖² + σ²(n + p) olur. İkisini n'ye böl ve farkı al:

E[R_test] − E[R_eğitim] = 2σ²p / n

Her ek parametre eğitim hatasını σ²/n kadar yapay düşürür, test hatasını σ²/n kadar yükseltir. Derste n = 20, σ = 0,3, p = 5 için kuram 0,045 verir. Kodda ölçülen 0,0455.

Test hatasının kendisi üç parçaya ayrılır. Sabit bir x için gerçek model y = f(x) + ε, öğrenicinin ortalama tahmini f̄(x):

beklenen test MSE = bias² + variance + σ²

Türetme sıfır ekleme hilesiyle başlar: y − f̂ = (f − f̄) + (f̄ − f̂) + ε. Kareyi açınca üç çapraz terim kalır ve üçü de sıfırlanır; çünkü ε'nun ortalaması sıfırdır ve f̄ − f̂'nin ortalaması tanım gereği sıfırdır. Geriye bias², variance ve indirgenemez σ² kalır. Hiçbir model σ²'yi azaltamaz.

Küçük bir sayı örneği: gerçek değer 2, σ² = 1, dört örnek, tahmin edici c·ȳ. Yansız c = 1 için toplam 1,25. c = 0,9 için bias² 0,04, variance 0,2025, toplam 1,2425. Yani biraz bias eklemek, variance'ı daha çok düşürür. En iyi c = 0,9412 ile toplam 1,2353 olur. Düzenlileştirmenin özü budur.

Polinom derece taraması (n = 20, σ = 0,3) U eğrisini gösterir. Test hatası d = 3'te 0,1125 ile en küçüktür. d = 13'te 0,9999, d = 19'da yaklaşık 10⁶ olur. d = 19'da eğitim hatası 0'dır; bias² sıfırdır, patlayan yalnız variance'tır. Ölçülen Monte Carlo test MSE ile bias² + variance + σ² dört hane uyuşur (d = 3 için 0,1124 ve 0,1125).

Klasik hikâye burada biter: model büyüdükçe hata yükselir. Modern ağlar bunu tersine çevirir. Doğrusal modelde p = n noktası interpolasyon eşiğidir; model her etiketi sıfır hatayla ezberleyebilir. Eşikte variance sonsuza gider: p < n − 1 için σ²p/(n − p − 1), p > n + 1 için σ²n/(p − n − 1). Ama eşiğin ötesinde hata yeniden düşer. Buna double descent (çift iniş) denir.

Derste rastgele ReLU özniteliklerle ölçüldü (n = 40 örnek, 40 tekrarın ortancası). En küçük normlu çözümde test MSE p = 25'te 1,52 ile klasik minimuma iner. p = 40'ta 27,1'e fırlar. p = 1600'de 0,47'ye düşer. Parametre vektörünün normu tepede 31,3'tür, p = 1600'de 0,44. Sabit λ = 1 ridge tepeyi siler: p = 40'ta 0,64.

İkinci iniş neden olur? p > n iken sonsuz sayıda interpolasyon çözümü vardır. Sıfırdan başlayan gradyan inişi hangisini bulur? Gradyan F⊤(·) biçimindedir, yani F'nin satır uzayında yaşar. θ₀ = 0 satır uzayındadır; bütün adımlar orada kalır. Başka bir interpolasyon θ = θ* + v için Fv = 0, yani v satır uzayına diktir. Pisagor:

‖θ‖² = ‖θ*‖² + ‖v‖² ≥ ‖θ*‖²

Gradyan inişi, açık düzenlileştirme yazmadan en küçük normlu çözümü seçer. Kod bunu doğruladı: GD ile sözde ters çözümü arasındaki fark 10⁻¹⁵, başka bir interpolasyonun normunun karesi 17,011 (‖θ*‖² = 0,593) ve bu değer ‖θ*‖² + ‖v‖²'ye eşit.

Sınır şu: bu bir doğrusal model sonucudur. Derste açıkça yazıldığı gibi, derin ağlar için kanıtlanmış değil, sezgidir. Pratik kural: eğitim hatasının sıfır olması aşırı öğrenme kanıtı değildir. Ölçüt, genelleme açığı ve doğrulama hatasıdır.

### Düzenlileştirme: ağırlık cezası, dropout, label smoothing, erken durdurma

Açığı küçültmenin dört yolu var. Hepsi öğrenmeyi bilerek kısıtlar.

**L2 bir önseldir.** Bayes kuralıyla en büyük sonsal (MAP) tahmini al. Ağırlıklara sıfır ortalamalı Gauss önseli w ~ 𝒩(0, σ_w²) koyarsan kayıp ½Σrᵢ² + (λ/2)‖w‖² olur; burada λ = σ²/σ_w². Güncelleme (1 − ηλ)w − η∇L biçimini alır: ağırlık her adımda küçülür. Laplace önseli aynı yoldan L1'e götürür. Tek boyutta çözüm yumuşak eşiklemedir: w* = sign(a)·max(|a| − λ, 0). Derste a = 0,3 ve λ = 0,5 için ridge 0,2 verir, lasso tam 0. L1 küçük ağırlığı sıfırlar, L2 yalnız küçültür.

**Dropout.** Eğitimde her birim q olasılıkla tutulur, 1/q ile ölçeklenir:

y = (m / q) ⊙ x,  E[y] = x

Ters ölçekleme sayesinde çıkarımda hiçbir şey yapılmaz. Küçük örnek: q = 0,5, x = (2, −1, 4, 0,5), maske (1, 0, 1, 0) için eğitim çıktısı (4, 0, 8, 0), çıkarım çıktısı x'in kendisi. Dersteki sınıf şu:

```python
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
```

Dropout'un bir tuzağı var: ortalama korunur ama varyans korunmaz. Eğitimdeki varyans σ²/q + μ²(1/q − 1), çıkarımdaki σ². q = 0,5 ve μ = σ = 1 için oran 3. Kod 3,001 ölçtü. BatchNorm dropout'tan sonra gelirse hareketli varyansı eğitimdeki büyük değerden öğrenir ve `eval()` kipinde ölçek yanlış olur. Kural: dropout'u BatchNorm'dan önce koyma.

**Label smoothing.** Sert hedefle çapraz entropiyi sıfıra indirmek için logit farkı sonsuza gitmelidir. Hedefi yumuşat: ỹₖ = (1 − ε)yₖ + ε/C. C = 5 ve ε = 0,1 için hedef (0,02; 0,02; 0,92; 0,02; 0,02). Gradyan yine p − ỹ kalır. En iyi logit farkı ln((1 − ε + ε/C)/(ε/C)) sonludur. Bedeli: kayıp artık sıfıra inmez; tabanı hedefin entropisidir. Dersteki örnekte kayıp 0,808039 çıktı. Kayıp sıfıra inmiyorsa model bozuk değildir.

**Erken durdurma.** Gradyan inişi sıfırdan başlar; önce yüksek eğrilikli yönleri öğrenir. İkinci dereceden kayıpta t adımlık iniş, α ≈ 1/(ηt) ile L2'ye benzer. Daha çok adım, daha zayıf düzenlileştirme demektir. Derece 12 polinom deneyinde doğrulama kaybı 22. epoch'ta 0,1356 ile en düşük oldu. Sabır 200 ile 222. epoch'ta dururduk. Eğitime devam edilseydi eğitim kaybı 0,0516'ya inecek, doğrulama kaybı 1,7109'a çıkacaktı. Durunca en iyi epoch'un ağırlıklarını geri yükle.

Pratik sıra: önce modelin ezberlediğini göster. Sonra bir seferde bir araç aç ve gücünü logaritmik ölçekte tara. Eğitim ve doğrulama kaybı ikisi de yüksekse düzenlileştirme fazla olabilir.

### Veri artırma: mixup, CutMix, RandAugment

Dördüncü bir yol var ve modeli değil veriyi değiştirir. Artırılmış hedef:

R_art(f) = (1/N) Σᵢ E_{t∼𝒯}[ℓ(f(t(xᵢ)), yᵢ)]

Model her xᵢ'nin çevresindeki bütün t(xᵢ) için doğru cevabı vermek zorundadır. Bu da bir düzenlileştirmedir. En basit hâlinde bunu kanıtlayabiliriz. Girdiye 𝒩(0, s²I) gürültü ekle, doğrusal modelde kare kayıp kullan. Kalıntı r = y − w⊤x ise artırılmış kayıp (r − w⊤ε)². Beklentide orta terim sıfırlanır; geriye şu kalır:

E[(r − w⊤ε)²] = r² + s²‖w‖²

Girdi gürültüsü, ridge cezasıdır. Kodda gürültüyle eğitilen model ridge çözümüne 0,0013 içinde yaklaştı.

Her artırmanın tek bir sorusu var: etiket dönüşümden sonra hâlâ doğru mu? 180° döndürme 6'yı 9'a çevirir. Yatay çevirme "b"yi "d"ye çevirir. Medikal görüntüde organın tarafı tanıya dahilse çevirme etiketi bozar. Kural: uzman dönüşmüş görüntüye bakıp aynı etiketi verir mi? Vermezse dönüşümü kapat.

mixup iki örneği ve etiketlerini karıştırır:

x̃ = λxᵢ + (1 − λ)xⱼ,  ỹ = λyᵢ + (1 − λ)yⱼ,  λ ∼ Beta(α, α)

Çapraz entropi hedefte doğrusal olduğu için etiketi karıştırmak ile kaybı karıştırmak aynıdır. Logit gradyanı yine p − ỹ. Beta varyansı 1/(4(2α + 1)): α = 0,2 için 0,179, α = 1 için 0,083, α = 4 için 0,028. Küçük α az karışım, büyük α güçlü karışım verir. Elle örnekte λ = 0,7 ile karışık etiket (0,7; 0; 0,3) ve CE 0,8464 çıktı. Karışık hedefin entropisi sıfır olmadığı için kayıp burada da sıfıra inmez; doğruluğu karışımsız doğrulama kümesinde ölç.

mixup pikselleri tek tek karıştırır ve "hayalet" görüntü üretir. CutMix bir dikdörtgeni öbür görüntüden yapıştırır. Kutu kenarları W√(1 − λ) ve H√(1 − λ) olur, çünkü kenarı ölçekleyen kare köktür, alanı değil. Kutu kenardan taşarsa kırpılır; bu yüzden λ, kırpılmış gerçek alandan yeniden hesaplanmalıdır: λ_gerçek = 1 − (x₂ − x₁)(y₂ − y₁)/(HW). Bu küçük bir ayrıntı değildir. 32×32 görüntü ve α = 1 için ortalama λ_gerçek − λ farkı 0,201 ölçüldü. Düzeltmeyi atlarsan etiket ağırlığı ile görünen alan uyuşmaz.

Test anında da kopya kullanılabilir (TTA). T kopyanın hataları ρ ilintiliyse ortalamanın varyansı σ²[ρ + (1 − ρ)/T] olur. ρ = 0,5 ve σ² = 1 iken T = 16 için kuram 0,5312, kodda ölçülen 0,5328 çıktı; sınır ρσ² = 0,5. Maliyet T kat artar.

Artırmayı yalnız eğitim akışına koy ve bölmeden sonra uygula. Önce artırıp sonra bölersen aynı görüntünün kopyaları hem eğitimde hem testte olur: bu da sızıntıdır.

### Kayıp yüzeyi, keskinlik ve grokking

Son soru: aynı eğitim kaybına ulaşan iki çözümden hangisi daha iyi genelleşir? Cevap yüzeyin şekline bağlı olabilir.

Kritik noktada gradyan sıfırdır; kayıp artışı ½δ⊤Hδ = ½Σλᵢcᵢ² olur. H'nin özdeğerleri eğrilikleri verir. Hepsi pozitifse minimum, işaretler karışıksa eyer noktasıdır. f(x, y) = x² + 3xy + y² için Hessian özdeğerleri −1 ve 5 çıktı: eyer. Milyonlarca parametrede H kurulmaz; Hessian-vektör çarpımı ve güç yinelemesiyle yalnız en büyük özdeğer λ_maks bulunur.

Düz minimum neden iyi olabilir? Test yüzeyini eğitim yüzeyinin δ kadar kaymış hâli say. Beklenen açık ½s²·tr(H): iz küçükse açık küçüktür. Derste bu bir sezgi olarak sunuldu, kanıt olarak değil. Ve bir itiraz var: aynı fonksiyonu veren parametreleri yeniden ölçekleyebilirsin. L(a, 1/a) için λ_maks, a = 1, 2, 4'te 2, 4,25 ve 16,0625 çıktı. Fonksiyon aynı, keskinlik yaklaşık sekiz kat farklı. Mutlak keskinlik tek başına genellemenin nedeni olamaz.

SGD gürültüsü de buraya bağlanır. Minimum yakınında L = ½λw² alırsan durağan kayıp E[L] ≈ ησ²/(4B) olur (küçük ηλ için). Gürültü tabanı η/B ile orantılıdır. Kodda λ = 1 için 0,0263, λ = 10 için 0,0501 ölçüldü; kuram 0,0263 ve 0,05.

SAM (sharpness-aware minimization) keskinliği doğrudan cezalandırır: min_θ max_{‖ε‖≤ρ} L(θ + ε). Birinci mertebede en kötü bozulma ε̂ = ρg/‖g‖ olur. Güncelleme, bozulmuş noktadaki gradyanla yapılır, ama orijinal θ'ya uygulanır. Dersin kodu:

```python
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
```

Elle örnek: L(w) = ½(5w₁² + w₂²), w = (1, 2), ρ = 0,5, η = 0,1. SAM yeni w = (0,2679; 1,7814) verir, SGD (0,5; 1,8). SAM keskin yönde daha büyük adım atar.

Küçük bir deneyde (5 tohumun ortalaması) λ_maks tam batch SGD'de 5,8036, batch 8 SGD'de 2,3925, tam batch SAM'de 2,0736, batch 8 SAM'de 1,0498 çıktı. Test doğruluğu 0,9558 ile 0,9595 arasında kaldı: fark küçük, yön tutarlı. Düzlüğün bedeli tam batch'te görünür: eğitim kaybı SGD'de 0,0291, SAM'de 0,0319 çıktı. SAM adım başına iki ileri-geri geçiş demektir, yani yaklaşık 2 kat süre.

Son olgu grokking. Modüler toplama (a + b) mod 97, eğitim oranı %30, iki katmanlı küçük transformer, AdamW, ağırlık sönümü 1, tam batch. Eğitim doğruluğu 100. adımda 1,0 oldu; doğrulama doğruluğu o adımda 0,2831. Doğrulama 5700. adıma kadar 0,28 ile 0,31 arasında kaldı, 7600'de 0,5994, 8200'de 0,9920 oldu, 8600'de 1,0'a çıktı. Aynı kurulumda ağırlık sönümü 0 iken doğrulama 25 000 adımda 0,2954'te kaldı. Genelleme, eğitim kaybı sıfırken gecikmeli geldi ve ağırlık sönümü olmadan hiç gelmedi.

Dürüst not: derste ilk NumPy denemesi (p = 29, MLP) gecikmeli genelleme göstermedi; doğrulama doğruluğu 15 000. adımda yalnız 0,07'ydi. Grokking her kurulumda çıkmaz. Kural: bu rejimde erken durdurma, grokking'i kaçırabilir.

Bu bölümün üç sonucu: genellemeyi ölçmek ayrı bir iştir, onu iyileştiren her yöntem bir kısıttır, ve kısıtların hiçbiri bedelsiz değildir. Peki bu araçları gerçek bir projede doğru sırayla, doğru kipte ve doğru parametre grubunda nasıl kurarız? `eval()` çağırmayı unutmak ya da ağırlık sönümünü sapmaya uygulamak bütün bu kazancı siler. Sıradaki bölüm bunu PyTorch'ta çalışan bir eğitim döngüsü olarak kuruyor.

Bu bölümün tam dersleri: https://rose-omer.github.io/ml-yol-haritasi/asama-3/modul-5.html
