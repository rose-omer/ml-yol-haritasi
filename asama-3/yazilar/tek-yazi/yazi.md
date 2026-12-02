# Derin Öğrenme 3 — Derin öğrenme çekirdeği: nörondan çok GPU'lu eğitime

Derin Öğrenme Türkçe · Aşama 3 · Okuma süresi: yaklaşık 60 dk

`loss.backward()` ve `optimizer.step()` satırlarını her gün yazıyoruz. Bu iki satırın arkasında ne olduğunu çoğumuz kabaca biliyoruz. Bu yazı o kabalığı kaldırmak için yazıldı.

Yazı, Derin Öğrenme Türkçe yol haritasının 3. aşamasını tek seferde anlatır. Aşamada 30 ders var. Burada hepsi tek hikâye olarak, sırayla akıyor:

1. Yapı taşları: nöron, aktivasyon, kayıp ve zincir kuralı.
2. Geri yayılım: otomatik türev motorunu sıfırdan yazmak.
3. Optimizasyon: SGD'den AdamW'ye.
4. Eğitimi kararlı kılmak: ilklendirme, normalizasyon, artık bağlantı, kırpma.
5. Genelleme: aşırı öğrenme, düzenlileştirme, veri artırma, kayıp yüzeyi.
6. PyTorch ve eğitim pratiği: autograd'ın içi, eğitim döngüsü, AMP, torch.compile, DDP.

Her bölüm bir öncekinin açık bıraktığı soruyla başlar ve sonrakinin sorusuyla biter. Her dersten dört şey alıyoruz: ana fikir, türetmenin özü, kodun ölçtüğü bir sayı ve bir pratik kural.

**Kimin için:** Model eğitmiş, PyTorch yazmış, 2-3 yıllık mühendis. Türev, matris çarpımı ve temel olasılık yeter.

**Nasıl okunur:** Baştan sona. Bir yerde takılırsan, bölüm sonundaki bağlantı o modülün tam derslerine gider. Tam derste her türetme adım adım, elle örnek, çalışan kod, sık hatalar ve sınav var.

**Sayılar nereden:** Yazıdaki her ölçüm, derslerin kodunun bu makinede verdiği çıktıdır (NumPy ve PyTorch; GPU olarak RTX 5070 Ti). Süre ölçümleri makineye özgüdür; oranlar ve kayıp değerleri tekrarlanabilir (tohum sabit).

**Kod:** Her dersin tam kodu ve çıktısı ders sayfasında durur: https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html. Depo: https://github.com/rose-omer/ml-yol-haritasi.

Gösterim: vektörler kalın değil, düz harf (x, b). Matrisler büyük harf (W). Öğrenme oranı η, parametreler θ, kayıp L, örnek sayısı N, sınıf sayısı C. Doğal logaritma ln. Ondalık ayracı virgül.

## 1. Yapı taşları: nöron, aktivasyon, kayıp, zincir kuralı

Bir sinir ağı dört parçadan kurulur. Bir hesap birimi var: nöron. Onu doğrusal olmayan yapan bir adım var: aktivasyon. Ağın ne kadar yanlış olduğunu söyleyen bir sayı var: kayıp. Bu sayıyı ağırlıklara bağlayan bir kural var: zincir kuralı. Dört parçayı sırayla kuruyoruz. Bölüm, bir soruyla bitecek. O soru sonraki bölümü açacak.

### Nöron ve doğrusal katman

Derin öğrenmede bütün sayılar tensörlerde (tensor) yaşar. Tensör, çok eksenli bir sayı dizisidir. Dört kavramı ayır: eksen sayısı (`ndim`), şekil (shape), eleman sayısı (size) ve bir eksenin uzunluğu. "Boyut" sözcüğü bazen birini bazen ötekini anlatır. Ondan kaçın.

Nöron (neuron) girdilerin ağırlıklı toplamını alır ve bir sapma (bias) ekler:

y = Σᵢ wᵢxᵢ + b = wᵀx + b

w = (1, 0, −1), x = (1, 2, 3), b = 0,5 için y = 1·1 + 0·2 + (−1)·3 + 0,5 = −1,5. Kod da aynı sayıyı verir: `tek nöron y = -1.5`.

Bir katman, Dₒᵤₜ nöronu yan yana koyar. Ağırlık vektörleri W matrisinin satırları olur. Kodda N örneği birden işleriz. Her örnek X'in bir satırıdır. Katman şunu hesaplar:

Y = XWᵀ + b

Şekiller: (N, Dᵢₙ) @ (Dᵢₙ, Dₒᵤₜ) + (Dₒᵤₜ,) = (N, Dₒᵤₜ). Örnekler birbirini etkilemez. N, parametre sayısına girmez. Parametre sayısı Dₒᵤₜ(Dᵢₙ + 1)'dir.

Sayılar bunu somutlaştırır. 784 → 128 → 10 ağı 101 770 parametre taşır. 3×224×224 görüntüyü düzleştirip 1000 çıkışa bağlarsan tek katman 150 529 000 parametre olur. Bu, float32'de yaklaşık 602 MB eder.

Şekil hataları çoğu zaman hata mesajı vermez. En sinsisi broadcast'tir. `tahmin` şekli `(5,1)`, `hedef` şekli `(5,)` ise `tahmin - hedef` hata vermez. Sonuç `(5,5)` çıkar. Kayıp, N² terimin ortalaması olur ve eğitim öğrenmez. Kod bunu açıkça yazar: `(5,1)-(5,)  -> (5, 5)`. Kural: kayıptan önce iki tarafın şeklini eşitle ve bir `assert` koy.

Şimdi katmanları üst üste koyalım. İki katman şu işi yapar: y = W₂(W₁x + b₁) + b₂. Parantezi açarsan y = (W₂W₁)x + (W₂b₁ + b₂) çıkar. Bu tek bir doğrusal katmandır. Kod bunu sayıyla doğrular: `iki katman = tek katman mı? True`. Üstelik 5 → 4 → 3 biçimindeki iki katman 39 parametre taşır; eşdeğer tek katman (5 → 3) 18. Derinlik, aralarına bir şey girmeden hiçbir şey kazandırmaz.

Doğrusal modelin sınırı XOR'da görünür. XOR, iki girdi farklıysa 1, aynıysa 0 verir. Dört noktayı doğru sınıflayan bir doğru yoktur. Kod 4913 doğrusal aday dener. En iyisi 3/4 doğru yapar. Bu bir ispat değildir, çünkü ızgara sonludur. İspat, ders metnindeki çelişki argümanıdır. Kod yalnız onu doğrular.

Çıkış yolu, katmanlar arasına max(0, z) koymaktır. Gizli katman h₁ = max(0, x₁ + x₂) ve h₂ = max(0, x₁ + x₂ − 1) olsun. Çıkış y = h₁ − 2h₂. Dört girdi için ağ `[0. 1. 1. 0.]` verir. Hedef `[0 1 1 0]`. Dördü de doğru. Gizli katman (0, 1) ve (1, 0) noktalarını aynı noktaya, (1, 0)'a taşıdı. Yeni uzayda bir doğru sınıfları ayırır.

Bu adımın adı aktivasyon.

### Aktivasyon fonksiyonları

Her nöron önce z = wᵀx + b hesaplar. Sonra y = φ(z) uygular. φ eleman bazlı çalışır; şekil değişmez. Altı aday var. İki aile:

- S biçimli: sigmoid σ(z) = 1/(1 + e⁻ᶻ) ve tanh.
- ReLU ailesi: ReLU, Leaky ReLU, GELU ve SiLU.

Her aktivasyon için üç soru sor. Çıkış aralığı ne? Türev uçlarda sıfıra gider mi? Çıkış sıfır merkezli mi? Türev önemlidir, çünkü geri geçişte gradyan bu türevle çarpılır. Türev sıfırsa gradyan o nörondan geçemez.

Sigmoid için türev σ′ = σ(1 − σ) çıkar. Bu, en çok 0,25'tir. Uçlarda üstel olarak düşer: σ′(5) = 0,0066 ve σ′(10) = 4,5×10⁻⁵. Bu doygunluktur (saturation). Katman katman çarpılınca etkisi büyür. Her katmanda en iyi durumu (0,25) alsak ve ağırlık çarpanlarını yok saysak bile 10 katmanda gradyan en çok 0,25¹⁰ ≈ 9,5×10⁻⁷ ile çarpılır. Buna kaybolan gradyan denir.

tanh, ölçeklenmiş sigmoiddir: tanh(z) = 2σ(2z) − 1. Türevi 1 − tanh²(z)'dir ve z = 0'da 1'dir. Kod bu eşitliği doğrular (`True`). Sıfır merkezlilik de önemlidir. Önceki katmanın çıkışları hep pozitifse, bir nöronun bütün ağırlık gradyanları aynı işareti taşır. Güncelleme yalnız "hepsi artsın" ya da "hepsi azalsın" yönüne gider; yol zikzak çizer. Kodun çıkış ortalamaları: sigmoid +0,501, tanh +0,001, ReLU +0,548. ReLU de negatif çıkış vermez. Ama türevi doymaz ve ucuzdur.

ReLU(z) = max(0, z) pozitifte 1, negatifte 0 türev verir. Bunun bir bedeli var: ölü nöron. Bir nöronda bütün örnekler için z < 0 ise çıkış ve türev hep 0'dır. Ağırlık hiç güncellenmez. Kodda b = −10 ve girdiler [0, 1] aralığındayken `z>0 olan örnek sayısı: 0 / 1000` çıktı. ReLU türevinin toplamı 0'dı; w ve b için gradyan sıfırdı. Leaky ReLU negatif tarafa küçük bir eğim α = 0,01 verir. Türevin en küçük değeri 0,01 olur; gradyan sıfırlanmaz.

GELU ve SiLU pürüzsüzdür. GELU(z) = zΦ(z); Φ standart normal dağılımın birikimli dağılım fonksiyonudur. SiLU(z) = zσ(z). İkisi de monoton değildir. GELU, z = −0,752'de −0,1700'e iner. SiLU, z = −1,278'de −0,2785'e iner. Sonra ikisi de sıfıra döner. Türevleri GELU′ = Φ + zϕ ve SiLU′ = σ(1 + z(1 − σ)) olur. Kod analitik türevleri merkezi farkla denetler. Altı fonksiyonda da en büyük fark 10⁻¹⁰'un altındadır (en kötüsü SiLU: 9,81×10⁻¹¹).

Doğrusal olmayan bir adım ne kazandırır? Tek girdili bir ReLU, bir dirsek çizer. Üç dirsek toplanınca bir üçgen çıkar:

ReLU(x) − 2·ReLU(x − 1) + ReLU(x − 2)

Bu ifade [0, 2] üzerinde tepesi 1 olan bir üçgendir. Üçgenleri kaydırıp ölçekleyip toplarsan parçalı doğrusal bir eğri kurarsın. Kod, sin x'i n ReLU ile yaklaşıklar. En büyük hata: 2 ReLU için 1,0000, 4 için 0,2105, 8 için 0,0704, 16 için 0,0188, 32 için 0,0048. Nöron çoğaldıkça hata düşer. Bu, evrensel yaklaşım teoreminin sezgisidir. Teorem yalnız "böyle bir ağ vardır" der. Kaç nöron gerektiğini ve eğitimle bulunup bulunamayacağını söylemez.

Pratik kural: şüphen varsa mimarinin orijinal makalesindeki aktivasyonu kullan. ReLU'da ölü nöron görürsen Leaky ReLU'ya, GELU'ya ya da SiLU'ya geç.

Ağ artık eğrileri kurabiliyor. Eğrinin doğru olup olmadığını bir sayı söylemeli.

### Kayıp fonksiyonları

Neden doğruluğu (accuracy) kayıp olarak kullanmayız? Doğruluk sayma işlemidir. Ağırlığı biraz oynatırsan sonuç ya aynı kalır ya sıçrar. Türevi ya sıfırdır ya tanımsızdır. Kayıp türevlenebilir olmalı. Ama herhangi bir pürüzsüz ölçü de yetmez. Doğru kayıp, problemin olasılık modelinden çıkar.

Kural şu: modelin veriye verdiği olasılığı büyüt (en büyük olabilirlik, maximum likelihood). Örnekler bağımsızsa olabilirlik, olasılıkların çarpımıdır. Çarpımın logaritmasını alıp işareti çevirirsen toplam elde edersin. Buna negatif log-olabilirlik (NLL) denir. Bu kuraldan üç tanıdık kayıp doğar.

Birincisi MSE. Gürültü sabit varyanslı Gauss ise NLL, hataların karesi toplamına iner. MSE, bu varsayımın kaybıdır. Varyansı da bilinmeyen sayarsak en büyük olabilirlik tahmini MSE'nin kendisi çıkar. Kod bunu ölçer: `sigma^2 için ML tahmini (= MSE): 0.0894`.

İkincisi ikili çapraz entropi. Bernoulli dağılımından çıkar. Logit z = 0 ve y = 1 için kayıp ln 2'dir: `0.6931`.

Üçüncüsü çok sınıflı çapraz entropi. Ağ ham skorlar (logit) üretir. Softmax bunları olasılığa çevirir:

pₖ = exp(zₖ) / Σⱼ exp(zⱼ)

Kayıp, doğru sınıfa verilen olasılığın −ln'idir. Logitler (2; 1; 0,1) ise softmax `[0.659  0.2424 0.0986]` verir. Doğru sınıf 0 ise kayıp 0,417 olur. Doğru sınıf 2 ise 2,317. Bütün logitlere aynı sayıyı eklersen softmax değişmez; kod `+100` kaydırmasını denetler (`True`). Bu özellik bir sonraki hileye kapı açar.

Üç kaybın arkasında tek bir fikir var. Veri dağılımı P, model dağılımı Q olsun. Çapraz entropi H(P, Q) = H(P) + KL(P‖Q). H(P) modele bağlı değildir. Çapraz entropiyi küçültmek, KL'yi küçültmektir. Kod, P = (0,7; 0,2; 0,1) ve Q = (0,5; 0,3; 0,2) için bunu gösterir: H(P) = 0,8018, H(P, Q) = 0,8869, KL(P‖Q) = 0,0851. Toplam tutar: 0,8018 + 0,0851 = 0,8869. KL simetrik değildir: KL(Q‖P) = 0,0920.

Bu, bir sağlama testi de verir. Etiketler tek-sıcaksa ve logitler sıfıra yakınsa pₖ = 1/C olur. Kayıp ln C'dir. 10 sınıflı rastgele bir ağın ilk kaybı yaklaşık ln 10 ≈ 2,303 çıkmalıdır.

Matematik doğru olsa da kod yanlış olabilir. Float32'nin en büyük sayısı yaklaşık 3,4×10³⁸'dir. Kod bunu gösterir: `exp(88)=1.652e+38  exp(89)=inf`. Naif softmax `[0. nan nan]` verir. Çare, log-sum-exp hilesidir. En büyük logiti çıkar, sonra hesapla. Dersteki kod şudur:

```python
def logsumexp(z, eksen=-1):
    m = np.max(z, axis=eksen, keepdims=True)          # en büyük logit
    return (m + np.log(np.sum(np.exp(z - m), axis=eksen, keepdims=True))).squeeze(eksen)

def log_softmax(z):
    # log p_i = z_i - LSE(z); softmax'ı ayrıca hesaplamadan
    return z - logsumexp(z)[..., None]
```

Logitler (0, 200, 100) iken kaydırılmış softmax'ın logu `[-inf, 0, -99.98309]` olur. Gerçek değerler −200, 0 ve −100'dür. İlk sınıf −∞ gider, üçüncü sınıfta duyarlılık kaybolur (−99,98). `log_softmax` doğrusunu verir: `[-200, 0, -100]`. Logitler (1000, 0) ve doğru sınıf 1 iken kayıp 1000,0 çıkar. Sonlu ve doğru.

Kural: çapraz entropiyi daima ham logitlerle, log-softmax üzerinden hesapla. PyTorch'ta `F.cross_entropy` ham logit ister; içinde log-softmax uygular.

Elimizde ağ var, kayıp var. Şimdi kaybın her parametreye göre türevi gerekiyor.

### Türev, zincir kuralı ve hesap grafı

Parametre sayısı milyonlarca olabilir. Üç yol var.

- Elle türet. 100 katmanlı ağda hata kaçınılmaz; her mimari değişikliği yeniden yazım ister.
- Sayısal türev. Her parametreyi oynat, kaybın değişimine bak. Merkezi farkla 2n ileri geçiş gerekir. n = 10⁶ ise bir adım için iki milyon ileri geçiş.
- Otomatik türev. Hesabı bir graf olarak kaydet; zincir kuralını makineye uygulat.

Temel şu: türev, yerel eğimdir. f(x) = x² için ((x + h)² − x²)/h = 2x + h; limitte 2x. Çok değişkenli f için gradyan, bütün kısmi türevlerin vektörüdür. f = x² + 3y² için ∇f(1, 1) = (2, 6). Gradyan en dik artış yönünü gösterir. Kod bunu ölçer: gradyanın yönü 71,57 derecedir. En çok artış veren açı 72 derecedir; artış hızı 6,3244, |∇f| = 6,3246.

Zincir kuralı: y = f(g(x)) ise dy/dx = dy/du · du/dx. Bir hesabı adımlara böl. Her adımın yerel türevini bil. Yerel türevleri çarp. İfadeyi böyle bölünce hesap grafı (computational graph) çıkar.

Dersin örneği: L = (wx + b − y)², x = 2, y = 5, w = 3, b = 1. Ara düğümler: p = wx, z = p + b, e = z − y, L = e². Dersin kodu hem ileri hem geri geçişi yazar:

```python
p = w * x          # p = w*x
z = p + b          # z = p + b
e = z - y          # e = z - y  (hata)
L = e ** 2         # L = e^2

dL = 1.0                 # dL/dL
de = dL * 2 * e          # L = e^2        -> yerel türev 2e
dz = de * 1.0            # e = z - y      -> d e/d z = 1
dy = de * (-1.0)         #                -> d e/d y = -1
dp = dz * 1.0            # z = p + b      -> d z/d p = 1
db = dz * 1.0            #                -> d z/d b = 1
dw = dp * x              # p = w*x        -> d p/d w = x
dx = dp * w              #                -> d p/d x = w
```

Çıktı şöyledir: `ileri:  p=6  z=7  e=2  L=4`. Geri geçişte `dL/de=4 dL/dz=4 dL/dy=-4 dL/dp=4` ve `dL/dw=8 dL/db=4 dL/dx=12`. Sayısal denetim (merkezi fark) aynı değerleri verir: `8.000000`, `4.000000`, `12.000000`.

Her düğüm burada bir kez kullanıldı. Bir düğüm birden çok yerde kullanılırsa kural değişir: gelen gradyanlar toplanır. z = x·x ve x = 3 olsun. İki yol vardır ve her biri 3 katar. Sonuç 3 + 3 = 6 = 2x. Kod bunu `iki yol: 3 + 3` diye yazar. Bu kuralı unutursan gradyan yarım çıkar.

İki mod var. İleri modda bir geçiş, Jacobian'ın bir sütununu verir. Geri modda bir geçiş bir satırını verir. Sinir ağında çıktı tek sayıdır: kayıp. Girdi sayısı ise parametre sayısıdır. Kod bunu açıkça yazar: n = 1 000 000 girdi, m = 1 çıktı için ileri mod 1 000 000 geçiş ister; geri mod 1 geçiş yeter. Derin öğrenme bu yüzden geri modu kullanır. Adı geri yayılımdır (backpropagation). Bedeli bellektir: geri geçiş, ileri geçişin ara değerlerine ihtiyaç duyar.

Sayısal türevi eğitimde kullanmayız. Ama doğrulamada her zaman kullanırız. Adım büyüklüğü h iki hatanın dengesidir. Büyük h'de kesme hatası baskındır. Küçük h'de yuvarlama hatası baskındır. Kodun ölçümü (sin x, x = 1, float64): merkezi farkta en iyi h = 10⁻⁵ ve hata 1,11×10⁻¹¹. İleri farkta en iyi h = 10⁻⁸ ve hata 2,97×10⁻⁹. h = 10⁻¹⁵ olunca ileri farkın hatası 1,481×10⁻² olur. Kural: gradyan denetimini float64'te, merkezi farkla, h ≈ 10⁻⁵ ile yap.

Dört parça tamam. Nöron hesaplar, aktivasyon büker, kayıp ölçer, zincir kuralı türev verir. Ama biz L = (wx + b − y)² için geri geçişi elle yazdık. Dört düğüm için yeterli. Milyonlarca düğümlü bir ağda bu satırları kim yazacak? Hesabı kaydeden, her düğüme gradyanını biriktiren ve ters sırada yürüyen bir yapıyı sıfırdan nasıl kurarız?

Bu bölümün tam dersleri: https://rose-omer.github.io/ml-yol-haritasi/asama-3/modul-1.html

## 2. Geri yayılım: autograd'ı sıfırdan yazmak

Bölüm 1'de zincir kuralını ve hesap grafını kurduk. Kural elimizde. Şimdi soru şu: bu kuralı çalışan bir sisteme nasıl çeviririz? Dört adımda cevaplıyoruz. Önce tek sayılarla çalışan bir otomatik türev motoru yazıyoruz. Sonra aynı geri geçişi matrislere taşıyoruz. Sonra sınıflandırma kaybının gradyanını sadeleştiriyoruz. En sonda her şeyi bir MLP'de birleştirip eğitiyoruz.

### Otomatik türev motoru: 100 satırda hesap grafı

Fikir basit. Her sayıyı bir `Value` nesnesine sar. Nesne üç şey taşır: değeri (`data`), gradyanı (`grad`) ve kendisini üreten girdi düğümleri (`_prev`). İki `Value`'yu toplayınca ya da çarpınca yeni bir `Value` döner. Bu yeni nesne, "gradyan gelirse girdilerime şöyle dağıtırım" bilgisini bir kapanış (closure) olarak saklar.

Neden kapanış? Gradyan ileri geçişte bilinmez; ancak geri geçişte gelir. Ama yerel türev için gereken değerler ileri geçişte vardır. Kapanış bu değerleri cebinde taşır. Her işlem kendi kapanışını bir kez yazar; motor işlemden habersizdir.

İşte çarpma ve motorun `backward()` metodu:

```python
    def __mul__(self, diger):
        diger = diger if isinstance(diger, Value) else Value(diger)
        cikis = Value(self.data * diger.data, (self, diger), "*")
        def _backward():
            self.grad += diger.data * cikis.grad
            diger.grad += self.data * cikis.grad
        cikis._backward = _backward
        return cikis

    def backward(self):
        sira = self._topo()
        self.grad = 1.0               # dL/dL = 1
        for v in reversed(sira):      # çıktıdan girdiye
            v._backward()
```

Motorun üç kuralı var. Her biri bir hatayı önler.

**Kural 1: gradyan `+=` ile birikir.** Bir düğüm birden çok yerde kullanılabilir. Çok değişkenli zincir kuralı her yolun katkısını toplar: ā = Σⱼ c̄ⱼ ∂cⱼ/∂a. Örnek: L = (ab + a)², a = 2, b = −3. Burada a iki yoldan kullanılıyor. Toplama düğümü a'ya −8 katar. Çarpma düğümü (−3)·(−8) = +24 katar. Toplam: ā = −8 + 24 = 16. Elle denetim: ∂L/∂a = 2a(b + 1)² = 16. Kodda `+=` yerine `=` yazarsak son katkı kalır ve çıktı `24.0` olur. Doğrusu 16.

**Kural 2: geri geçiş topolojik sıranın tersini izler.** Bir düğümün gradyanı, onu kullanan bütün düğümler işlendikten sonra tamamdır. Derinlik öncelikli arama (DFS) önce girdileri, sonra düğümün kendisini listeye ekler. Listeyi tersten gezince her düğüm, kullananlarından sonra gelir. Sırayı bozarsak ne olur? a = x·y, c = a·b, d = a + c grafında x = 2, y = 3, b = 4 alalım. Doğru sırayla `dx=15 dy=10` çıkar. Yanlış sırayla `dx=3 dy=2`. c'nin a'ya sonradan eklediği katkı kimseye ulaşmaz.

**Kural 3: her adımdan önce gradyanı sıfırla.** İkinci bir `backward()` öncekilerin üstüne ekler. Aynı grafta `zero_grad` olmadan ikinci geri geçişten sonra `dL/da = 72.0` çıktı. `zero_grad` sonrası yine `16.0`. Beklenen 16 + 16 = 32 değil: ara düğümlerin eski gradyanları da kalmıştı.

Motoru nasıl doğrularız? Merkezi farkla: (f(x + h) − f(x − h))/2h, h = 10⁻⁵. Karşılaştırma ölçüsü göreli farktır. Ders çıktısında tanh, ReLU, exp, log, üs ve bölme içeren tek bir ifadede otomatik ve sayısal gradyan aynı çıktı. En büyük göreli fark `1.1e-10`. Son sınav: y = tanh(w₁x₁ + w₂x₂ + b) ile tek nöron eğitimi. Kayıp adım 0'da 0,7520, adım 30'da 0,0110. Doğruluk 0,83'ten 1,00'a çıkıyor.

Bölme için yeni türev yazmaya gerek yok: a/b = a·b⁻¹ ve üs işleminin türevi hazır. 6/2 için ∂/∂a = 0,5 ve ∂/∂b = −1,5; elle hesap (1/b ve −a/b²) aynı. Eksi ve çıkarma da çarpma ile toplamadan kurulur. Küçük bir ikinci sınav: L = ln(eᵃ + ReLU(b)), a = 0,5, b = 2. Çıktı: `dL/da=0.451863 dL/db=0.274069`. Kapalı formül eᵃ/(eᵃ + b) ile birebir.

Pratik kural: kendi türev kodunu her zaman sayısal gradyanla karşılaştır. Göreli fark 10⁻⁶ altında olmalı.

### Matris biçiminde geri yayılım: Jacobian kurmadan

Skaler motor doğru ama yavaş. 64 örnek ve 1024 × 1024 doğrusal katman için yaklaşık 67 milyon çarpma yapılır. Skaler motor her biri için bir Python nesnesi kurar. Çözüm: geri geçişi de matris çarpımı olarak yazmak.

Vektör girdili, vektör çıktılı bir f için y = f(x) olsun. Jacobian J, m × n şekilli bir matristir:

Jᵢⱼ = ∂yᵢ/∂xⱼ

Ağın sonunda skaler bir kayıp L var. Yukarıdan gelen gradyan v = ∂L/∂y olsun. Zincir kuralı her çıktı üzerinden toplar:

∂L/∂xⱼ = Σᵢ vᵢ Jᵢⱼ, yani ∂L/∂x = Jᵀv

Buna vektör-Jacobian çarpımı (VJP) denir. Geri geçişte bir katmanın işi yalnız Jᵀv hesaplamaktır. J'nin kendisi gerekmez.

Neden kurmayız? Bellek yüzünden. Ders çıktısında N = 64, Dᵢₙ = Dₒᵤₜ = 1024 için Jacobian 4 294 967 296 eleman, yani 16,0 GiB. Ağırlık matrisi W yalnız 4,0 MiB. N = 256 ve Dᵢₙ = Dₒᵤₜ = 4096 için Jacobian 4096,0 GiB; W 64,0 MiB.

Doğrusal katman Y = XWᵀ + b için indislerle türetme yapılır. Her adımda Kronecker deltası bir toplamı çökertir. Sonuç, G = ∂L/∂Y olmak üzere:

∂L/∂W = GᵀX  ·  ∂L/∂b = Σₙ Gₙ,:  ·  ∂L/∂X = GW

Şekiller kendi değişkenleriyle aynıdır: (Dₒᵤₜ, Dᵢₙ), (Dₒᵤₜ,), (N, Dᵢₙ). Sapma gradyanı toplamdır, çünkü ileri geçişte b her satıra kopyalanmıştı. Genel kural: ileri geçişte kopyalama varsa geri geçişte toplama vardır.

Küçük bir sayı örneği, X = [[1; 2]; [3; 4]], W = [[1; 0]; [−1; 2]], b = (0,5; −3,5), ardından ReLU ve L = ½ Σ (A − T)² kaybı, T hep 1. İleri geçiş Z = [[1,5; −0,5]; [3,5; 1,5]] verir. ReLU sonrası A = [[1,5; 0]; [3,5; 1,5]] ve L = 3,875. Geri geçişte dW = [[8; 11]; [1,5; 2]], db = [3; 0,5], dX = [[0,5; 0]; [2; 1]]. Sayısal gradyanla göreli hata 10⁻¹¹ mertebesinde: dW için `2.97e-11`.

Bir uyarı. Şekil eşleme (hangi iki matrisin hangi şekli verdiğine bakmak) yararlı bir denetimdir, ispat değildir. N = Dᵢₙ olduğunda yanlış formül de şekil denetiminden geçer. Sayısal gradyan bu yüzden şart.

Elle denetim de mümkün. W₀₀'ı 1'den 1 + h'ye çıkaralım. Bu, Z₀₀'ı 1·h, Z₁₀'ı 3·h artırır; ikisi de ReLU'dan geçer. Kayıp değişimi 0,5h + 2,5·3h = 8h. Türev 8; formülün verdiği dW₀₀ ile aynı. Çok katmanlı ağda aynı sınav tutar: iki doğrusal katmanda dört tensörün göreli hatası `1.75e-10`, `6.99e-11`, `1.43e-10`, `1.23e-10`.

Bir maliyet notu: geri geçişte iki matris çarpımı var (GᵀX ve GW). Her biri ileri geçiş kadar iş yapar. Geri geçiş, ileri geçişin yaklaşık iki katıdır. Bu yüzden ileri geçişte her katmanın girdisini saklarsın; GᵀX için X gerekir.

### Softmax ve çapraz entropi: p − y

Her sınıflandırma ağının geri geçişi aynı yerden başlar: logit'lere göre kaybın gradyanı. Softmax ve çapraz entropiyi ayrı ayrı türetirsek kalabalık bir Jacobian çıkar.

Softmax Jacobian'ı: ∂pᵢ/∂zⱼ = pᵢ(δᵢⱼ − pⱼ). Matris olarak J = diag(p) − ppᵀ. Satır toplamı sıfırdır: J·1 = 0 (1: birler vektörü). Yani bütün logit'ler birlikte artarsa p değişmez.

Kayıp L = −Σᵢ yᵢ ln pᵢ ve ∂L/∂pᵢ = −yᵢ/pᵢ. Zincir kuralıyla toplamı iki parçaya böl, i = j ve i ≠ j:

−yⱼ(1 − pⱼ) + pⱼ(1 − yⱼ) = pⱼ − yⱼ

Terimler birbirini götürür. 1/pᵢ bölmeleri pᵢ çarpanıyla sadeleşir. Sonuç:

∂L/∂z = p − y

Tahmin eksi hedef. Batch ortalamasında G = (P − Y)/N. 1/N yalnız burada, bir kez uygulanır; katmanların içinde N'e bölmezsin.

Sayılarla: z = (2; 1; 0,1) ve doğru sınıf ilk sınıf olsun, yani y = (1; 0; 0). p = (0,659001; 0,242433; 0,098566), kayıp 0,417030. Gradyan p − y = (−0,340999; 0,242433; 0,098566). Jacobian yolu aynı sonucu verir ve sayısal gradyanla uyuşur. Doğru sınıfın gradyanı negatif: o logit'i artırmak kaybı azaltır.

Bu sadelik iki kazanç getirir.

**Sayısal kararlılık.** Saf yolda bir pᵢ sıfıra düşerse ∂L/∂p = −y/0 = −∞ ve Jacobian elemanı 0 olur. Çarpım `NaN` verir. Ders çıktısında saf yol `dL/dz = [nan nan]` yazdı. p − y yolu `[-1.  1.]` verdi. Bölme yok; gradyan sonlu kalır.

**Öğrenme sinyali.** Logit z = −10 ve doğru etiket 1 olsun. Çapraz entropi gradyanı −0,999955. Sigmoid + MSE (L = ½(p − y)²) gradyanı −4,539×10⁻⁵. MSE'de sigmoid türevi p(1 − p) gradyanı öldürür. Çapraz entropide bu çarpan sadeleşir. Model en yanlış olduğu yerde en çok öğrenir.

Aynı biçim ikili çapraz entropide de çıkar: ∂L/∂z = σ(z) − y.

Etiket yumuşatma da aynı çerçevede kalır. Hedef ỹ = (1 − ε)y + ε/C olsun. Toplamı hâlâ 1 olduğundan türetme aynen geçer ve gradyan p − ỹ = (p − y) + ε(y − 1/C) olur. Sert hedefte doğru sınıfın gradyanı yalnız sonsuzda sıfırlanır; ağ logit'leri şişirir. Yumuşak hedefte gradyan, doğru sınıf p_c = 1 − ε + ε/C olduğunda sıfırdır. C = 10 ve ε = 0,1 için logit farkı 4,5109'da durur. Yukarıdaki z = (2; 1; 0,1) örneğinde C = 3 ve ε = 0,1 alırsak yumuşak hedef (0,933333; 0,033333; 0,033333) ve gradyan p − ỹ = (−0,274332; 0,209100; 0,065233) olur. Bu bir düzenlileştirmedir; ayrıntısı bölüm 5'te.

Pratik kural: kaybı `log_softmax` biçiminde hesapla. Kendi softmax'ını yazıp log'unu alma.

### MLP'yi sıfırdan eğitmek

Parçaları birleştirelim. Ağ: 2 → 16 → 16 → 2, ReLU'lu iki gizli katman, softmax + çapraz entropi kaybı. Parametre sayısı: 2·16 + 16 = 48, 16·16 + 16 = 272, 16·2 + 2 = 34; toplam 354. Veri iki ay biçiminde: 300 eğitim, 200 doğrulama örneği. Eğitim tam batch ile yapılır: her adımda 300 örneğin hepsi girer. Öğrenme oranı η = 0,5.

Eğitim döngüsü dört adımdır: ileri geçiş, kayıp, geri geçiş, güncelleme. Güncelleme kuralı:

θ ← θ − η ∂L/∂θ

Geri geçiş her katmanda aynı dört satırdır: dW = GᵀA, db = Σₙ G, dA = GW, ardından aktivasyon türeviyle çarpım. Kod:

```python
    G3 = np.exp(log_softmax(logit))     # p
    G3[np.arange(N), y] -= 1.0          # p - y (one-hot çıkarma)
    G3 /= N                             # 1/N: ortalama kayıp (Ders 7)             (N,2)
    g = {}
    g["W3"] = G3.T @ A2                 # (2,N) @ (N,16)  -> (2,16)
    g["b3"] = G3.sum(axis=0)            #                    (2,)
    dA2 = G3 @ P["W3"]                  # (N,2) @ (2,16)  -> (N,16)
    dZ2 = dA2 * (Z2 > 0)                # ReLU geri geçişi: maske                  (N,16)
```

İki sıra kuralı var. Önce bütün gradyanlar hesaplanır, sonra güncelleme yapılır. W₃'ü hemen güncellersen dA₂ = G₃W₃ yeni ağırlıkla hesaplanır ve önceki katmanlara yanlış gradyan gider. İkinci kural: ReLU'da gradyan maske ile çarpılır; Z ≤ 0 olan birime gradyan gitmez.

Elle örnek için küçük bir ağ: 2 girdi, 2 gizli birim, 2 logit, x = (1, 2), doğru sınıf 0, η = 0,5. İleri geçişte Z₁ = (−1, 2), A₁ = (0, 2), Z₂ = (1, 2). Olasılık p = (0,268941; 0,731059), kayıp 1,313262. Geri geçişte G₂ = (−0,731059; 0,731059). Gizli katmanın birinci birimi kapalı: dZ₁ = (0; 0,365529). Güncellemeden sonra yeni p₀ = 0,832053 ve kayıp 0,183859. Tek adımda 1,313'ten 0,184'e düştü. (η = 0,5 bu küçük örnek için büyük bir adımdır.)

Gradyan denetimi bu kodun can damarı. 354 parametre için 708 ileri geçiş ister; eğitim sırasında çalıştırılmaz. Kurallar: float64 kullan, her parametre tensörünü ayrı denetle, rastgele işlemleri kapat, kodu her değiştirdiğinde yeniden çalıştır. Göreli hata:

hata = ‖a − s‖ / (‖a‖ + ‖s‖ + ε), ε = 10⁻¹²

Ders çıktısında altı tensörün hatası: W1 `3.3e-08`, b1 `3.3e-08`, W2 `2.0e-08`, b2 `3.6e-08`, W3 `7.6e-11`, b3 `2.1e-10`. Hepsi 10⁻⁶ eşiğinin altında.

Şimdi eğitimi izleyelim. Başlangıç kaybı 0,6895; ln 2 = 0,6931'e yakın. İki sınıfta beklenen budur. Başka bir değer ilklendirmede ya da kayıpta hata demektir. Sonra eğri:

- Epoch 50: eğitim kaybı 0,1834, doğrulama kaybı 0,2159.
- Epoch 200: eğitim kaybı 0,0614, doğrulama kaybı 0,1058. Doğrulama doğruluğu 0,965.
- Epoch 600: eğitim kaybı 0,0499, doğrulama kaybı 0,1257. Doğrulama doğruluğu hâlâ 0,965.

Eğitim kaybı düşmeye devam eder. Doğrulama kaybı epoch 200'den sonra yükselir. Aşırı öğrenme başlamıştır. Doğruluk ise neredeyse sabit kalır: ağ yanlış örneklerde fazla emin olur, ama sıralama bozulmaz. Yalnız doğruluğa bakarsan bunu kaçırırsın. Pratik kural: kaybı ve doğruluğu birlikte izle.

Bu dört ders aynı şeyi söyler: geri yayılım sihir değildir. Her işlemin yerel türevi vardır, bunlar zincirlenir ve sonuç sayısal gradyanla doğrulanır. `loss.backward()` yazdığında PyTorch'ta olan şey, yukarıdaki satırlardır.

Elimizde doğru gradyan var ve eğitim döngüsü çalışıyor. Ama eğitimde iki şeyi elle seçtik: η = 0,5 ve batch boyutu (hep 300'ün tamamı). Küçük örnekte kayıp bir adımda düştü, ama bu adımın "büyük" olduğunu söylemiştik. Gerçek eğitimde η'yı nasıl seçeriz? Büyük seçersek ne olur, küçük seçersek ne olur? Gradyanın yönü doğruysa adımı daha akıllı atmanın yolu var mı? Sıradaki bölümün konusu bu: gradyan inişinden AdamW'ye optimizasyon.

Bu bölümün tam dersleri: https://rose-omer.github.io/ml-yol-haritasi/asama-3/modul-2.html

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

## 4. Eğitimi kararlı kılmak

Bölüm 3'te adımın boyunu ve zamanını ayarladık. Öğrenme oranı çizelgesi ve warmup, adımı doğru anda küçültür ya da büyütür. Ama gradyanın kendisi bozuksa, doğru ayarlanmış adım da işe yaramaz.

Derin ağda gradyan, uzun bir zincirin ucundan gelir. Zincir uzadıkça sinyal ya söner ya patlar. Bu bölüm önce sorunu ölçer. Sonra beş araçla çözer: ilklendirme, BatchNorm, LayerNorm ailesi, artık bağlantı ve gradyan kırpma. Her araç bir öncekinin açık bıraktığı yeri kapatır.

### Gradyan neden kaybolur ya da patlar

Faiz hesabı gibi düşün. Her katman gradyanı bir sayıyla çarpar. Sayı 0,9 ise 50 katmanda 0,9⁵⁰ ≈ 0,005 kalır. Sayı 1,1 ise 1,1⁵⁰ ≈ 117 olur. Çarpan 1'den biraz ayrılsa bile derinlik hatayı üstel büyütür.

Türetmenin özü kısadır. Katman l için z_l = W_l h_(l−1) + b_l ve h_l = φ(z_l) olsun. Zincir kuralı katmanın Jacobian'ını verir:

J_l = diag(φ′(z_l)) · W_l

Geri geçişte gradyan her katmanda J_lᵀ ile çarpılır:

g₀ = J₁ᵀ J₂ᵀ ⋯ J_Mᵀ g_M

Buradan ‖g₀‖ ≤ (Π ‖J_l‖₂) ‖g_M‖ çıkar. Katman sayısı çarpan sayısıdır. Sigmoid için φ′ = σ(1 − σ) ≤ 0,25 olduğundan ‖J_l‖₂ ≤ 0,25 · ‖W_l‖₂ olur. Sigmoid ağında tipik çarpan 0,25 civarındadır.

Üç katmanlı küçük bir sigmoid zinciri bile bunu gösterir. Her katmanda w = 2 ve girdi 0,5 iken ilk katmanın ağırlık gradyanı 0,008263, sonuncununki 0,111687 çıkar. İlk katman 13,5 kat küçük gradyan alır.

Asıl ölçümü 50 katmanlı, genişliği 100 olan bir ağda yaptık. Ağırlık standart sapması σ_w/√n. Sonuçlar:

- Sigmoid: katman başına çarpan 0,234. Girişteki gradyan, çıkıştakinin 1,28×10⁻³¹ katıdır.
- ReLU, σ_w = 1: çarpan 0,7074. Oran 4,30×10⁻⁸. Gradyan kaybolur.
- ReLU, σ_w = 2: çarpan 1,4179. Oran 2,69×10⁷. Gradyan patlar. İlk kayıp 623,3 çıkar.
- ReLU, σ_w = √2 (He): çarpan 1,0026. Gradyan korunur.

Kritik değer ileri geçişten de görülür. ReLU için E[z_l²] = (σ_w²/2) · E[z_(l−1)²]. Çarpan 1 olsun diye σ_w² = 2 gerekir.

Teşhis kuralı: aktivasyonun standart sapmasını ve geri akan gradyanı katman başına ayrı ölç. Ağırlık gradyan normuna güvenme. ReLU, σ_w = 1 ağında ‖∂L/∂W_l‖ her katmanda yaklaşık 10⁻⁸ çıkar. Oysa RMS(∂L/∂h_l) 10⁻¹¹ ile 10⁻⁴ arasında değişir. Aktivasyon girişten çıkışa, gradyan çıkıştan girişe küçülür. Çarpım sabit kalır ve sorunu gizler.

Doygunluk tek başına kaybolma demek değildir. Tanh, σ_w = 3 ağında birimlerin yaklaşık %40'ı doygundur. Yine de gradyan katman başına 1,3656 katına çıkar. Tahmin etme, ölç.

### İlklendirme: sinyali baştan korumak

Sorun ağırlıkların ölçeğindeyse, çözüm ağırlıkları doğru ölçekle başlatmaktır. Bir çıktı birimi n_in terimin toplamıdır: y = Σ wᵢxᵢ. Ağırlıklar bağımsız ve sıfır ortalamalı ise çapraz terimler sıfırlanır:

Var(y) = n_in · Var(w) · E[x²]

Toplam varyansı n_in katına çıkarır. Çıkarı geri almak için her ağırlığın varyansı 1/n_in ile ölçeklenir. Geri geçişi de korumak isteyen Xavier, iki koşulun harmonik ortalamasını alır:

Var(w) = 2 / (n_in + n_out)

ReLU yarıyı sıfırlar. z sıfır merkezli ve simetrik ise E[h²] = ½ E[z²]. Ölçtüğümüz oran 0,5012. Telafi için Kaiming:

Var(w) = 2 / n_in

İşte 2 çarpanı budur. 50 katmanlı, genişliği 256 olan ReLU ağında 50. katmandaki aktivasyon standart sapması:

- Kaiming: 0,4058
- LeCun ve Xavier: 1,209×10⁻⁸
- Normal, std = 0,01: 1,943×10⁻⁴⁸
- Normal, std = 0,2: 2,188×10¹⁷

Sıfır ya da sabit ilklendirme ayrıca simetriyi kırmaz. 2-4-2 tanh ağında 200 adım SGD sonunda sıfır ilklendirme kaybı 0,6927'de bırakır (ln 2'ye yakın). Rastgele ilklendirme 0,1720'ye iner.

Pratik kural: çıkış katmanını küçük başlat. Sınıf sayısı C ise ilk kayıp ln C olmalıdır. C = 10 için bu 2,3026'dır. Çıkış ağırlığını 0,01 ile çarpınca ilk kayıp 3,0640'tan 2,3027'ye iner. İlk kayıp ln C'den uzaksa ilklendirme bozuktur.

### BatchNorm: ölçeği her adımda yeniden kurmak

İlklendirme yalnız başlangıç anını düzeltir. İlk güncellemeden sonra ağırlıklar değişir ve her katmanın girdi ölçeği kayar. BatchNorm ölçeği eğitim boyunca sabitler. Her özelliği batch üzerinden standartlaştırır:

x̂ᵢ = (xᵢ − μ) / √(σ² + ε),  yᵢ = γ x̂ᵢ + β

γ ve β ağa normalizasyonu geri alma özgürlüğü verir. Temsil gücü azalmaz.

Geri geçişin türetmesi hesap grafıyla yapılır. xᵢ kayba üç yoldan ulaşır: doğrudan, μ üzerinden ve σ² üzerinden. Üç katkı toplanır. Sadeleşince tek satır kalır. Burada ĝ = γ·g, s = 1/√(σ² + ε) ve ort(·) batch ortalamasıdır:

∂L/∂xᵢ = s · [ĝᵢ − ort(ĝ) − x̂ᵢ · ort(ĝ x̂)]

Kodda geri geçişin gövdesi budur:

```python
    def geri(self, g):
        """Kısa formül: dx = s*(gh - ort(gh) - xh*ort(gh*xh)), gh = gamma*g."""
        xh, s = self.onbellek
        ek, sk = self._eksen(g)
        self.dbeta = g.sum(axis=ek)                      # dL/dbeta  = toplam g
        self.dgamma = (g * xh).sum(axis=ek)              # dL/dgamma = toplam g*xh
        gh = g * self.gamma.reshape(sk)                  # dL/dxh
        return s * (gh - gh.mean(axis=ek, keepdims=True)
                    - xh * (gh * xh).mean(axis=ek, keepdims=True))
```

Formülden iki sonuç çıkar. Batch üzerinde gradyan toplamı sıfırdır. Bu yüzden BatchNorm'dan önceki sapma etkisizdir ve gradyanı tam sıfırdır. Sapmayı değiştirince çıktı farkı 10⁻¹⁵ çıktı.

Çıkarımda tek örnek gelebilir. Bu yüzden eğitim sırasında istatistiklerin hareketli ortalaması tutulur ve çıkarımda o kullanılır. Çıkarımda BatchNorm sabit bir doğrusal fonksiyondur ve önceki katmanın içine katlanır.

Bedeli batch'e bağlılıktır. Varyans tahmininin göreli hatası √(2/(m−1)). m = 2 için 1,41, m = 8 için 0,53, m = 32 için 0,25, m = 256 için 0,09. Eğitimde aynı örnek farklı komşularla farklı çıktı verir: −0,062 ve −2,24. Çıkarım modunda iki durumda da −0,342 çıkar.

Santurkar ve arkadaşları, BatchNorm makalesinin (Ioffe ve Szegedy) açıklamasını, iç kovaryans kaymasını, deneyle zayıflattı. BatchNorm'un yararı kayıp yüzeyini pürüzsüzleştirmesinden gelir. Tek bir kuramsal açıklamada uzlaşma yok. Pratik kural: batch küçükse ya da çıkarımda batch yoksa bir sonraki aileye geç.

### LayerNorm, GroupNorm, RMSNorm: istatistiği örneğin içinden almak

BatchNorm'un tüm zayıflığı tek noktadan gelir: istatistik öbür örneklerden hesaplanır. Çözüm istatistik kümesini değiştirmektir. Formül aynı kalır, yalnız toplamın hangi eksenlerden alındığı değişir.

(N, C, H, W) = (4, 6, 5, 5) tensöründe dört kümenin boyutu ve sayısı:

- BatchNorm: küme 100, istatistik sayısı 6
- LayerNorm: küme 150, istatistik sayısı 4
- InstanceNorm: küme 25, istatistik sayısı 24
- GroupNorm (G = 2): küme 75, istatistik sayısı 8

GroupNorm'da G = 1 LayerNorm'a, G = C InstanceNorm'a eşittir. Bunu doğruladık. Örnek 0'ı değiştirince örnek 1'in çıktısı BatchNorm'da 1,93 değişir. Öbür üçünde tam 0 değişir.

Wu ve He'nin makalesi ResNet-50 ile ImageNet'te GPU başına 2 görüntüde GroupNorm'un %24,1, BatchNorm'un %34,7 hata verdiğini bildirir. GroupNorm 32'den 2'ye kadar %24,0-24,2 arasında kalır.

Geri geçişte yeni türetme gerekmez. BatchNorm'daki formül aynen geçerlidir. Toplamlar yalnız küme üzerinden alınır.

RMSNorm ortalama çıkarmayı atar: y = γ · x / RMS(x). Özdeşlik: RMS² = σ² + μ². Ortalama 0 ise RMSNorm ile LayerNorm aynıdır. Ortalama sıfır değilse çıktılar arasındaki fark 0,08 ölçülür. Hesap bir azaltma işlemi daha ucuzdur.

Normalizasyonlu ağda iki ek sonuç vardır. Birincisi, normalizasyondan önceki W için L(aW) = L(W). Bu yüzden gradyan W'ye diktir ve düz SGD'de ‖W‖ hiç azalmaz. ‖W‖'nun 3,1774'ten 5,6249'a büyüdüğünü, etkin öğrenme oranı η/‖W‖²'nin 0,0495'ten 0,0158'e düştüğünü ölçtük.

İkincisi, normalizasyonun yeri. Post-norm x_(l+1) = LN(x_l + F(x_l)), pre-norm x_(l+1) = x_l + F(LN(x_l)). Pre-norm'da kimlik yolu normalizasyondan geçmez. 12 blok sonunda pre-norm akımının standart sapması 3,87'ye çıkar. Post-norm hep 1,00 kalır. Pre-norm'da son çıkıştan önce bir normalizasyon daha konur.

### Artık bağlantı: çarpımı toplama çevirmek

Normalizasyonla 20-30 katman eğitilir. Daha derinde yeni bir olgu çıkar. CIFAR-10'da 56 katmanlı düz ağın eğitim hatası 20 katmanlıdan yüksektir (He ve arkadaşları, 2015). Bu aşırı öğrenme değil, eniyileyicinin başarısızlığıdır. Fikir: katmana H(x) yerine farkı, F(x) = H(x) − x'i öğret ve girdiyi doğrudan ekle:

x_(l+1) = x_l + F_l(x_l)

Geri geçişte Jacobian I + J_l olur. Kimlik terimi gradyanın çarpımdan kaçmasını sağlar:

g_l = g_(l+1) + J_lᵀ g_(l+1)

Açınca g_l = g_M + Σ J_kᵀ g_(k+1) çıkar. İlk terim hiçbir Jacobian'la çarpılmaz. Düz ağda tek terim vardı ve o bir çarpımdı. Aynı ifade 2^M yolun toplamıdır.

Üç bloklu skaler örnek: w = [0,5; −0,3; 0,2], üst gradyan 1. Düz ağda g₀ = −0,03 kalır. Artık ağda g₀ = 1,26 olur.

Kimlik yolu kaybolmayı önler, patlamayı önlemez. Rastgele dallarda ‖g₀‖/‖g_M‖ ≈ (1 + ρ²)^(M/2) olur. Burada ρ dalın kazancı, M blok sayısıdır. 50 blok, D = 64 ölçümü:

- Düz ağ, He'den %10 küçük ağırlık: oran 2,072×10⁻². %10 büyük: 65,11.
- Artık ağ, dal ölçeksiz: 1,720×10⁷. Beklenen 3,355×10⁷.
- Artık ağ, dal 1/√M ile ölçekli: 1,640. Beklenen 1,641.
- Artık ağ, son katman sıfır: 1,000.

Dal çıkarılabildiği için eğitimde blokları rastgele kapatmak da mümkündür (stokastik derinlik). M = 10 blok ve son blokta hayatta kalma olasılığı 0,5 ise ağ eğitimde ortalama 7,25 bloklu olur.

Pratik kural: dalı ilklendirmede küçük tut. Ya dalı 1/√M ile ölçekle ya da son katmanını sıfırla. Sıfır ilklendirme simetri sorunu yaratmaz, çünkü dalın ilk katmanı rastgeledir.

Küçük eğitim deneyi (üç tohum, tek veri kümesi, yön gösterir, kanıtlamaz): 31 katmanlı düz ağın son kaybı 0,297, 5 katmanlının 0,076. 31 katmanlı artık ağ 0,010'a iner. Eğitilmiş ağdan tek katman silince düz ağın kaybı ortalama 0,633 olur. Artık ağda ortalama 0,034 kalır.

### Gradyan kırpma: son güvenlik ağı

Her önlemle bile bir batch'in gradyan normu normalin yüzlerce katına çıkabilir. Tek bir adım ağırlığı uçuruma fırlatır. L(w) = (w³⁰ − 0,5)² uçurumunu kurduk. w = 1,12 noktasında gradyan 47 283'tür. η = 10⁻³ ile kırpmasız adım w'yi −46,16'ya atar. Sonra sayılar taşar ve kayıp NaN olur.

Kırpmanın fikri: yönü tut, büyüklüğü sınırla. Norma göre kırpma:

g′ = g · min(1, τ / ‖g‖)

Yön tam korunur. Adım en çok ητ olur. Uçurumda normu 1'e kırpılmış gradyan w'yi her adımda en çok 0,001 oynatır ve w* ≈ 0,977'ye indirir. Kod PyTorch'un formülüyle aynıdır:

```python
def norm_kirp(gradlar, tau, eps=1e-6):
    """Küresel norm tau'dan büyükse bütün gradyanları aynı katsayıyla küçültür (yön korunur)."""
    n = global_norm(gradlar)                       # kırpmadan ÖNCEKİ norm (izlemek için döndürülür)
    katsayi = np.minimum(1.0, tau / (n + eps))     # PyTorch ile aynı: max_norm / (toplam_norm + 1e-6), en çok 1
    return [g * katsayi for g in gradlar], n
```

Norm bütün tensörler için tek küresel değerdir. Örnekte W'nin gradyanı 5, b'nin 12 normundadır. Küresel norm 13 ve τ = 1,3 için katsayı 0,1 çıkar. Oran ‖g_b‖/‖g_W‖ 2,40 olarak kalır. Tensör başına kırpma oranı 1,00'a düşürür ve yönü bozar.

Adam'da sıçramanın asıl zararı sonradan gelir. Sıçrama adımında güncelleme 3,048 olur. Kuramsal sınır (1 − β₁)/√(1 − β₂) = 3,16'dır. Ama v'ye eklenen büyük terim yavaş söner. Sıçramadan 500 adım sonra güncelleme 0,041'dir. Normal değer 0,228'dir. Eşik τ = 15 ile güncelleme hep yaklaşık 0,23 kalır.

Eşik evrensel değildir. Kayıp ölçeği ve batch boyutu değişince normlar değişir; dağılımı yeniden ölç. İzlemek için clip_grad_norm_ işlevinin döndürdüğü kırpmadan önceki normu kaydet.

Eşiği kırpmasız normların dağılımından seç. Normları 50, 75, 90 ve 99. yüzdelikte 0,258, 0,396, 0,592 ve 1,443 ölçtük. En büyük değer 13,6'dır. 90. yüzdelikte (0,59) üç tohum da 0,25 civarına iner ve adımların %16-21'i kırpılır. 50. yüzdelikte (0,26) adımların %73-80'i kırpılır. Bu artık kırpma değil, kalıcı bir öğrenme oranı düşüşüdür.

İki uyarı. Birincisi, kırpma NaN'ı düzeltmez. NaN içeren gradyan kırpıldıktan sonra da NaN'dır. Normu denetle, sonlu değilse adımı atla. İkincisi, kırpma belirtiyi örter. Önce izle. Sonra veriyi, ileri geçişi ve ilklendirmeyi denetle. Kırpmayı en sona koy.

Gradyan korunuyor. Ölçek eğitim boyunca sabit. Adımlar patlamıyor. Kayıp düşüyor.

Ama bu kayıp eğitim kümesinde ölçüldü. Kararlı bir ağ, eğitim verisini ezberleyen kararlı bir ağ da olabilir. Yeni bir örnekte ne olacak? Eğitim kaybı düşerken test kaybı neden yükselir? Hangi araçlar bu açığı kapatır?

Bu bölümün tam dersleri: https://rose-omer.github.io/ml-yol-haritasi/asama-3/modul-4.html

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

## 6. PyTorch ve eğitim pratiği

Kayıp yüzeyinin nasıl göründüğünü biliyoruz. Keskin vadiler, düz vadiler, grokking. Şimdi bu yüzeyde gerçekten yürüyen kodu yazmamız gerekiyor. Kod sessizce bozulursa yüzey bilgisi işe yaramaz. Bu bölüm PyTorch'u bir kara kutu olarak değil, kuralları olan bir makine olarak açıyor.

### Tensör bir dizi değil, bir bakış açısı

Bir tensörün verisi tek boyutlu, düz bir bellek dizisidir: depo (storage). Tensör nesnesi bu diziye bakan bir penceredir. Pencere üç sayıyla tarif edilir: şekil, adım (stride) ve ofset. Elemanın adresi şöyle bulunur:

adres(i₁,…,iₖ) = o + Σⱼ iⱼ·sⱼ

Transpoze veriyi kopyalamaz. Yalnız şekil ve adımı yer değiştirir. 3×4 bir `x` için adım (4, 1); `x.t()` için şekil (4, 3), adım (1, 4). `t[2, 1]` elemanının adresi 0 + 2·1 + 1·4 = 6. Aynı eleman `x[1, 2]`: 1·4 + 2·1 = 6.

Bu yüzden `view` her zaman mümkün değil. İki bitişik ekseni birleştirmek için sⱼ = nⱼ₊₁·sⱼ₊₁ gerekir. `x` için 4 = 4·1 sağlanır. `x.t()` için 1 ≠ 3·4 = 12: `x.t().view(12)` hata verir. `reshape` bu durumda sessizce kopya yapar. Yazdığın değerin orijinalde görünmemesi bu yüzden olur.

Autograd, ileri geçişte kaydedilen bir fiştir. Gradyan isteyen tensörle işlem yapınca PyTorch sonuca bir `grad_fn` iliştirir. `backward()` bu zinciri tersten yürür. Örnek: w = 3, x = 2, b = 1, z = wx + b, L = z². İleri geçişte z = 7, L = 49. Geri geçişte ∂L/∂z = 2z = 14. Sonuç: `dL/dw = 28`, `dL/db = 14`, girdi gradyan istemediği için `x.grad = None`.

`.grad` birikir. Aynı yaprakta `(w * 2).backward()` üç kez çağrılınca `w.grad` 2, 4, 6 olur. Bu bir tasarım kararı: bir değişken ifadede birden çok yerde geçebilir ve katkıların toplanması gerekir. Eğitim döngüsünde `zero_grad` bu yüzden şart.

İkinci tuzak sürüm sayacı. `exp` geri geçiş için çıktısını saklar. Sonra `add_(1)` ile çıktıyı yerinde değiştirirsen sayaç 0'dan 1'e çıkar. `backward` saklanan tensörü açarken iki sayı uyuşmaz ve hata atılır.

Son olarak PyTorch'un bilmediği bir işlem için kendi geri geçişini yazabilirsin. Yazdığın `backward`'ı `gradcheck` merkezi farkla denetler: (f(x+εeⱼ) − f(x−εeⱼ)) / 2ε. Girdi `double` olmalı. Doğru `y = x²` için sonuç `True`; `2x` yerine `3x` yazan hatalı sürüm için `False`.

### Module, DataLoader ve altı satırlık döngü

PyTorch eğitimi üç nesneye böler. `nn.Module` parametreleri kaydeder. `DataLoader` veriyi batch'ler. Eğitim döngüsü her şeyi sırayla çalıştırır.

`nn.Module` üç sözlük tutar: parametreler, buffer'lar ve alt modüller. Bir özniteliğe atadığında `__setattr__` türe bakar. Düz bir Python listesi kaydolmaz. Eniyileyiciye "boş parametre listesi" hatası bu yüzden gelir. Çözüm `nn.ModuleList` ya da `nn.Sequential`.

Dersteki küçük ağda parametre sayısı elle hesaplanır: 96 + 64 + 1056 + 99 = 1315. Kod da 1315 yazdırır. `state_dict` 13 anahtar taşır: 8 parametre ve 5 buffer. Buffer'lar eğitilmez ama durumun parçasıdır (BatchNorm'un hareketli ortalamaları da böyle). Ağırlık sönümü yalnız matrislere uygulanır: 1184 sönümlü, 131 sönümsüz parametre.

`DataLoader` veriyi değil indeksleri karıştırır. N = 1000 örnek, B = 64 ile `drop_last=True` olunca 15 batch çıkar ve 40 örnek o epoch'ta atılır. Epoch kaybı batch ortalamalarının ağırlıklı ortalamasıdır:

L̄ = Σ nᵦ·ℓᵦ / Σ nᵦ

Boyutlar (4, 4, 2), ortalama kayıplar (1,0; 2,0; 5,0) ise basit ortalama 2,667, doğru değer 2,2.

Döngünün kendisi beş işlem ve bir çizelge adımıdır. Sıra her satırın hangi duruma dokunduğundan gelir:

```python
opt.zero_grad(set_to_none=True)                                 # 1) eski gradyanı temizle
z = model(xb)                                                   # 2) ileri geçiş (graf kurulur)
kayip = kayip_fn(z, yb)                                         # 3) skaler kayıp
kayip.backward()                                                # 4) geri geçiş: .grad dolar
opt.step()                                                      # 5) parametreleri güncelle
```

`sched.step()` epoch sonunda, `opt.step()`'ten sonra gelir. Önce çağırırsan çizelgenin ilk oranı atlanır.

`eval()` ayrı bir konu. BatchNorm hareketli ortalamasını α = 0,1 ile günceller: μ̂ₜ = μ(1 − (1−α)ᵗ). t = 10 adımda ortalamanın yalnız 0,651 katı oturur. Eğitimin başında `eval()` doğruluğunun düşük çıkması hata değildir.

Kontrol noktasına yalnız model yetmez. Eniyileyicinin durumu (Adam'ın m ve v tahminleri), çizelge ve epoch da gerekir. Dersteki koşuda kontrol noktası epoch 5'te yazıldı. Devam eden eğitim 0,005000 öğrenme oranıyla epoch 7'den sürdü ve epoch 12'de doğrulama doğruluğu yine 0,910 oldu.

### Sessiz başarısızlık ve eğitim reçetesi

Sinir ağı eğitimi çoğu zaman sessizce bozulur. Kod hata vermez, kayıp düşer, ama model olması gerekenden kötüdür. Çözüm bir yöntemdir: basit kurulumla başla, her adımda tek şeyi doğrula, karmaşıklığı sırayla ekle. Her belirtiyi bir sayıya bağla.

Birinci sayı başlangıç kaybı. İlklendirmeden sonra softmax kabaca düzgün dağılır, pₖ ≈ 1/C. Beklenen ilk kayıp:

L₀ = −ln(1/C) = ln C

Dersteki 5 sınıflı denemede ln 5 = 1,6094. Son katmanı normal ölçekte ilklendirince ilk kayıp 1,7498 çıktı. Ölçeği 10 ile çarpınca 18,1007 oldu. Ölçeği 0,01 ile çarpınca 1,6082. Büyük çıkış ölçeği ilk kaybı şişirir. Bu yüzden son katman küçük ilklendirilir.

İkinci adım tek batch'e ezberletmek. 16 örnek, rastgele etiket, düzenlileştirme yok. Kayıp sıfıra inmiyorsa hat bozuktur: kayıp, etiketler, veri yükleyici, `zero_grad` ya da eniyileyiciye verilmeyen parametreler. NumPy koşusunda kayıp 300 adımda 1,9339'dan 0,0102'ye indi.

Üçüncü sayı güncelleme/ağırlık oranı:

r = ‖Δw‖ / ‖w‖

Kaba hedef yaklaşık 10⁻³, yani log₁₀ r ≈ −3. Bu bir kanun değil, başlangıç ölçüsü. Örnek: ‖w‖ = 12,0, ‖g‖ = 0,5, η = 0,1 için r = 0,05/12,0 = 0,00417 ve log₁₀ r = −2,38. η = 0,001 olsaydı oran 100 kat küçülür, katman neredeyse kıpırdamazdı. Tek batch koşusunda log₁₀ r başta −2,00 idi, adım 300'de −3,80'e düştü. Düz SGD'de r = η‖g‖/‖w‖ olduğundan gradyan küçülünce oranın düşmesi beklenir.

Klasik hata softmax'ı iki kez uygulamak. `nn.CrossEntropyLoss` logit bekler ve softmax'ı içinde uygular. Logit z = [2, 0, −1], doğru sınıf 0. Bir softmax p = [0,844; 0,114; 0,042] verir, kayıp 0,170. İkinci softmax p' = [0,518; 0,250; 0,232] verir, kayıp 0,658. Üç sınıfta kayıp 0,551'in altına inemez. Eğri bu tabanda takılır, ağ öğreniyor gibi görünür.

### Karışık duyarlık

16 bit iki şeyi bozar. Aralık daralır, duyarlık düşer. float16'nın en büyük sayısı 65504, en küçük normal sayısı 2⁻¹⁴ ≈ 6,1035×10⁻⁵. Duyarlıkta `1 + 10⁻⁴` float16'da 1 kalır. Bu yüzden ağırlıkların ana kopyası float32 tutulur.

Alt taşma gradyanları öldürür. 1000 küçük gradyanla yapılan denemede (10⁻⁹ ile 10⁻⁴ arası) ölçeksiz float16 dönüşümünde gradyanların yüzde 27,1'i sıfıra düştü.

Kayıp ölçekleme bunu çözer. Kaybı sabit bir S ile çarp. Zincir kuralı doğrusaldır, sabit dışarı çıkar:

∂(S·L)/∂θ = S · ∂L/∂θ

Bütün gradyanlar log₁₀ S basamak yukarı kayar. S = 2¹⁶ = 65536 için kayma 4,82 basamak. Sonra gradyan S'ye bölünür. Aynı denemede ölçekli yolda sıfıra düşen gradyan kalmadı. En büyük göreli hata 4,6×10⁻⁴ oldu; float16 yuvarlama sınırı 4,9×10⁻⁴.

Ölçek çok büyükse taşar. En büyük gerçek gradyan 3 ise 3 × 65536 = 196608 > 65504. `GradScaler` adımı atlar ve ölçeği yarıya indirir. Ardışık `growth_interval` adım sorunsuz geçerse ölçeği ikiye katlar. Ölçek böylece taşmanın eşiğinde gidip gelir.

Sıra önemli. Gradyanı kırpmadan önce ölçeği geri almak gerekir:

```python
olcekleyici.scale(kayip).backward()               # 1) kaybı ölçekle, 2) geri yay (gradyanlar ölçekli)
olcekleyici.unscale_(opt)                         # 3) gradyanları gerçek ölçeğe döndür (float32 parametreler üzerinde)
gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # kırpma, ölçek geri alındıktan sonra
olcekleyici.step(opt)                             # 4) inf/NaN varsa opt.step() atlanır
olcekleyici.update()                              # 5) ölçeği güncelle (inf: yarıya; uzun süre sorunsuz: ikiye)
```

`unscale_` olmadan kırpınca ölçekli norm 1117 idi, eşik 1,0'a kırpıldı ve S'ye bölününce etkin norm 1,526×10⁻⁵ = 1/65536 çıktı. Doğru sırada norm 0,017'ydi ve kırpma devreye girmedi. Eğitim ilk durumda fiilen durur.

bfloat16'da üs alanı float32 ile aynıdır, aralık aynıdır. Ölçekleme gerekmez. Bedeli duyarlık: bfloat16'nın eps değeri 2⁻⁷ = 7,8×10⁻³.

Ölçülen kazanç taban çizgisine bağlı. Altı evrişim bloklu bir modelde (RTX 5070 Ti) tepe bellek float32'de 659 MiB, 16 bitte 346 MiB oldu. Adım süresi: float32 TF32 kapalı 27,5 ms, TF32 açık 18,2 ms, float16 + `GradScaler` 12,4 ms, bfloat16 11,3 ms. "AMP kazancı" yazarken float32'nin TF32 durumunu da yaz.

### Önce ölç, sonra hızlandır

Tahminle hızlandırmak en yaygın hatadır. Amdahl yasası nedenini gösterir:

hızlanma = 1 / ((1 − f) + f/s)

Adımın yüzde 50'si veri, yüzde 10'u aktarım, yüzde 40'ı model olsun. Modeli 2 kat hızlandırırsan toplam 1/(0,6 + 0,2) = 1,25 kat. Veriyi 2 kat hızlandırsan 1/(0,5 + 0,25) = 1,33 kat. Önce en büyük payı bul.

GPU işleri eşzamansızdır. `time.perf_counter()` yalnız işi kuyruğa koyma süresini ölçer. 4096×4096 float32 matris çarpımı 5 kez çalıştırılınca `synchronize` olmadan 0,17 ms, `synchronize` ile 25,9 ms, CUDA olaylarıyla 24,7 ms çıktı. Fark yaklaşık 150 kat. Ölçüm kuralı: ısınma çağrılarını at, en az 10 tekrar yap, ortalama, standart sapma ve medyan yaz. Fark sapmanın altındaysa "hızlandı" deme.

Bellek düzeni de hızı etkiler. (2, 3, 4, 5) şekli için standart NCHW adımları (60, 20, 5, 1); `channels_last` adımları (60, 1, 15, 3). Bu makinedeki 6 evrişim bloklu modelde `channels_last` float32'de yaklaşık 4 kat yavaştı (17,5 ile 18,6 ms yerine 74 ile 84 ms). bfloat16'da yaklaşık 1,5 kat hızlıydı (10,3 ms yerine 6,9 ms). Kural: açmadan önce kendi modelinde ölç.

Veri aktarımında sabitlenmiş (pinned) bellek fark yaratır. 64 MiB'lık tensör sabitlenmemiş bellekten 7,5 ms, sabitlenmişten 1,9 ms'de GPU'ya kopyalandı: yaklaşık 3,8 kat.

`torch.compile` art arda gelen eleman bazlı işlemleri tek çekirdekte birleştirir. GELU yaklaşımında eager modda 11N eleman hareketi var, kaynaştırılmış çekirdekte 2N. Kuramsal trafik oranı 5,5. Bu bir üst sınırdır, ölçüm değil. Derleme bir yatırımdır ve başa baş sayısı şöyle bulunur:

n* = t_c / (t_e − t_d)

Derleme 40 s, eager çağrı 100 ms, derlenmiş çağrı 60 ms ise n* = 1000 çağrı. Kısa denemede derleme zarar eder.

Burada dürüst bir sınır var. Bu makinede (Windows) GPU'da `torch.compile` çalışmadı: PyTorch'un Windows tekerleğinde Triton yok ve ilk çağrı `TritonMissing` hatası verdi. CPU'da derleme çalıştı. İlk çağrı 55 s sürdü. Küçük modelde derlenmiş çağrı eager'dan hızlı değildi (medyan 0,48 ms ve 0,37 ms). 1 milyon elemanlı GELU fonksiyonunda ise yaklaşık 4,3 kat hızlıydı. GPU'da derlenmiş hız ölçülmedi.

### Çok GPU'da veri paralelliği

Veri paralelliğinde her GPU modelin tam kopyasını tutar. Batch parçalara bölünür, her GPU kendi gradyanını hesaplar, gradyanlar ortalanır. Ortalamanın tek GPU'daki gradyanla aynı olduğunu türetmek kolay. K süreç, her birinde b örnek, N = Kb. Kayıp ortalama ise:

g = (1/N) Σᵢ ∇ℓᵢ = (1/N) Σᵣ b·gᵣ = (1/K) Σᵣ gᵣ

Dersteki sayısal denemede tam batch gradyanı ile süreç gradyanlarının ortalaması arasındaki en büyük fark 5,55×10⁻¹⁷ çıktı. Parçalar eşit değilse düz ortalama yanlıştır. Aynı denemede eşitsiz parçalarda düz ortalama 0,368 sapma verdi.

Ortalamayı all-reduce yapar. Halka yönteminde vektör K parçaya bölünür ve parçalar halkada dolaşır. Süreç başına gönderim 2(K−1)/K · S eleman. K = 4 ve S = 8 için 12 eleman; kod da 12 yazdırır. K büyüdükçe yük 2S'ye yaklaşır, yani süreç sayısıyla neredeyse büyümez. DDP ayrıca gradyanları kovalar hâlinde ortalar ve iletişimi geri geçişle üst üste bindirir.

`DistributedSampler` her sürece ayrık bir alt küme verir. n = 10 örnek, K = 4 süreçte bölüşüm `[[0, 4, 8], [1, 5, 9], [2, 6, 0], [3, 7, 1]]` olur. 0 ve 1 numaralı örnek dolgudur ve o epoch'ta iki kez görülür. `set_epoch` her epoch başında çağrılmazsa sıra hep aynı kalır.

Etkin batch B = b · K · a. b = 32, K = 4, biriktirme a = 2 için 256. Doğrusal ölçekleme kuralıyla η₀ = 0,1 (B₀ = 64) için η = 0,4 çıkar. Bu bir başlangıç noktası, kanun değil.

Raporlamada da dikkat gerekir. Süreç kayıpları 0,50 (32 örnek) ve 0,70 (16 örnek) ise ortalamaların ortalaması 0,60, doğru ağırlıklı ortalama 0,5667. Ağırlıklı toplamı ve sayıyı `all_reduce` et, sonra böl. Kaydı ve kontrol noktasını yalnız rank 0 yapar. Toplu işlemleri ise bütün süreçler çağırmalıdır; yalnız rank 0 çağırırsa program takılır.

Burada ikinci dürüst sınır var. Bu makinede (Windows, PyTorch 2.15 + CUDA 13.2) NCCL yok. İskelet tek süreçte CPU'da ve GPU'da aynı kayıpları verdi: 0,6257, 0,4794, 0,3782. Çok süreçli yol Windows'ta `gloo` ile CPU'da denendi. GPU'da çok süreçli DDP doğrulanmadı; bunun için Linux ve NCCL gerekir.

### Deney takibi ve yeniden üretilebilirlik

Aynı kodu iki kez çalıştırırsın. Doğruluk yüzde 91,2 ve yüzde 90,7 çıkar. Yeni yöntem yüzde 91,4 verir. Bu fark işe mi yaradı, gürültü mü? Tohumu sabitlemeden ve birden çok koşu yapmadan cevap veremezsin.

"Aynı tohum" bazen yetmez, çünkü kayan noktalı toplama birleşmeli değildir. float32'de a = 10⁸, b = 1, c = −10⁸ için (a+b)+c = 0,0 ama (a+c)+b = 1,0. Bir milyon float32 sayının ileri sırayla toplamı 998,5642700195312, geri sırayla 998,5414428710938 çıktı. float64 referansı 998,5706627697155. GPU'da toplama sırası değişirse son bitler değişir.

Rastgelelik tek yerden gelmez: Python `random`, NumPy, PyTorch, CUDA çekirdekleri, cuDNN algoritma seçimi, `DataLoader` işçileri, veri bölmesi. Hepsini ayrı sabitlersin. İşçiler için `generator` ve `worker_init_fn` gerekir.

Deterministik mod iki küçük modelde ölçüldü. Düz modelde `cudnn.deterministic = True` yetti. Atomik toplama kullanan yukarı örnekleme modelinde tek başına yetmedi; `torch.use_deterministic_algorithms(True)` ile üç koşu da bit düzeyinde aynı çıktı. Bedel: yukarı örnekleme modelinde yaklaşık 2,3 ile 3,2 kat yavaşlama. Hata ayıklarken aç. Rapor için birden çok tohumla koş.

Bir koşunun sonucu rastgele bir örnektir. n tohumla üç sayı raporla:

x̄ = (1/n) Σ xᵢ,  s = √(Σ(xᵢ − x̄)² / (n−1)),  SE = s / √n

Dersteki oyuncak deneyde beş tohum için çıktı şöyleydi: `rapor: 91.58 ± 0.42 (n=5 tohum, ± standart sapma); standart hata = 0.19`. ± işaretinin neyi gösterdiğini ve n'i her zaman yaz.

İki yöntemi karşılaştırırken fark standart hatayla ölçülür. Varsayımsal örnekte ortalamalar 91,2 ve 91,5, fark 0,3. SE = √(0,125/5 + 0,100/5) = 0,212 (s² = 0,125 ve 0,100). Oran 0,3/0,212 = 1,41. Yüzde 5 düzeyinde eşik 2,311. Fark gürültüden ayrılmıyor. "B daha iyi" iddiası bu veriyle kanıtlanmış sayılmaz.

Otuz derste bir sinir ağını sıfırdan kurduk, kararlı eğittik, genellemesini inceledik ve bugün PyTorch'ta ölçülebilir, tekrarlanabilir bir koşuya çevirdik. Ama şimdiye kadar girdi hep bir sayı vektörüydü. Girdi bir görüntü olunca ne değişir? Piksel ızgarasının yapısını ağa nasıl söyleriz? Bir kamera, üç boyutlu dünyayı iki boyutlu bir ızgaraya nasıl düşürür ve bu geometriyi geri almak mümkün mü? Sonraki aşama bu sorularla başlıyor: görüntü işleme ve geometrik görü.

Bu bölümün tam dersleri: https://rose-omer.github.io/ml-yol-haritasi/asama-3/modul-6.html

## Kapanış: otuz dersin tek paragrafı

Bir nöron girdisini ağırlıklarla çarpar, sapmayı ekler. Aktivasyon bu doğrusal hesabı büker; bükmezse kaç katman olursa olsun tek katmana eşit olur. Kayıp, olasılık modelinden türer: Gauss gürültüsü MSE'yi, kategorik dağılım çapraz entropiyi verir. Zincir kuralı kaybı her ağırlığa bağlar. Otomatik türev bu kuralı hesap grafında ters sırada yürütür ve gradyanı biriktirir. Gradyan elimizde olunca adımı atarız: SGD gürültüyle, momentum hafızayla, Adam ölçekle, AdamW ayrık sönümle, çizelge de zamanla ilgilenir. Derin zincirde gradyan söner ya da patlar; ilklendirme varyansı korur, normalizasyon ölçeği sabitler, artık bağlantı gradyana kısa yol açar, kırpma tek kötü adımı keser. Düşen eğitim kaybı genelleme demek değildir: ölçeriz, kısıtlarız, veriyi çoğaltırız, kayıp yüzeyinin düz bölgesini ararız. En sonda bütün bunlar PyTorch'ta çalışan, ölçülen ve tekrarlanabilen bir eğitim döngüsü olur.

Bu yazı her konunun özünü verdi. Türetmenin her adımı, elle örnekler, çalışan kod ve sınavlar ders sitesinde:

https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html

**Sonraki aşama:** Görüntü işleme ve geometrik görü (Aşama 4). Görüntü oluşumu, kamera modeli, kalibrasyon, epipolar geometri, SfM, SLAM, öğrenilmiş eşleme ve kalibrasyonsuz 3B. O aşamanın tek yazısı dersler tamamlanınca gelecek.

Takıldığın yeri yorumlara yaz; bölüm numarasını ve adımı belirt.
