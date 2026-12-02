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
