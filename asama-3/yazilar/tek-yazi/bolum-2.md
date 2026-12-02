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
