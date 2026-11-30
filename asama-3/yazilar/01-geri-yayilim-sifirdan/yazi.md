Başlık: Geri yayılımı sıfırdan yazmak: 100 satırda otomatik türev
Alt başlık: backward() iki kez çağrılınca gradyan 16 yerine neden 72 olur; bu sayı motorun üç kuralını gösterir.
Etiketler: Deep Learning, Machine Learning, Backpropagation, Automatic Differentiation, Python
Kaynak dersler: Ders 4 (lessons/0004-turev-zincir-kurali-hesap-grafi.html), Ders 5 (lessons/0005-otomatik-turev-sifirdan.html)
Kelime sayısı: yaklaşık 1358 (kod ve çıktı dahil; yalnız anlatım 1214; künye, Kaynaklar ve son not hariç)

---

# Geri yayılımı sıfırdan yazmak: 100 satırda otomatik türev

Aynı hesap grafında `backward()` iki kez çağrılınca `a.grad` 16 yerine 72 çıkar. Sayı 32 de değil. 32 olsaydı "gradyan iki kat birikti" derdik. 72, otomatik türev motorunun üç kuralını tek sayıda gösterir: biriktirme, sıra ve sıfırlama.

![Üç düğümlü hesap grafı: a değişkeni iki yoldan kullanılır ve gradyanı −8 + 24 = 16 olur](gorsel/1-kapak.png)
*Siyah oklar ileri geçişi, turuncu oklar geri geçişi gösterir; a iki yerde kullanıldığı için iki katkı toplanır.*

## Milyon parametre, iki milyon ileri geçiş

Eğitim için kaybın (loss) her parametreye göre türevi gerekir: ∂L/∂θᵢ. Parametre sayısı n milyonlarla ölçülür. Türevi bulmanın üç yolu var.

- Elle türet ve kodla. 100 katmanlı ağda hata kaçınılmazdır. Mimari her değişince yeniden yazılır.
- Sayısal türev. Parametreyi biraz oynat, kaybın değişimine bak. Merkezi fark 2n ileri geçiş ister. n = 10⁶ için bir adım iki milyon ileri geçiş eder.
- Otomatik türev (automatic differentiation). Hesabı graf olarak kaydet, zincir kuralını (chain rule) makineye uygulat. Tek bir geri geçiş (backward pass) bütün n gradyanı (gradient) verir.

Üçüncü yol ucuzdur, ama sessiz hata üretir. Bir değişken iki yerde kullanılıyorsa ve gradyanlar toplanmazsa, aşağıdaki örnekte sonuç 16 yerine 24 çıkar. Program hata vermez; yalnız sayı yanlıştır.

Otomatik türev iki yönde çalışabilir. İleri mod (forward mode) her geçişte bir girdi yönündeki türevi taşır ve Jacobian'ın bir sütununu verir; tam Jacobian için n geçiş gerekir. Geri mod (reverse mode) bir çıktının bütün girdilere türevini, yani bir satırı verir. Kayıp tek sayıdır (m = 1). Bu yüzden geri mod tek geçişte bütün gradyanı verir. Geri yayılım (backpropagation) bu geri moddur. n = 10⁶ girdi için ileri mod 10⁶ geçiş, geri mod 1 geçiş ister.

## Her sayı kendi dönüş yolunu taşır

Fikir: her sayıyı bir `Value` nesnesine sar. Nesne üç şey taşır: değeri (`data`), gradyanı (`grad`) ve kendisini hangi düğümlerden ürettiği (`prev`). İki `Value`'yu toplayınca ya da çarpınca yeni bir `Value` döner. Yeni nesne, "gradyan gelirse girdilerime şöyle dağıtırım" bilgisini bir kapanış (closure) olarak saklar. Kapanış gerekir, çünkü gradyan ileri geçişte bilinmez; c.grad ancak geri geçişte gelir. Yerel türev için gereken değerler (a, b, c) ise ileri geçişte vardır. Kapanış bu değerleri cebinde taşır. Her işlem kendi kapanışını bir kez yazar; motor işlemden habersizdir.

İleri geçiş (forward pass) bu nesneleri üretir; hesap grafı (computational graph) kendiliğinden kurulur. Hesap bitince sonuç düğümünde `backward()` çağırırsın. Motor grafı çıktıdan girdiye gezer ve her kapanışı çalıştırır.

Burada bir incelik var. Bir düğümün gradyanı, onu kullanan bütün düğümlerin katkılarının toplamıdır. Kullanıcılardan biri işlenmeden dağıtım yapılırsa katkı eksik kalır. Sonradan gelen katkı girdilere ulaşamaz. Çözüm topolojik sıradır: derinlik öncelikli arama (DFS), düğümleri her biri girdilerinden sonra gelecek biçimde dizer. Geri geçiş bu listeyi tersten gezer.

Şekildeki graf a = x·y, c = a·b, d = a + c. x = 2, y = 3, b = 4 için a = 6, c = 24, d = 30. Doğru sırada (d, c, b, a, x, y) x.grad = 15 ve y.grad = 10 çıkar. a, c'den önce işlenirse x.grad = 3 ve y.grad = 2 çıkar. c'nin a'ya ekleyeceği katkı kimseye ulaşmaz.

![Doğru ve yanlış geri geçiş sırası yan yana](gorsel/2-sezgi.png)
*Doğru sırada a, kendisini kullanan d ve c işlendikten sonra dağıtım yapar; yanlış sırada x ve y eksik gradyan alır.*

## Zincir kuralı tek başına yetmez

Motorun matematiği Ders 4'ten gelir. Dört adımda özetlenir.

1. Yerel türev. Her işlem yalnız kendi türevini bilir: c = a + b için 1 ve 1; c = a·b için b ve a; c = a² için 2a; c = tanh a için 1 − c². Kapanış, gereken değerleri ileri geçişte saklar.
2. Çok değişkenli zincir kuralı. a düğümünü c₁ … cᵣ düğümleri kullanıyorsa ∂L/∂a = Σⱼ (∂L/∂cⱼ)(∂cⱼ/∂a). Her kapanış kendi terimini ekler: `a.grad += ...`. Toplamı doğal olarak `+=` verir. `=` yazılırsa son kapanış öncekileri siler.
3. Sıra. Formül, a'yı kullanan bütün cⱼ düğümleri hazır olunca uygulanır. DFS bir düğümü, girdilerinin ziyareti bitince listeye ekler; bu yüzden girdiler düğümden önce listededir. Listeyi tersten gezince düğüm, kendisini kullanan bütün düğümlerden sonra gelir. İşlendiği anda grad'ı tamdır.
4. Biriktirme. `+=` gradyanı sıfırlamaz. İkinci `backward()`, birincinin üstüne ekler; ara düğümlerin eski gradyanları da kalır. Her eğitim adımından önce gradyanlar sıfırlanmalıdır (`zero_grad`).

Görsel 2. ve 4. adımı sayılarla gösterir. L = (ab + a)², a = 2, b = −3 için a iki yoldan etkilenir. İkinci `backward()` sıfırlamadan çağrılınca d.grad = −16 ve c.grad = −24 olur. a.grad = 16 − 16 + (−3)(−24) = 72 çıkar.

![Geri geçiş kuralı ve ikinci backward çağrısının adım adım hesabı](gorsel/3-turetme.png)
*Tek geçişte a.grad 16; sıfırlamadan ikinci geçişte ara düğümler de birikir ve a.grad 72 olur.*

## Dört düğümde, sayılarla

L = (ab + a)², a = 2, b = −3.

- İleri: c = a·b = −6; d = c + a = −4; L = d² = 16.
- Başlangıç: ∂L/∂L = 1.
- L = d²: ∂L/∂d = 2d = −8.
- d = c + a: c'ye −8, a'ya −8 gider.
- c = a·b: a'ya b·(−8) = 24, b'ye a·(−8) = −16 gider.
- Toplam: ∂L/∂a = −8 + 24 = 16; ∂L/∂b = −16.

Denetim: L = a²(b + 1)² olduğundan ∂L/∂a = 2a(b + 1)² = 16 ve ∂L/∂b = 2a²(b + 1) = −16. İki sonuç aynıdır. Topolojik liste [b, a, c, d, L] ise geri geçişte L, d, c, a, b sırasıyla işlenir; a, d ve c'den sonra gelir.

İkinci örnek sıra hatasını gösterir: a = x·y, c = a·b, d = a + c ve x = 2, y = 3, b = 4. Doğru gradyanlar: ∂L/∂d = 1, ∂L/∂c = 1, ∂L/∂a = 1 + b·1 = 5, ∂L/∂x = 5·y = 15, ∂L/∂y = 5·x = 10. Yanlış sırada a yalnız d'den gelen 1 ile dağıtılır: x.grad = 1·3 = 3, y.grad = 1·2 = 2. c'nin sonradan a'ya eklediği 4 kimseye ulaşmaz.

## 25 satırda motor

Aşağıdaki kod toplama, çarpma, topolojik sıra ve `backward()` içerir. Üs, tanh, ReLU, exp, log ve tek nöron eğitimi tam dosyadadır (Kaynaklar).

```python
class Value:
    def __init__(self, data, prev=()):
        self.data, self.grad, self.prev, self.bw = data, 0.0, prev, lambda: None
    def __add__(self, o):
        c = Value(self.data + o.data, (self, o))
        def bw(): self.grad += c.grad; o.grad += c.grad
        c.bw = bw; return c
    def __mul__(self, o):
        c = Value(self.data * o.data, (self, o))
        def bw(): self.grad += o.data * c.grad; o.grad += self.data * c.grad
        c.bw = bw; return c
    def backward(self):
        sira, gor = [], set()
        def dfs(v):
            if v not in gor:
                gor.add(v); [dfs(u) for u in v.prev]; sira.append(v)
        dfs(self); self.grad = 1.0
        for v in reversed(sira): v.bw()

a, b = Value(2.0), Value(-3.0)
c = a * b; d = c + a; L = d * d
L.backward()
print("1. backward :", L.data, a.grad, b.grad)
L.backward()
print("2. backward :", a.grad, b.grad)
```

Çıktı:

```
1. backward : 16.0 16.0 -16.0
2. backward : 72.0 -64.0
```

## Makinede ne çıktı

Ölçümler RTX 5070 Ti'li makinede, ama CPU'da alındı: Python 3.12, PyTorch 2.15 (CPU). GPU kullanılmadı. Tek tanh nöronu (12 örnek, öğrenme oranı 0,5) tam motorla 30 adım eğitildi. Veri [−1, 1]² içinde 12 noktadır; x₁ + x₂ > 0 ise hedef +0,8, değilse −0,8. Sınıra çok yakın noktalar (|x₁ + x₂| ≤ 0,3) atıldı. Hedef ±0,8 seçildi, çünkü tanh çıkışı ±1'e yalnız sonsuzda varır. Kayıp adım 0'da 0,7520, adım 5'te 0,0382, adım 30'da 0,0110 oldu; doğruluk 0,83'ten 1,00'a çıktı.

![Tek nöron eğitiminde 31 adımlık kayıp eğrisi](gorsel/4-olcum.png)
*Noktalar kodun ürettiği 31 kayıp değeridir.*

Son parametreler w₁ = 1,008, w₂ = 1,193, b = −0,036; PyTorch 2.15 aynı kaybı ve aynı parametreleri verdi. Her işlemi içeren bir ifadede (tanh, ReLU, exp, log, üs, bölme) otomatik ve sayısal gradyanın göreli farkı 10⁻¹⁰ mertebesinde kaldı (9,0e-11; 1,7e-12; 1,1e-10). Sıfırlamadan ikinci `backward()` bu motorda a.grad = 72 verir. PyTorch 2.15'te `retain_graph=True` ile 32 çıkar, çünkü PyTorch ara düğümlerin gradyanını saklamaz.

## Motoru sessizce bozan üç hata

1. Belirti: a iki yerde kullanılıyor, gradyan 24 çıkıyor (doğrusu 16). Neden: kapanışta `+=` yerine `=`. Düzeltme: her kapanışta biriktir; sayısal gradyanla karşılaştır.
2. Belirti: gradyanlar adım adım büyüyor, kayıp dağılıyor. Neden: `zero_grad` çağrılmadı. Düzeltme: her adımda `backward()` öncesi sıfırla.
3. Belirti: gradyan yalnız bazı yollar için doğru (x.grad = 3, doğrusu 15). Neden: topolojik sıra yok. Düzeltme: DFS ile sırayı çıkar, tersten işle.

## Özet

- Her işlem yerel türevini kapanışında girdi gradyanına ekler (`+=`).
- `backward()` grafı topolojik sıranın tersiyle gezer.
- Her eğitim adımından önce gradyanlar sıfırlanır; yoksa ara düğümler de birikir (72).

## Kaynaklar

- [micrograd (Karpathy)](https://github.com/karpathy/micrograd): motorun özgün hâli.
- [Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html): ilk video, micrograd.
- [CMU 10-414/714 Deep Learning Systems](https://dlsyscourse.org/): otomatik türev dersleri.
- [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/): Bölüm 6.5, hesap grafı üzerinde geri yayılım.
- [Dive into Deep Learning](https://d2l.ai/): Automatic Differentiation alt bölümü.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): Bölüm 7, geri yayılımın türetilmesi.
- Tam kod ve ders metinleri: [ml-yol-haritasi deposu](https://github.com/rose-omer/ml-yol-haritasi), `asama-3/lessons/0004-…` ve `0005-…`.

---

## Yayımlamadan önce (yazının parçası değil)

1. Kendi cümlelerinle düzelt: kanca ve "Her sayı kendi dönüş yolunu taşır" bölümü. Kapanış (closure) anlatımını kendi benzetmenle yeniden yaz.
2. Kendi ölçümünü ekle: aynı graf için PyTorch'ta `retain_graph=True` çıktısının (32) ekran görüntüsü; ya da skaler motor ile PyTorch'un aynı ifadedeki süre farkı.
3. Kontrol et: depo bağlantısı `git remote`'tan alındı, dal adı yazılmadı. Derste "en çok 2×10⁻¹⁰" yazıyor, kodun çıktısı en çok 1,1×10⁻¹⁰; yazıda çıktıdaki sayılar var. Ölçümlerin CPU'da alındığını doğrula.
