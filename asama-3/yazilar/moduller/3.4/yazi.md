# Derin Öğrenme 3.4 — Eğitimi kararlı kılmak: ilklendirme, normalizasyon, artık bağlantı ve gradyan kırpma

Derin Öğrenme Türkçe · Aşama 3 · Ders 3.4 · Okuma süresi: yaklaşık 189 dk

**Bu dersin sonunda:**

- Derin ağda gradyanın neden katman sayısıyla üstel küçüldüğünü ya da büyüdüğünü Jacobian çarpımıyla gösterir, 50 katmanlı bir ağda aktivasyon ve gradyan istatistiklerini ölçersin.
- Xavier ve Kaiming ilklendirmelerini varyans korunumundan türetirsin ve çıkış katmanını başlangıç kaybı ln *C* olacak biçimde ayarlarsın.
- BatchNorm'un ileri ve geri geçişini hesap grafı üzerinden türetir, NumPy ile yazar, eğitim ile çıkarım farkını ve küçük batch'te neden bozulduğunu açıklarsın.
- BatchNorm, LayerNorm, InstanceNorm ve GroupNorm'un yalnız hangi eksenler üzerinden istatistik aldığıyla ayrıldığını gösterir; LayerNorm ve RMSNorm'u geri geçişiyle yazarsın.
- Artık bağlantıda gradyanın neden çarpım değil toplam olduğunu türetir, pre-norm ile post-norm farkını açıklarsın.
- Değere göre ve norma göre gradyan kırpmayı elle hesaplar, sıfırdan kodlar; kayıp NaN olduğunda ayıklama sırasını uygularsın.

## Bu derste

- Konu 1: Kaybolan ve patlayan gradyan
- Konu 2: İlklendirme: Xavier ve Kaiming
- Konu 3: Batch Normalization
- Konu 4: LayerNorm, GroupNorm ve RMSNorm
- Konu 5: Artık bağlantılar
- Konu 6: Gradyan kırpma

## Konu 1: Kaybolan ve patlayan gradyan

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 3.1).** Sigmoid fonksiyonunun türevi nedir ve en büyük değeri kaçtır?

**Soru 2 (Ders 3.2).** Vektör-Jacobian çarpımı (VJP) nedir? Jacobian matrisinin tamamı neden kurulmaz?

**Soru 3 (Ders 3.2).** Softmax ve çapraz entropi birleşince logit'lere gradyan nedir?

### Neden gerekli

Bir ağı 3 katmanla eğitmek kolaydır. 30 ya da 50 katmanı uygun ilklendirme ve normalizasyon olmadan eğitmeye çalıştığında kayıp çoğu zaman ya hiç düşmez ya da NaN olur. Bunun nedeni ağın kapasitesi değildir. Nedeni sinyalin kendisidir: ileri geçişte aktivasyonlar, geri geçişte gradyanlar katman katman çarpılır. Her çarpım sinyali biraz küçültür ya da büyütürse, 50 çarpımdan sonra sonuç sıfır ya da sonsuz olur.

- **Kaybolan gradyan (vanishing gradient):** ilk katmanlara gelen gradyan sıfıra yakındır. Bu katmanlar öğrenmez.
- **Patlayan gradyan (exploding gradient):** gradyan çok büyür. Adımlar dağıtır, kayıp NaN olur.

Modern ağlar bu sorunu ilklendirme (Konu 2), normalizasyon (Konu 3-4), artık bağlantı (Konu 5) ve gradyan kırpma (Konu 6) ile çözer. Çözümleri anlamak için önce sorunun matematiğini ve ölçümünü bilmek gerekir.

### Sezgi

Faiz hesabı gibi düşün. Her katman gradyanı bir sayıyla çarpar. Sayı 0,9 ise 50 katmanda 0,9⁵⁰ ≈ 0,005; 0,5 ise 0,5⁵⁰ ≈ 10⁻¹⁵; 1,1 ise 1,1⁵⁰ ≈ 117; 2 ise 2⁵⁰ ≈ 10¹⁵. Çarpan 1'den biraz ayrılsa bile derinlik hatayı üstel büyütür. Bu yüzden eğitilebilir derin ağ, her katmanda çarpanı 1'e çok yakın tutan bir ağdır.

![Jacobian çarpımı olarak gradyan akışı](gorsel/k1-sek-01.png)

*Şekil 1. Derin ağda gradyanın yolculuğu. Üst satırda ileri geçiş ve her adımın Jacobian'ı J\_l. Alt satırda (turuncu) geri geçiş: gradyan her katmanda J\_lᵀ ile çarpılır. Katman sayısı kadar çarpım vardır.*

Çarpanın ne olduğunu aşağıda hesaplayacağız. Önce en çok bilinen örnek: sigmoid. Türevi hiçbir yerde 0,25'i aşmaz.

![Sigmoid ve türevi](gorsel/k1-sek-02.png)

*Şekil 2. Sigmoid (mavi) ve türevi (turuncu). Türev z = 0'da en büyük değerine, 0,25'e ulaşır ve |z| büyüdükçe hızla sıfıra iner. Eğriler formülden hesaplandı.*

### Matematik: adım adım

#### 1. Gradyan bir Jacobian çarpımıdır

Tek bir örnek için *M* katmanlı ağı yaz. *h*₀ = *x* girdi. Her katmanda:

![Formül: z_l = W_l\,h_{l-1} + b_l, \qquad h_l = \varphi(z_l), \qquad l = 1,\dots,M](gorsel/k1-form-01.png)

*W*ₗ ağırlık matrisi, *b*ₗ sapma, *φ* eleman bazlı aktivasyon, *z*ₗ aktivasyondan önceki değerdir. Kayıp *L* son çıktıdan hesaplanır. Katman sayısı *M*, katman indisi *l* ile gösterilir; *L* yalnız kayıptır.

![Türetme kartı: 1. Gradyan bir Jacobian çarpımıdır](gorsel/k1-tur-01.png)

*Türetme kartı: Gradyan bir Jacobian çarpımıdır (adımlar numaralı).*

**Aynı matrisin tekrarı (Goodfellow ve ark., Bölüm 8.2.5).** Kitap sorunu en yalın hâliyle şöyle kurar: hesap grafında bir yol aynı *W* matrisiyle *t* kez çarpıyorsa sonuç *W*ᵗ ile çarpmaktır. *W* = *V* diag(*λ*) *V*⁻¹ özayrışımı varsa *W*ᵗ = *V* diag(*λ*)ᵗ *V*⁻¹ olur (Denklem 8.11). Mutlak değeri 1'den küçük özdeğerlerin bileşenleri kaybolur, 1'den büyük olanlarınki patlar. Burada *λ*, *W*'nin özdeğerleridir. Kitap iki noktayı vurgular. (1) Aynı *W*'nin her adımda tekrarlandığı yinelemeli ağlarda (RNN) sorun en ağırdır. (2) İleri beslemeli ağda her katmanın kendi *W*ₗ'si vardır; bu yüzden çok derin ileri beslemeli ağlar bile sorundan büyük ölçüde kaçınabilir (Sussillo, 2014). Bu dersin ölçümleri bunu doğrular: doğru ölçekli ilklendirmeyle (He) 50 katmanlı ağda gradyan korunur; yanlış ölçekle üstel olarak kaybolur ya da patlar. Kitap Bölüm 8.2.4'te ayrıca "uçurum" yapılarını anlatır: birçok büyük ağırlığın çarpımından doğan çok dik bölgeler. Uçurumun yüzünde gradyan adımı parametreleri çok uzağa fırlatır. Bu, patlayan gradyanın bir örneğidir; gradyan kırpma (Konu 6) bu yüzden kullanılır.

**Not.** Jacobian'ın normu en kötü yön için en büyük değeridir. Gradyan vektörü her zaman o yönde olmaz. Aşağıda gösterdiğimiz "tipik" büyüme/küçülme oranı, rastgele bir yön için ortalama oranı verir; bu, spektral normdan genellikle küçüktür. Üst sınır küçülmeyi kanıtlar; tipik oran gerçek davranışı verir.

> **Sonuç: Jacobian çarpımı.** `g_0 = J_1^T⋯J_M^T g_M` ve `‖g_0‖ ≤ ∏_l‖J_l‖_2‖g_M‖`, *J*ₗ = diag(*φ*′(*z*ₗ)) *W*ₗ. Katman sayısı çarpan sayısıdır; çarpan 1'den ayrıldıkça sonuç üstel büyür ya da küçülür.

#### 2. Sigmoid türevi en çok 0,25 ve sonucu

*σ*(*z*) = 1/(1 + *e*⁻ᶻ). Türevi hesapla:

![Türetme kartı: 2. Sigmoid türevi en çok 0,25 ve sonucu](gorsel/k1-tur-02.png)

*Türetme kartı: Sigmoid türevi en çok 0,25 ve sonucu (adımlar numaralı).*

Demek ki 0 < *σ*′(*z*) ≤ 0,25. Köşegen matrisin normu en büyük köşegen elemanıdır: ‖diag(*σ*′(*z*ₗ))‖₂ ≤ 0,25. Dolayısıyla

![Formül: \|J_l\|_2 \le 0{,}25\,\|W_l\|_2](gorsel/k1-form-02.png)

*n*×*n* boyutlu, elemanları ortalaması 0, varyansı 1/*n* olan rastgele bir matrisin en büyük tekil değeri *n* büyükken yaklaşık 2'dir. O zaman ‖*J*ₗ‖₂ ≤ 0,25·2 = 0,5 ve 50 katmanda 0,5⁵⁰ ≈ 8,9×10⁻¹⁶. Sigmoid ağının üst sınırı bu kadar küçüktür. ‖*J*ₗ‖ ancak ‖*W*ₗ‖₂ ≥ 4 olursa 1'i aşabilir; üstelik her birimin tam *z* = 0'da olması gerekir.

**Tipik oran sınırdan da küçüktür.** Rastgele bir vektör *v* için ‖*W*ᵀ*v*‖ ≈ ‖*v*‖ (ilklendirme varyansı 1/*n* ise; Konu 2'de gösteriyoruz). Yani *W* tipik bir yönde ölçeği değiştirmez; yalnız *σ*′ küçültür: katman başına yaklaşık 0,25. 49 katmanda 0,25⁴⁹ ≈ 3×10⁻³⁰. Kodun 3. bölümündeki ölçüm: katman başına 0,234 ve 49 katmanda 10⁻³¹ oranı. İlk katmanın gradyanı çıkıştakinden otuz küsur mertebe küçüktür.

> **Sonuç: sigmoid.** *σ*′ ≤ 0,25 olduğundan ‖*J*ₗ‖₂ ≤ 0,25‖*W*ₗ‖₂. Tipik katman çarpanı yaklaşık 0,25'tir. 50 katmanlı sigmoid ağında ilk katmanların gradyanı pratikte sıfırdır. Ayrıca sigmoid çıktısı sıfır merkezli değildir (Ders 3.1).

#### 3. Aktivasyon varyansı katmanlar boyunca

İleri geçişte *z*ₗ = *W*ₗ*h*ₗ₋₁. Elemanları ortalaması 0, varyansı `σ_w^2/n` olan bağımsız bir *W*ₗ için (ayrıntılı türetme Konu 2'de) her `z_(l,i)`'nin ikinci momenti:

![Formül: E[z_{l,i}^2] = \sigma_w^2\;\frac{1}{n}\sum_j E[h_{l-1,j}^2] = \sigma_w^2\,E[h_{l-1}^2]](gorsel/k1-form-03.png)

*n* genişlik, `σ_w^2/n` ağırlık varyansı. Toplam *n* terimdir ve 1/*n* ile çarpılır; sonuç ikinci momentin ortalamasıdır. ReLU için *h* = max(*z*, 0). *z* sıfır merkezli ve simetrik olduğundan *z*² kütlesinin yarısı *z* > 0 tarafındadır; bu yüzden *E*[*h*²] = (1/2)*E*[*z*²] (Konu 2'de tam türetme). Böylece

![Formül: E[z_l^2] = \frac{\sigma_w^2}{2}\,E[z_{l-1}^2] \quad\Longrightarrow\quad E[z_M^2] = \Bigl(\frac{\sigma_w^2}{2}\Bigr)^{M-1}E[z_1^2]](gorsel/k1-form-04.png)

Kritik değer `σ_w^2 = 2` (He ilklendirmesi, Konu 2). `σ_w = 1` için çarpan 1/2: standart sapma her katmanda 1/√2 ile çarpılır; 49 katmanda `2^(−24,5) = 4,2×10^(−8)`. `σ_w = 2` için çarpan 2: sapma her katmanda √2 ile çarpılır. Kod çıktısı bu sayıları verir: katman başına 0,7074 ve 1,4179. Aynı çarpan geri geçişte de görünür, çünkü *φ*′(*z*) ReLU'da 0 ya da 1'dir ve *E*[*φ*′(*z*)²] = 1/2 olur.

Genel olarak geri geçişte gradyan varyansı katman başına `χ = σ_w^2E[φ′(z)^2]` ile çarpılır (ağırlıkla türevin bağımsız olduğu varsayımıyla; bu bir yaklaşıklıktır). *χ* < 1: kaybolur. *χ* > 1: patlar. *χ* ≈ 1: sağlıklı.

![Tablo](gorsel/k1-tab-01.png)

Tablo kodun 3. bölümünün çıktısıdır (49 katman aralığında geometrik ortalama çarpan; genlik cinsinden). Tabloya göre tanh `σ_w = 1`'de kritik noktaya yakındır: aktivasyonlar ve gradyanlar yalnız polinom hızla küçülür. Bu, Xavier ilklendirmesinin tanh ağlarında iyi çalışmasının nedenidir (Konu 2).

![Katmana göre aktivasyon standart sapması](gorsel/k1-sek-03.png)

*Şekil 3. İleri geçişte aktivasyonun standart sapması (log ölçek). ReLU ve küçük σ\_w ile sapma üstel olarak sıfıra; σ\_w = 2 ile üstel olarak büyür. Sigmoid ve tanh (σ\_w = 3) sınırlı aralıkta kalır; çünkü çıktıları sınırlıdır.*

![Katmana göre gradyan büyüklüğü](gorsel/k1-sek-04.png)

*Şekil 4. 50 katmanlı MLP'de geri akan gradyanın katman başına büyüklüğü, çıkıştaki değere oranla (log ölçek; ölçümler koddaki `derin_mlp` ile). Sigmoid ve küçük ilklendirmeler girişe doğru onlarca mertebe küçülür. σ\_w = 2 (ReLU) ve σ\_w = 3 (tanh) büyür. He ilklendirmesi (düz yeşil) yaklaşık 1'de kalır.*

Tanh `σ_w = 3` satırına dikkat: aktivasyonlar sınırlıdır (|*h*| < 1), ama gradyan her katmanda 1,37 katına çıkar. Birimlerin yaklaşık %40'ı doygundur ve bu birimlerin türevi sıfıra yakındır. Geri kalan birimlerin türevi 1'e yakındır ve ağırlıklar büyük olduğu için Jacobian'ın normu yine 1'i aşar. Net sonucu çarpan *χ* belirler. Doygunluk tek başına "gradyan kaybolur" demek değildir. Ölçmeden tahmin etme.

#### 4. Teşhis: ne ölçülür?

Eğitim başlamadan önce (ve ilk 100 adımda) katman başına şunları kaydet:

![Tablo](gorsel/k1-tab-02.png)

**Histogram.** Sayıların yanında dağılımı da çiz. Şekil 5'te tanh aktivasyonları iki bozuk durumda: `σ_w = 0,5` iken katman ilerledikçe sıfıra yığılma; `σ_w = 3` iken ±1'e yapışma. Ortalama ve std tek başına bunu ayırt etmez; histogram ayırt eder.

![tanh aktivasyon histogramları](gorsel/k1-sek-05.png)

*Şekil 5. tanh aktivasyonlarının histogramı (21 kutu, her panelde ölçek aynı: en yüksek çubuk tüm birimlerin tamamı). Üst satır: σ\_w = 0,5. Giderek 0'a yığılır; katman 10 ve 50'de tüm birimler tek kutudadır. Alt satır: σ\_w = 3. İkinci ve üçüncü panelde birimlerin yaklaşık %55'i en uçtaki iki kutudadır (|*h*| > 0,97 ölçütüyle %40); yani ±1'e yapışmıştır (doygunluk).*

**Ağırlık gradyanını ölçerken dikkat.** Tek örnek için `||dL/dW_l||_F = ||h_(l-1)|| * ||delta_l||` olur (iki vektörün dış çarpımı). ReLU ve `σ_w = 1` ağında aktivasyon girişten çıkışa doğru küçülür; geri akan gradyan ise çıkıştan girişe doğru küçülür. İki etki ters yönde ve aynı hızdadır; çarpım katmanlar arasında neredeyse sabit kalır. Kod çıktısında ‖∂*L*/∂*W*ₗ‖ her katmanda yaklaşık 10⁻⁸ çıkar. Oysa RMS(∂*L*/∂*h*ₗ) 10⁻¹¹ ile 10⁻⁴ arasında değişir. Sonuç: *ağırlık gradyan normunun katmanlar arası sabit olması ağın sağlıklı olduğunu göstermez*. Aktivasyonu ve geri akan gradyanı ayrı ölç. Adam gibi eniyileyiciler adımı gradyan ölçeğine bölerek normalleştirir (Ders 3.3); bu, küçük gradyanlı ağırlıkların güncellenmesini kısmen kurtarır, ama ileri geçişte kaybolan sinyalin kendisini kurtarmaz.

#### 5. Çözüm aileleri: genel bakış

![Tablo](gorsel/k1-tab-03.png)

### Elle örnek: 3 katmanlı skaler sigmoid zinciri

Her katman tek skaler: *z*ₗ = *w* *h*ₗ₋₁, *h*ₗ = *σ*(*z*ₗ); *w* = 2 üç katmanda aynı; girdi *h*₀ = 0,5; kayıp *L* = *h*₃ (böylece ∂*L*/∂*h*₃ = 1). Sapma yok.

#### İleri geçiş

- *z*₁ = 2·0,5 = 1,000000; *h*₁ = *σ*(*z*₁) = 0,731059; *σ*′(*z*₁) = *h*₁(1 − *h*₁) = 0,196612.
- *z*₂ = 2·0,731059 = 1,462117; *h*₂ = 0,811856; *σ*′(*z*₂) = 0,152746.
- *z*₃ = 2·0,811856 = 1,623713; *h*₃ = 0,835306; *σ*′(*z*₃) = 0,137570.

#### Geri geçiş

- ∂*L*/∂*h*₃ = 1. ∂*L*/∂*z*₃ = 1·*σ*′(*z*₃) = 0,137570. ∂*L*/∂*h*₂ = *w*·0,137570 = 0,275139.
- ∂*L*/∂*z*₂ = 0,275139·0,152746 = 0,042026. ∂*L*/∂*h*₁ = 2·0,042026 = 0,084053.
- ∂*L*/∂*z*₁ = 0,084053·0,196612 = 0,016526. ∂*L*/∂*h*₀ = 2·0,016526 = 0,033051.

#### Ağırlık gradyanları (∂*L*/∂*w*ₗ = ∂*L*/∂*z*ₗ·*h*ₗ₋₁; üç katman ayrı *w*)

- Son katman: 0,137570·*h*₂ = 0,137570·0,811856 = 0,111687.
- Orta katman: 0,042026·0,731059 = 0,030724.
- İlk katman: 0,016526·0,5 = 0,008263.

**Okuma.** Yalnız üç katmanda bile ilk katmanın ağırlık gradyanı sonuncununkinden 13,5 kat küçük. Gradyan her katmanda *w*·*σ*′(*z*) ≈ 2·0,15–0,2 ≈ 0,3–0,4 ile çarpılıyor. ∂*L*/∂*h*₀ = 0,033051, üst sınır (0,25·2)³ = 0,125'in altında. Katman sayısını 50 yaparsan çarpım 10⁻²⁰ altına iner.

### Kod: sıfırdan

Dosya 50 katmanlı, genişliği 100 olan bir MLP'yi NumPy ile kurar; ileri ve geri geçişi elle yazar (Ders 3.2'deki gibi). Yedi farklı ilklendirme ve aktivasyon için katman başına aktivasyon std'sini, gradyan büyüklüğünü ve doygunluğu ölçer. Kod bu makinede çalıştırıldı ve bir saniyede biter.

```
import numpy as np

# ---------- etkinleştirme fonksiyonları: (ileri, türev) ; türev h = phi(z) üzerinden hesaplanır ----------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

ETKIN = {
    "sigmoid": (sigmoid, lambda z, h: h * (1 - h)),                    # sigma' = sigma (1 - sigma)
    "tanh":    (np.tanh, lambda z, h: 1 - h * h),                      # tanh' = 1 - tanh^2
    "relu":    (lambda z: np.maximum(z, 0.0), lambda z, h: (z > 0).astype(float)),
}


def derin_mlp(etkin, std_carpani, katman=50, n=100, batch=256, sinif=10, seed=0):
    """katman gizli katmanlı (genişlik n) MLP kurar; W ~ N(0, (std_carpani^2) / n).
    Döndürür: aktivasyon std'leri, gradyan normları (her katman), son kayıp."""
    rng = np.random.default_rng(seed)
    f, df = ETKIN[etkin]
    X = rng.normal(size=(batch, n))                                    # girdi: N(0, 1)
    y = rng.integers(0, sinif, batch)                                  # rastgele etiketler
    W = [rng.normal(size=(n, n)) * std_carpani / np.sqrt(n) for _ in range(katman)]
    Wc = rng.normal(size=(n, sinif)) * std_carpani / np.sqrt(n)        # çıkış katmanı

    # --- ileri geçiş: her katmanın girdisini ve çıktısını sakla ---
    H = [X]; Z = []
    for Wl in W:
        z = H[-1] @ Wl                                                 # (batch, n)
        Z.append(z); H.append(f(z))
    logit = H[-1] @ Wc
    logit = logit - logit.max(1, keepdims=True)                        # kararlı softmax
    p = np.exp(logit); p /= p.sum(1, keepdims=True)
    kayip = -np.log(p[np.arange(batch), y] + 1e-300).mean()

    # --- geri geçiş: dL/dz = (p - y) / batch  (Ders 7) ---
    dz = p.copy(); dz[np.arange(batch), y] -= 1; dz /= batch
    g = dz @ Wc.T                                                      # dL/dh_katman
    gW = [None] * katman; gH = [None] * katman
    for l in range(katman - 1, -1, -1):
        gH[l] = g                                                      # dL/dh_(l+1)
        dzl = g * df(Z[l], H[l + 1])                                   # dL/dz = dL/dh * phi'(z)
        gW[l] = H[l].T @ dzl                                           # dL/dW_l
        g = dzl @ W[l].T                                               # bir alt katmana
    akt_std = np.array([H[l + 1].std() for l in range(katman)])
    grad_rms = np.array([np.sqrt((gH[l] ** 2).mean()) for l in range(katman)])
    gradW_norm = np.array([np.linalg.norm(gW[l]) for l in range(katman)])
    doygun = np.array([np.mean(np.abs(H[l + 1]) > 0.97) for l in range(katman)])   # tanh için
    return dict(akt_std=akt_std, grad_rms=grad_rms, gradW=gradW_norm, doygun=doygun, kayip=kayip, H=H)


KONFIG = [
    ("sigmoid, std 1/sqrt(n)", "sigmoid", 1.0),
    ("tanh,    std 1/sqrt(n)", "tanh", 1.0),
    ("tanh,    std 0.5/sqrt(n)", "tanh", 0.5),
    ("tanh,    std 3/sqrt(n)", "tanh", 3.0),
    ("relu,    std 1/sqrt(n)", "relu", 1.0),
    ("relu,    std sqrt(2)/sqrt(n) (He)", "relu", np.sqrt(2.0)),
    ("relu,    std 2/sqrt(n)", "relu", 2.0),
]


if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True)

    print("=== 1. Elle örnek: 3 katmanlı skaler sigmoid zinciri (w = 2, h0 = 0.5, L = h3) ===")
    w, h0 = 2.0, 0.5
    h = [h0]; z = []
    for _ in range(3):
        z.append(w * h[-1]); h.append(sigmoid(z[-1]))
    d = [hh * (1 - hh) for hh in h[1:]]                                # sigma'(z_l)
    gh = [0.0, 0.0, 0.0, 1.0]                                          # dL/dh3 = 1
    gz = [0.0, 0.0, 0.0]
    for l in (3, 2, 1):
        gz[l - 1] = gh[l] * d[l - 1]                                   # dL/dz_l
        gh[l - 1] = w * gz[l - 1]                                      # dL/dh_(l-1)
    for l in (1, 2, 3):
        print(f"l={l}: z={z[l-1]:.6f}  h={h[l]:.6f}  sigma'={d[l-1]:.6f}  dL/dz={gz[l-1]:.6f}  dL/dh_(l-1)={gh[l-1]:.6f}")
    print(f"dL/dw_1 (w1 tek başına) = dL/dz1 * h0 = {gz[0] * h0:.6f}")
    print(f"dL/dh3 = 1 iken dL/dh0 = {gh[0]:.6f};  üst sınır (0.25*|w|)^3 = {(0.25 * abs(w)) ** 3:.6f}")

    print("\n=== 2. Sigmoid türevinin en büyük değeri ===")
    zz = np.linspace(-10, 10, 200001)
    print("max sigma'(z) =", (sigmoid(zz) * (1 - sigmoid(zz))).max(), " (z = 0'da)")

    print("\n=== 3. 50 katmanlı MLP (n = 100, batch = 256): katman başına ölçümler ===")
    sonuc = {}
    for ad, e, c in KONFIG:
        s = derin_mlp(e, c)
        sonuc[ad] = s
    secim = [0, 4, 9, 19, 29, 39, 49]                                   # katman 1, 5, 10, 20, 30, 40, 50
    print("\nAktivasyon standart sapması (katman 1, 5, 10, 20, 30, 40, 50):")
    for ad, _, _ in KONFIG:
        print(f"{ad:32s}", " ".join(f"{v:9.2e}" for v in sonuc[ad]["akt_std"][secim]))
    print("\nGeri akan gradyan RMS(dL/dh_l) (aynı katmanlar; katman 50 çıkışa en yakın):")
    for ad, _, _ in KONFIG:
        print(f"{ad:32s}", " ".join(f"{v:9.2e}" for v in sonuc[ad]["grad_rms"][secim]))
    print("\nOran RMS(dL/dh_1) / RMS(dL/dh_50) ve katman başına geometrik oran (49 adım):")
    for ad, _, _ in KONFIG:
        g = sonuc[ad]["grad_rms"]
        print(f"{ad:32s}  oran = {g[0] / g[-1]:9.2e}   katman başına = {(g[0] / g[-1]) ** (1 / 49):.4f}")
    print("\nW gradyanının normu ||dL/dW_l|| = ||h_(l-1)|| * ||delta_l|| (aktivasyon ölçeğini de taşır):")
    for ad, _, _ in KONFIG:
        print(f"{ad:32s}", " ".join(f"{v:9.2e}" for v in sonuc[ad]["gradW"][secim]))
    print("\nSon kayıp (log 10 =", round(np.log(10), 4), "):")
    for ad, _, _ in KONFIG:
        print(f"{ad:32s}", f"{sonuc[ad]['kayip']:.4g}")

    print("\n=== 4. Doygunluk (tanh): |h| > 0.97 olan birimlerin oranı ===")
    for ad in ["tanh,    std 1/sqrt(n)", "tanh,    std 0.5/sqrt(n)", "tanh,    std 3/sqrt(n)"]:
        o = sonuc[ad]["doygun"]
        print(f"{ad:32s} katman 1: {o[0]:.3f}   katman 10: {o[9]:.3f}   katman 50: {o[49]:.3f}")

    print("\n=== 5. ReLU: ölü birim oranı (h = 0) ve kuram ===")
    for ad in ["relu,    std 1/sqrt(n)", "relu,    std sqrt(2)/sqrt(n) (He)"]:
        H = sonuc[ad]["H"]
        print(f"{ad:32s} katman 10'da h=0 oranı = {np.mean(H[10] == 0):.3f}")
    print("kuram: ReLU, std 1/sqrt(n) -> varyans her katmanda 1/2; 49 katman sonra std oranı =", 2 ** -24.5)
```

Beklenen çıktı (gerçek çıktı):

```
=== 1. Elle örnek: 3 katmanlı skaler sigmoid zinciri (w = 2, h0 = 0.5, L = h3) ===
l=1: z=1.000000  h=0.731059  sigma'=0.196612  dL/dz=0.016526  dL/dh_(l-1)=0.033051
l=2: z=1.462117  h=0.811856  sigma'=0.152746  dL/dz=0.042026  dL/dh_(l-1)=0.084053
l=3: z=1.623713  h=0.835306  sigma'=0.137570  dL/dz=0.137570  dL/dh_(l-1)=0.275139
dL/dw_1 (w1 tek başına) = dL/dz1 * h0 = 0.008263
dL/dh3 = 1 iken dL/dh0 = 0.033051;  üst sınır (0.25*|w|)^3 = 0.125000

=== 2. Sigmoid türevinin en büyük değeri ===
max sigma'(z) = 0.25  (z = 0'da)

=== 3. 50 katmanlı MLP (n = 100, batch = 256): katman başına ölçümler ===

Aktivasyon standart sapması (katman 1, 5, 10, 20, 30, 40, 50):
sigmoid, std 1/sqrt(n)            2.08e-01  1.17e-01  1.19e-01  1.04e-01  1.21e-01  1.30e-01  1.16e-01
tanh,    std 1/sqrt(n)            6.26e-01  3.17e-01  2.20e-01  1.49e-01  1.21e-01  9.73e-02  8.04e-02
tanh,    std 0.5/sqrt(n)          4.16e-01  2.42e-02  7.38e-04  6.57e-07  6.33e-10  5.83e-13  5.24e-16
tanh,    std 3/sqrt(n)            8.60e-01  8.37e-01  8.36e-01  8.35e-01  8.39e-01  8.39e-01  8.37e-01
relu,    std 1/sqrt(n)            5.91e-01  1.32e-01  1.68e-02  5.46e-04  1.11e-05  3.78e-07  1.61e-08
relu,    std sqrt(2)/sqrt(n) (He)  8.36e-01  7.47e-01  5.39e-01  5.59e-01  3.64e-01  3.96e-01  5.41e-01
relu,    std 2/sqrt(n)            1.18e+00  4.23e+00  1.72e+01  5.73e+02  1.19e+04  4.15e+05  1.82e+07

Geri akan gradyan RMS(dL/dh_l) (aynı katmanlar; katman 50 çıkışa en yakın):
sigmoid, std 1/sqrt(n)            5.05e-35  1.98e-32  3.01e-29  5.65e-23  1.15e-16  2.10e-10  3.94e-04
tanh,    std 1/sqrt(n)            6.45e-05  1.30e-04  1.88e-04  2.60e-04  4.02e-04  3.89e-04  3.88e-04
tanh,    std 0.5/sqrt(n)          2.71e-19  5.17e-18  1.73e-16  1.83e-13  2.41e-10  2.10e-07  1.94e-04
tanh,    std 3/sqrt(n)            5.95e+03  1.73e+03  4.10e+02  1.67e+01  7.07e-01  3.09e-02  1.39e-03
relu,    std 1/sqrt(n)            1.67e-11  7.05e-11  3.83e-10  1.02e-08  3.67e-07  1.18e-05  3.87e-04
relu,    std sqrt(2)/sqrt(n) (He)  6.35e-04  6.57e-04  6.16e-04  5.06e-04  5.63e-04  5.59e-04  5.60e-04
relu,    std 2/sqrt(n)            3.05e+04  7.83e+03  1.29e+03  3.26e+01  1.07e+00  3.14e-02  1.13e-03

Oran RMS(dL/dh_1) / RMS(dL/dh_50) ve katman başına geometrik oran (49 adım):
sigmoid, std 1/sqrt(n)            oran =  1.28e-31   katman başına = 0.2342
tanh,    std 1/sqrt(n)            oran =  1.66e-01   katman başına = 0.9641
tanh,    std 0.5/sqrt(n)          oran =  1.40e-15   katman başına = 0.4976
tanh,    std 3/sqrt(n)            oran =  4.27e+06   katman başına = 1.3656
relu,    std 1/sqrt(n)            oran =  4.30e-08   katman başına = 0.7074
relu,    std sqrt(2)/sqrt(n) (He)  oran =  1.13e+00   katman başına = 1.0026
relu,    std 2/sqrt(n)            oran =  2.69e+07   katman başına = 1.4179

W gradyanının normu ||dL/dW_l|| = ||h_(l-1)|| * ||delta_l|| (aktivasyon ölçeğini de taşır):
sigmoid, std 1/sqrt(n)            1.62e-32  8.24e-30  1.41e-26  2.65e-20  6.23e-14  1.12e-07  2.25e-01
tanh,    std 1/sqrt(n)            6.87e-02  6.28e-02  6.28e-02  7.14e-02  8.60e-02  5.68e-02  5.12e-02
tanh,    std 0.5/sqrt(n)          3.47e-16  3.64e-16  3.87e-16  4.19e-16  4.14e-16  2.99e-16  2.94e-16
tanh,    std 3/sqrt(n)            3.92e+06  1.07e+06  2.61e+05  1.05e+04  4.27e+02  1.92e+01  9.51e-01
relu,    std 1/sqrt(n)            1.87e-08  1.65e-08  1.18e-08  8.53e-09  6.17e-09  7.75e-09  1.08e-08
relu,    std sqrt(2)/sqrt(n) (He)  7.22e-01  9.27e-01  1.02e+00  1.14e+00  9.89e-01  1.09e+00  1.47e+00
relu,    std 2/sqrt(n)            3.48e+07  6.32e+07  8.63e+07  1.05e+08  8.19e+07  7.85e+07  2.37e+08

Son kayıp (log 10 = 2.3026 ):
sigmoid, std 1/sqrt(n)           2.415
tanh,    std 1/sqrt(n)           2.307
tanh,    std 0.5/sqrt(n)         2.303
tanh,    std 3/sqrt(n)           4.479
relu,    std 1/sqrt(n)           2.303
relu,    std sqrt(2)/sqrt(n) (He) 2.526
relu,    std 2/sqrt(n)           623.3

=== 4. Doygunluk (tanh): |h| > 0.97 olan birimlerin oranı ===
tanh,    std 1/sqrt(n)           katman 1: 0.039   katman 10: 0.000   katman 50: 0.000
tanh,    std 0.5/sqrt(n)         katman 1: 0.000   katman 10: 0.000   katman 50: 0.000
tanh,    std 3/sqrt(n)           katman 1: 0.480   katman 10: 0.405   katman 50: 0.400

=== 5. ReLU: ölü birim oranı (h = 0) ve kuram ===
relu,    std 1/sqrt(n)           katman 10'da h=0 oranı = 0.468
relu,    std sqrt(2)/sqrt(n) (He) katman 10'da h=0 oranı = 0.468
kuram: ReLU, std 1/sqrt(n) -> varyans her katmanda 1/2; 49 katman sonra std oranı = 4.2146848510894035e-08
```

Çıktıyı oku.

- **1. bölüm** elle örnekle birebir aynıdır.
- **2. bölüm:** sigmoid türevinin en büyük değeri tam 0,25.
- **Aktivasyon tablosu:** ReLU `σ_w = 1` katman 1'de 0,59, katman 50'de 1,6×10⁻⁸. He ilklendirmesi 0,36–0,84 arasında kalır. `σ_w = 2` ile 1,8×10⁷'ye çıkar.
- **Gradyan tabloları:** sigmoid girişe doğru 10⁻³⁵'e iner. ReLU `σ_w = 1` ve tanh `σ_w = 0,5` kaybolur. ReLU `σ_w = 2` ve tanh `σ_w = 3` patlar. He ilklendirmesi ve tanh `σ_w = 1` kararlıdır.
- **Son kayıp:** kayıp ln 10 = 2,30'dan ne kadar uzaksa ağın çıkışı o kadar bozuktur. ReLU `σ_w = 2` için 623'tür: çıkış büyük, softmax doygun. He için 2,53: çıkış katmanı da √2 ile ilklendirildiği için hafif yüksek (Konu 2'de çıkış katmanı).
- **4. bölüm:** tanh `σ_w = 3` birimlerinin %40–48'i |*h*| > 0,97'de.
- **5. bölüm:** ReLU katmanında birimlerin yaklaşık %47'si sıfır.

**PyTorch ile aynı teşhis.** Bu makinede çalıştırıldı (PyTorch 2.15, CPU). `model` bir `nn.Sequential` ve ileri geçiş kancalar kaydedildikten *sonra* çalışmalıdır.

```
import torch

istat = {}
def kanca(ad):
    def f(modul, girdi, cikti):
        istat[ad] = dict(ort=cikti.mean().item(), std=cikti.std().item(),
                         sifir=(cikti == 0).float().mean().item())
    return f

for ad, m in model.named_modules():
    if isinstance(m, (torch.nn.ReLU, torch.nn.Tanh)):
        m.register_forward_hook(kanca(ad))           # ileri geçişte aktivasyon istatistiği

loss = torch.nn.functional.cross_entropy(model(x), y)   # ileri geçiş: kancalar burada çalışır
loss.backward()
for ad, p in model.named_parameters():
    if p.grad is not None:
        print(ad, "grad normu:", p.grad.norm().item(),
              "grad/ağırlık:", (p.grad.norm() / p.norm()).item())
```

Doğrulama: 50 katmanlı `Linear(100, 100, bias=False)` + `ReLU` ağı (ağırlık std √2/√(100)) ile 50 kanca çalıştı. Katman 2'nin aktivasyonunda sıfır oranı 0,477 çıktı (kuram: yaklaşık 0,5). Ayrıca dersteki elle yazılmış geri geçiş, `torch.autograd` ile (10 katman; ReLU, tanh, sigmoid) karşılaştırıldı: kayıp ve her katmanın ‖∂*L*/∂*W*ₗ‖ ile RMS(∂*L*/∂*h*ₗ) değerleri 10⁻¹⁵ bağıl hata içinde aynı.

### Sık yapılan hatalar

**Hata 1: "Gradyan normları katmanlarda aynı, sorun yok".** Belirti: ağırlık gradyanı normları katmanlar arası eşit, ama kayıp düşmüyor. Neden: ağırlık gradyanı ‖*h*ₗ₋₁‖·‖*δ*ₗ‖ çarpımıdır; ikisi ters yönde üstel değişebilir. Düzeltme: aktivasyon std'sini ve RMS(∂*L*/∂*h*ₗ)'yi ayrıca ölç.

**Hata 2: Yalnız kayıp değerine bakmak.** Belirti: kayıp ln *C* civarında takılı. Neden: kaybolan sinyal; ağ her girdiye aynı çıktıyı veriyor. Düzeltme: ilk adımdan önce katman istatistiklerini yazdır.

**Hata 3: Kırpmanın kaybolmayı da çözdüğünü sanmak.** Belirti: gradyan kırpma açık, ilk katmanlar hâlâ öğrenmiyor. Neden: kırpma yalnız üst sınır koyar; küçük gradyanı büyütmez. Düzeltme: ilklendirme, normalizasyon ya da artık bağlantı (Konu 2-5).

**Hata 4: Her doygunluğu kaybolan gradyan sanmak.** Belirti: tanh çıktıları ±1'de ama gradyan patlıyor. Neden: doygun birimlerin türevi 0'dır, ama net çarpan *χ* başka birimlerle belirlenir. Düzeltme: gradyan büyüklüğünü ölç; tahmin etme.

**Hata 5: float16'da küçük gradyanı kaybetmek.** Belirti: gradyanlar tam 0 çıkıyor. Neden: float16'da 6×10⁻⁸'den küçük sayılar 0 olur (Ders 3.6). Düzeltme: kayıp ölçekleme.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 20 katmanlı sigmoid ağında her *W*ₗ için ‖*W*ₗ‖₂ ≤ 2. Girişe taşınırken gradyan normu için üst sınır çarpanı (∏ ‖*J*ₗ‖₂) yaklaşık kaçtır?

a) 10⁻³ civarı (0,25⁵ gibi, yalnız 5 katman sayılmış)

b) 10⁻¹² civarı (0,25²⁰, matris normu 1 sayılmış)

c) 10⁻⁶ civarı (0,5²⁰ ≈ 9,5×10⁻⁷)

d) 0,1 civarı (0,5³ gibi, yalnız 3 katman sayılmış)

**Soru 2.** ReLU ağı, ağırlıklar *N*(0,1/*n*) (yani `σ_w = 1`). Her katmanda aktivasyon *varyansı* yarıya iniyor. 30 katman sonra aktivasyon *standart sapması* girişe göre yaklaşık kaç katına iner?

a) 3×10⁻⁵ (2⁻¹⁵; çünkü √(1/2)³⁰)

b) 10⁻⁹ (0,5³⁰; varyans oranı std'ye sayılmış)

c) 0,5 (yarıya iner, katman sayısı etkilemez)

d) 10⁻² (0,5⁷; yaklaşık, hesapsız)

**Soru 3.** Bir tanh ağında aktivasyon histogramı katman 10 ve sonrasında −1 ve +1'de iki tepe yapıyor. En olası neden hangisidir?

a) Ağırlıklar çok küçük; *z* sıfıra yakın ve tanh doğrusal

b) Öğrenme oranı fazla büyük; bu yüzden aktivasyonlar zıplıyor

c) Girdi normalleştirilmediği için ilk katman doygun kalıyor

d) Ağırlıklar çok büyük; *z* büyük, tanh ±1'de doyuyor

**Soru 4.** ReLU ağında `σ_w = 2` (*W* ∼ *N*(0, 4/*n*)). Aktivasyon varyansı her katmanda 2 katına çıkıyor. 20 katman sonra standart sapma yaklaşık kaç katına çıkar?

a) 10⁶ (2²⁰; varyans oranı std'ye sayılmış)

b) 10³ (2¹⁰ = 1024)

c) 40 (2·20; doğrusal büyüme)

d) 1,4 (tek katmandaki √2 kadar)

**Soru 5.** 50 katmanda her ‖*J*ₗ‖₂ = 1,1 ölçüldü (1,1⁵⁰ ≈ 117). Girişe gelen gradyan normu için hangisi doğrudur?

a) Gradyan kesinlikle 117 kat büyür; norm eşitlik verir

b) Gradyan kaybolur; çünkü 1,1'in çarpımı küçük sayıdır

c) En çok 117 kat büyüyebilir; büyüme garanti değildir

d) Hiç değişmez; çünkü 1,1 sayısı 1'e çok yakındır

### Kendin yap

1. **Kaynağa bakmadan yaz.** Elle örnekteki skaler zinciri kodla yaz (ileri geçiş, geri geçiş). Katman sayısını 3'ten 30'a çıkar ve ∂*L*/∂*h*₀'ı yazdır. Beklenen: 3 katmanda 0,033, 30 katmanda yaklaşık 8×10⁻¹⁸.
2. **Bozup ölç.** Dersin MLP'sinde ReLU yerine GELU kullan (formülü Ders 3.1'den al); aynı yedi ilklendirmeyi dene. Hangisi He ilklendirmesiyle kararlı kalıyor? Aktivasyon ve gradyan eğrilerini çiz. Ek olarak sapma terimi ekle ve *b* = 0,1 ile ilklendir: aktivasyon std'si nasıl değişiyor?
3. **Medium yazısı.** Başlık: "50 katmanlı ağda sinyal nasıl ölür? Jacobian çarpımını ölçerek öğrenmek". Üç şekil fikri: (1) Şekil 1 gibi Jacobian zinciri ve geri akış; (2) yedi yapılandırma için katman başına gradyan eğrileri (log ölçek); (3) tanh histogramları, `σ_w` küçük ve büyük için.

## Konu 2: İlklendirme: Xavier ve Kaiming

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 1).** Derin ağda gradyanın katman başına çarpanı nedir? Hangi koşulda sinyal ne kaybolur ne patlar?

**Soru 2 (Ders 3.1).** *Y* = *XW*ᵀ + *b* doğrusal katmanında *W*'nin şekli nedir? *n*ᵢₙ ve *n*ₒᵤₜ hangi eksendir?

**Soru 3 (Ders 3.1).** Çapraz entropi `−ln p_y`'dir. *C* sınıf ve tahmin düzgün (`p_c = 1/C`) ise kayıp kaçtır?

### Neden gerekli

Eğitim başlamadan önce ağırlıklara bir değer vermek zorundasın. Üç yanlış seçim eğitimi baştan bozar.

- **Hepsi sıfır (ya da hepsi aynı).** Bütün gizli birimler aynı şeyi hesaplar ve hep aynı gradyanı alır. Ağ bir tek birimdir. ReLU ya da tanh ile sıfır ilklendirmede ağırlıklara hiç gradyan akmaz (Bölüm 1).
- **Çok küçük.** Her katmanda sinyal küçülür. Şekil 1'de std = 0,01 ile 50. katmanda aktivasyon 10⁻⁴⁸. Gradyan da aynı yoldan küçülür (Konu 1).
- **Çok büyük.** Sinyal büyür (ReLU) ya da doyar (tanh/sigmoid). Kayıp ilk adımda yüzlerce olabilir.

Doğru ölçek, ağın genişliğine bağlıdır: katmana ne kadar çok girdi geliyorsa, her ağırlık o kadar küçük olmalıdır. Bu dersin sorusu: ağırlık varyansı tam olarak ne olmalı?

### Sezgi

Her çıktı birimi *n*ᵢₙ terimin toplamıdır: *y* = Σᵢ *w*ᵢ*x*ᵢ. Bağımsız, sıfır ortalamalı terimlerin toplamında varyanslar toplanır. *n*ᵢₙ terim varyansı *n*ᵢₙ kat büyütür. Büyütmeyi geri almak için her ağırlığın varyansını 1/*n*ᵢₙ ile ölçekle. ReLU yarıyı sıfırladığı için ikinci momenti yarıya düşürür; telafi için varyansı 2 ile çarp. Bütün ilklendirme ailesi bu iki cümledir.

![ReLU ağında ilklendirmeye göre aktivasyon std'si](gorsel/k2-sek-01.png)

*Şekil 1. 50 katmanlı ReLU ağında (genişlik 256) aktivasyonun standart sapması, farklı ilklendirmelerle (log ölçek; koddaki `ileri_std` ile ölçüldü). Yalnız Kaiming yaklaşık 1 mertebesinde kalır. PyTorch varsayılanı ve LeCun/Xavier üstel olarak küçülür; std = 0,2 üstel olarak büyür.*

Şekil 1'i oku. Kaiming dışında hiçbir ilklendirme 50 katmanda sinyali korumaz. LeCun ve Xavier, ReLU için varyansı katman başına yarıya indirir (türetmesi aşağıda). PyTorch'un `nn.Linear` varsayılanı daha da küçüktür (varyansı Kaiming'inkinin altıda biri).

### Matematik: adım adım

#### 1. Sıfır ilklendirme ve simetri

İki katmanlı ağ: *z*₁ = *W*₁*x* + *b*₁, *h* = *φ*(*z*₁), *z*₂ = *W*₂*h* + *b*₂, kayıp *L*. *g*₂ = ∂*L*/∂*z*₂ çıkış gradyanı olsun.

**Durum A: *W*₁ = 0, *W*₂ = 0, *b*₁ = 0 (ReLU ya da tanh).**

![Türetme kartı: 1. Sıfır ilklendirme ve simetri](gorsel/k2-tur-01.png)

*Türetme kartı: Sıfır ilklendirme ve simetri (adımlar numaralı).*

**Durum B: bütün *W*₁ elemanları *c*₁, bütün *W*₂ elemanları *c*₂ (sıfırdan farklı).**

![Türetme kartı: 1. Sıfır ilklendirme ve simetri](gorsel/k2-tur-02.png)

*Türetme kartı: Sıfır ilklendirme ve simetri (adımlar numaralı).*

İki durumda da gizli katman bir birimden fazla bilgi taşımaz. Çözüm: ağırlıkları *rastgele* seç. Rastgelelik simetriyi bozar. Kodun 8. bölümü bunu ölçer: sıfır ilklendirmede kayıp ln 2 = 0,693'te takılır (yalnız çıkış sapması öğrendi), sabit ilklendirmede *W*₁ satırları arası fark tam 0'dır.

![Eş ilklendirmede simetri](gorsel/k2-sek-02.png)

*Şekil 2. Simetri. Aynı ilk değerli ağırlıklarla üç gizli birim aynı hesabı yapar; geri geçişte de aynı gradyanı alırlar. Güncelleme sonrası yine eştirler. Ağ pratikte tek gizli birimdir.*

#### 2. Varyans korunumu: bir katmanın varyansı

Bir çıktı birimini al: `y = Σ_(i=1)^(n_in) w_i x_i` (sapma *b* = 0). Varsayımları baştan yaz:

- **V1.** *w*ᵢ bağımsız ve aynı dağılımlı; *E*[*w*ᵢ] = 0, `Var(w_i) = σ_w^2`. (İlklendirme böyle seçilir; bu varsayım bizim elimizde.)
- **V2.** *w* girdi *x*'ten bağımsızdır. (Ağırlıklar veriye bakmadan çekilir. Katman *l*'nin girdisi önceki katmanların ağırlıklarına bağlıdır, ama katman *l*'nin kendi ağırlıklarına bağlı değildir.)
- **V3.** *E*[*x*ᵢ²] = *q* bütün *i* için aynı. (Yaklaşıktır; genişlik büyükse ortalama değer işe yarar.)

*x*ᵢ'lerin birbirinden bağımsız olması *gerekmez*. Türetme:

![Türetme kartı: 2. Varyans korunumu: bir katmanın varyansı](gorsel/k2-tur-03.png)

*Türetme kartı: Varyans korunumu: bir katmanın varyansı (adımlar numaralı, sonuç kutusu en altta).*

#### 3. Xavier / Glorot: tanh ve doğrusal ağlar için

**İleri koşul.** Aktivasyon sıfır civarında doğrusal ise (tanh *z* ≈ *z*, ya da hiç aktivasyon yok) *E*[*x*²] = Var(*z*ₗ₋₁). İstek: Var(*z*ₗ) = Var(*z*ₗ₋₁). Bölüm 2'den:

![Formül: n_{in}\,\sigma_w^2 = 1 \quad\Longrightarrow\quad \sigma_w^2 = \frac{1}{n_{in}}](gorsel/k2-form-01.png)

Buna LeCun ilklendirmesi denir.

**Geri koşul.** Gradyan `g_in,j = dL/dx_j = sum_{k=1..n_out} W_kj * delta_k`. Burada *δ*ₖ = ∂*L*/∂*z*ₖ. *W*ₖⱼ ve *δ* bağımsız (aynı varsayımlar; ağırlık gradyanla bağımsız kabul edilir; bu bir yaklaşıklıktır). Bölüm 2'deki adımlar bu kez *n*ₒᵤₜ terim için aynen geçerlidir:

![Formül: \mathrm{Var}(g_{in}) = n_{out}\,\sigma_w^2\,E[\delta^2]](gorsel/k2-form-02.png)

Doğrusal durumda *δ* = *g*ₒᵤₜ, yani `Var(g_in) = n_out σ_w^2Var(g_out)`. Gradyan varyansını korumak için:

![Formül: n_{out}\,\sigma_w^2 = 1 \quad\Longrightarrow\quad \sigma_w^2 = \frac{1}{n_{out}}](gorsel/k2-form-03.png)

**Makaledeki varsayımlar.** Glorot ve Bengio (2010, Bölüm 4.2.1) türetmeyi şu varsayımlarla yapar: aktivasyon simetriktir ve sıfırda türevi 1'dir (*f*′(0) = 1); ilklendirmede ağ doğrusal bölgededir (*f*′(*s*) ≈ 1); ağırlıklar bağımsız çekilir; girdi özelliklerinin varyansı aynıdır. İleri koşul makalede *n*ᵢ Var[*W*ⁱ] = 1 (Denklem 10), geri koşul *n*ᵢ₊₁ Var[*W*ⁱ] = 1 (Denklem 11) olarak yazılır; *n*ᵢ katman *i*'nin genişliğidir.

**Uzlaşma.** *n*ᵢₙ ≠ *n*ₒᵤₜ ise iki koşul birlikte sağlanamaz. Glorot ve Bengio ikisinin ortasını seçti (Denklem 12):

![Formül: \sigma_w^2 = \frac{2}{n_{in} + n_{out}}](gorsel/k2-form-04.png)

Bu, iki koşulun uyumlu (harmonik) ortalamasıdır. *a* = 1/*n*ᵢₙ ve *b* = 1/*n*ₒᵤₜ için 2*ab*/(*a* + *b*) = (2/(*n*ᵢₙ*n*ₒᵤₜ))/((*n*ᵢₙ + *n*ₒᵤₜ)/(*n*ᵢₙ*n*ₒᵤₜ)) = 2/(*n*ᵢₙ + *n*ₒᵤₜ). Eşdeğer yorum: `1/σ_w^2`, *n*ᵢₙ ile *n*ₒᵤₜ'un aritmetik ortalamasıdır. *n*ᵢₙ = *n*ₒᵤₜ = *n* ise sonuç 1/*n*, yani LeCun ile aynı. Kod 1. bölümü: *n* = 256 için LeCun ve Xavier'in standart sapması 0,0625.

> **Sonuç: Xavier.** Var(*w*) = 2/(*n*ᵢₙ + *n*ₒᵤₜ). Normal sürüm: *w* ∼ *N*(0, 2/(*n*ᵢₙ + *n*ₒᵤₜ)). Düzgün sürüm: *w* ∼ *U*(−*a*, *a*), *a* = √(6/(*n*ᵢₙ + *n*ₒᵤₜ)).

#### 4. Düzgün dağılımın sınırı nereden gelir?

*w* ∼ *U*(−*a*, *a*) olsun: yoğunluk 1/(2*a*), ortalama 0. Varyans:

![Formül: \mathrm{Var}(w) = E[w^2] = \int_{-a}^{a} w^2\,\frac{1}{2a}\,dw = \frac{1}{2a}\cdot\frac{w^3}{3}\Bigg|_{-a}^{a} = \frac{1}{2a}\cdot\frac{2a^3}{3} = \frac{a^2}{3}](gorsel/k2-form-05.png)

İstenen varyans `σ_w^2` ise `a^2/3 = σ_w^2`, yani `a = √3 σ_w`. Xavier için *a* = √(3·2/(*n*ᵢₙ + *n*ₒᵤₜ)) = √(6/(*n*ᵢₙ + *n*ₒᵤₜ)). *n*ᵢₙ = *n*ₒᵤₜ = 256 için *a* = √(6/512) = 0,1083; standart sapma *a*/√3 = 0,0625 (Şekil 3).

![Xavier normal ve düzgün dağılım](gorsel/k2-sek-03.png)

*Şekil 3. Xavier ilklendirmesinin iki sürümü (n\_in = n\_out = 256). İkisi de varyansı 2/(n\_in + n\_out) = 1/256 olan dağılımlardır. Düzgün dağılım ±√(6/(n\_in+n\_out)) = ±0,1083 aralığında; normal dağılımın kuyrukları uzundur. Varyans korunumu için ikisi eşdeğerdir.*

#### 5. Kaiming / He: ReLU için

ReLU'da *x* = *h* = max(*z*, 0). Girdi artık sıfır ortalamalı değil ve *E*[*x*²] ile Var(*z*) farklı. Önce ilişkiyi bul.

![Türetme kartı: 5. Kaiming / He: ReLU için](gorsel/k2-tur-04.png)

*Türetme kartı: Kaiming / He: ReLU için (adımlar numaralı).*

![ReLU sonrası ikinci momentin yarıya inmesi](gorsel/k2-sek-04.png)

*Şekil 4. z sıfır merkezli ve simetrik ise z²'nin kütlesinin tam yarısı z > 0 tarafındadır. ReLU yalnız bu yarıyı geçirir; ikinci moment yarıya iner. Kaiming'deki 2 çarpanı bu yarıyı telafi eder. Eğri standart normal yoğunluktur (formülden hesaplandı).*

**Geri geçiş.** *δ*ₖ = *g*ₖ **1**{*z*ₖ > 0} olur. Burada iki ek varsayım gerekir (He ve ark. bunları açıkça yazar): (a) *w* ile geri gelen gradyan bağımsızdır; (b) ReLU türevi **1**{*z*ₖ > 0} ile *g*ₖ bağımsızdır. *z* simetrik olduğu için türev 1/2 olasılıkla 1, 1/2 olasılıkla 0'dır. (b) ile *E*[*δ*²] = *E*[**1**{*z* > 0}] *E*[*g*²] = (1/2)*E*[*g*²]. Yarım çarpan ileri geçişte de geri geçişte de ReLU'dan gelir; ama türetmeler farklıdır. Bölüm 3'ün geri formülünden `Var(g_in) = n_outσ_w^2·(1/2) Var(g_out)`, yani koşul `σ_w^2 = 2/n_out`.

**Hangi mod?** İleri koşulu (`σ_w^2 = 2/n_in`, `mode="fan_in"`) sağlarsan geri geçişte katman başına çarpan (1/2)*n*ₒᵤₜ·2/*n*ᵢₙ = *n*ₒᵤₜ/*n*ᵢₙ olur. *M* katmanın çarpımı teleskopludur: `∏_(l=1)^M n_l/n_(l−1) = n_M/n_0` (*n*ₗ: *l*. katmanın çıkış genişliği, *n*₀: girdi genişliği). Katman sayısına üstel bağlı değil; yalnız ilk ve son genişliğin oranı. Aynısı fan\_out modu için de doğrudur. He ve ark. bu yüzden ikisinden birinin yeterli olduğunu söyler. Kod 7. bölümü: genişlikleri 256, 512, 128, ... 512 olan ağda fan\_in modunda ileri sapma 0,78–0,86 aralığında kalır, geri gradyan girişten çıkışa yaklaşık √2'lik (1,3 ölçüldü) bir oranla değişir.

**İlk katman.** Girdi *x* bir ReLU çıktısı değilse *E*[*x*²] = Var(*x*) (sıfır ortalamalı normalize girdi için); yarım çarpanı yoktur ve ilk katman için 1/*n*ᵢₙ yeter. Pratikte bu fark yok sayılır ve her katmana 2/*n*ᵢₙ uygulanır.

**Leaky ReLU ve PReLU.** Negatif eğim *α*: *h* = *z* (*z* > 0 için), *h* = *αz* (*z* < 0 için). Simetriden *E*[*z*²**1**{*z* > 0}] = *E*[*z*²**1**{*z* < 0}] = (1/2)*E*[*z*²], bu yüzden *E*[*h*²] = (1/2)*E*[*z*²] + (1/2)*α*²*E*[*z*²] = ((1 + *α*²)/2) *E*[*z*²]. Koşul `(1/2)(1 + α^2) n_inσ_w^2 = 1`, yani `σ_w^2 = 2/((1 + α^2) n_in)` ve kazanç √(2/(1 + *α*²)). Bu, He ve ark.'nın PReLU için verdiği koşuldur (Denklem 15; orada *α*, öğrenilen eğimin ilk değeridir). *α* = 0 için √2, ReLU. *α* = 1 için kazanç 1: aktivasyon doğrusal olur ve LeCun/Xavier'in ileri koşulu çıkar.

> **Sonuç: Kaiming.** ReLU için Var(*w*) = 2/*n*ᵢₙ. Normal sürüm: *w* ∼ *N*(0, 2/*n*ᵢₙ). Düzgün sürüm: *a* = √(3·2/*n*ᵢₙ) = √(6/*n*ᵢₙ). Mod seçimi: ileri sinyal için `fan_in` (yaygın varsayılan), geri sinyal için `fan_out`.

#### 6. fan\_in, fan\_out, kazanç (gain)

Doğrusal katmanda *W* şekli (*n*ₒᵤₜ, *n*ᵢₙ) olduğundan fan\\_in = *n*ᵢₙ (ikinci boyut) ve fan\\_out = *n*ₒᵤₜ (birinci boyut). Evrişimde (Aşama 5) kernel boyutu çarpılır: `fan\_in = C_ink_h k_w`, `fan\_out = C_outk_h k_w`.

**Kazanç.** Aktivasyon varyansı kaç kat değiştiriyorsa, ağırlık standart sapması o kadar telafi edilir. Genel kural: std = gain/√(fan). PyTorch'un `calculate_gain` değerleri:

![Tablo](gorsel/k2-tab-01.png)

Kod 6. bölümü: 50 katmanlı tanh ağında Xavier (kazanç 1) aktivasyon std'sini 0,63'ten 0,10'a yavaşça düşürür; kazanç 5/3 ile std 0,65'te sabit kalır; Kaiming (kazanç √2) 0,56'da sabit kalır. Yani tanh için gerçekten kazancı 1'den büyük almak kararlılığı artırır.

**PyTorch varsayılanı.** `nn.Linear` ağırlığını, belgelere göre, *U*(−1/√(fan\\_in), + 1/√(fan\\_in)) ile ilklendirir (`kaiming_uniform_(w, a=math.sqrt(5))` ile elde edilir). Buradaki `a` argümanı Leaky ReLU eğimidir (bu derste *α*); düzgün dağılımın sınırı değildir. Adım adım: kazanç √(2/(1 + *α*²)) = √(2/6) = 1/√3; sınır kazanç·√(3/fan\\_in) = (1/√3)√(3/fan\\_in) = 1/√(fan\\_in). Varyansı 1/3 fan\\_in'dir (Bölüm 4: sınırın karesinin üçte biri). Glorot ve Bengio bu "standart" ilklendirmeyi de inceler: *n* Var[*W*] = 1/3 (makalede Denklem 15) ve geri yayılan gradyan varyansının katmanlar boyunca küçüldüğünü gösterir; Xavier önerisi bu yüzden çıkmıştır. ReLU ağında katman başına çarpan (1/2)*n*·1/3*n* = 1/6: varyans altıda bire iner. Kod 5. bölümü: 50 katmanda std 2,6×10⁻²⁰. Bu ağlar pratikte normalizasyon ve artık bağlantıyla birlikte kullanıldığı için sorun çıkmaz (Konu 3-5). PyTorch 2.15 ile doğrulandı: `nn.Linear(256, 512)` ağırlığının standart sapması 0,0360 (kuram 1/√(3·256) = 0,0361), en büyük mutlak değeri 0,0625 (= 1/√(256)). Sapma da aynı aralıkta *U*(−1/√(fan\\_in), 1/√(fan\\_in)) çekilir. 50 katmanlı, sapmasız ReLU ağında (genişlik 256, varsayılan `nn.Linear`) 50. katmanda std 3×10⁻²⁰ ölçüldü; NumPy ölçümüyle (2,6×10⁻²⁰) aynı mertebe.

#### 7. Çıkış katmanı ve başlangıç kaybı ln *C*

Çıkış katmanı *C* logit üretir. Eğitimden önce ağın hiçbir şey bilmediğini söylemesi gerekir: bütün sınıflar eşit olasılıklı. Bu, logit'lerin yaklaşık eşit (0) olmasıdır. Softmax: `p_c = e^(z_c)/Σ_j e^(z_j) = 1/C`. Çapraz entropi:

![Formül: L = -\ln p_y = -\ln\frac{1}{C} = \ln C](gorsel/k2-form-06.png)

*C* = 10 için 2,303; *C* = 1000 için 6,908. İlk adımdan önce kayıp bunun çok üstündeyse ağ kendinden emin ve yanlıştır; sebep neredeyse her zaman büyük çıkış ilklendirmesidir.

**Neden ln *C* bir alt sınırdır?** Etiketler eşit olasılıklı ve rastgele seçilmişse beklenen kayıp `(1/C) Σ_y (−ln p_y)` olur. −ln dışbükey olduğundan Jensen eşitsizliği ile `(1/C) Σ_y (−ln p_y) ≥ −ln((1/C) Σ_y p_y) = −ln(1/C) = ln C` çıkar (`Σ_y p_y = 1`). Eşitlik yalnız *p* düzgün iken. Yani başlangıç kaybı ln *C*'den küçük olamaz; ondan yukarı sapma, ağın düzgün olmayan tahmin yaptığını gösterir.

**Logit ölçeğinin etkisi.** Şekil 5: logit'ler *N*(0, *s*²) ise başlangıç kaybı *s* ile artar: *s* = 1 için 2,73, *s* = 5 için 7,98. Kod 9. bölümünün sayıları.

![Başlangıç kaybının logit ölçeğine bağlılığı](gorsel/k2-sek-05.png)

*Şekil 5. 10 sınıflı çapraz entropide rastgele etiketlerle başlangıç kaybı (her nokta 40 000 örnek; rastgele logit N(0, s²)). s = 0 iken kayıp tam ln C olur. Çıkış katmanı büyük ilklendirilirse başlangıç kaybı ln C'nin kat kat üstüne çıkar.*

**Pratik tarif.** Çıkış katmanının ağırlığını küçük bir sayıyla (0,1 ya da 0,01) çarp; sapmayı sıfırla. Kod 10. bölümü: 1 için 3,06, 0,1 için 2,31, 0,01 için 2,303.

**Sınıflar dengesizse.** Etiket dağılımı *π* ise, hiçbir şey bilmeyen en iyi tahmin *p* = *π*'dir. Softmax çıkışı *π* yapmak için logit `b_c = ln π_c` (bir sabit fark kabul edilir) seçilir. Kayıp bu durumda *π*'nin entropisi `H(π) = −Σ_c π_c ln π_c` olur (Ders 3.1: çapraz entropi ≥ entropi). *π* = (0,7, 0,2, 0,1) için ln 3 = 1,0986 yerine *H* = 0,8018. Kod 11. bölümü bunu ölçer (0,8034). İkili durumda *b* = ln(*p*/(1 − *p*)) (pozitif sınıf oranı *p*).

#### 8. Sapmanın ilklendirilmesi

Gizli katman sapmaları genellikle 0'dır. Simetri ağırlıklarla zaten bozulmuştur (Bölüm 1), sapmanın rastgele olmasına gerek yok. Yukarıda gördüğün gibi çıkış sapması dengesiz sınıflarda `ln π_c` olabilir. ReLU'dan önce küçük pozitif sapma (ör. 0,01) kullanan uygulamalar vardır; amaç ölü birimleri azaltmaktır. Kanıtı karışıktır; zorunlu değildir. Normalizasyondan hemen önceki doğrusal katmanda sapma gereksizdir (Konu 3).

### Elle örnek

#### A. Varyans formülü, tam sayım

*n*ᵢₙ = 2, girdi sabit *x* = (1, 2). Ağırlıklar *w*ᵢ ∈ {−1, +1}, her biri 1/2 olasılıkla, bağımsız. Dört kombinasyon eşit olasılıklı (her biri 1/4):

![Tablo](gorsel/k2-tab-02.png)

*E*[*y*] = (−3 + 1 − 1 + 3)/4 = 0. *E*[*y*²] = (9 + 1 + 1 + 9)/4 = 5. Formül: Var(*w*) = 1 (değerler ±1), *E*[*x*²] = (1² + 2²)/2 = 2,5: *n*ᵢₙ Var(*w*) *E*[*x*²] = 2·1·2,5 = 5. Eşit. Çapraz terim neden gitti? *y*² = *w*₁²·1 + *w*₂²·4 + 2*w*₁*w*₂·2. Son terimin beklentisi 4 *E*[*w*₁*w*₂] = 0; *w*₁*w*₂ dört durumda +1, −1, −1, +1 (ortalama 0). Geriye 1 + 4 = 5 kalır.

#### B. Sayı tablosu: *n*ᵢₙ = *n*ₒᵤₜ = 256

![Tablo](gorsel/k2-tab-03.png)

#### C. 10 katmanda sinyal

ReLU ağı. Katman başına varyans çarpanı `(1/2)nσ_w^2`. LeCun/Xavier (`σ_w^2 = 1/n`): 1/2. 10 katmanda varyans 2⁻¹⁰ = 1/1024, std 2⁻⁵ = 0,031. Kaiming (2/*n*): çarpan 1; sinyal aynı. PyTorch varsayılan (1/(3*n*)): çarpan 1/6; 10 katmanda varyans 6⁻¹⁰ = 1,65×10⁻⁸, std 6⁻⁵ = 1,29×10⁻⁴. Kod 5. bölümünün 10. katman sütunu (LeCun 0,028, varsayılan 1,1×10⁻⁴) bu tahminlere yakın (girdinin kendi std'si ve ilk katman ayrıntıları küçük farklar yaratır).

#### D. Başlangıç kaybı, 3 sınıf

Logit (1, 0, 0). *e* = 2,718. Σ *e*ᶻ = *e* + 2 = 4,718. *p*₀ = *e*/4,718 = 0,5761, *p*₁ = *p*₂ = 1/4,718 = 0,2119. Etiket 0 ise kayıp −ln 0,5761 = 0,5514. Etiket 1 ya da 2 ise −ln 0,2119 = 1,5514. Etiket rastgele (1/3 olasılıkla her biri) ise ortalama (0,5514 + 2·1,5514)/3 = 1,2181. Düzgün tahmin için ln 3 = 1,0986. Beklenen kayıp 1,2181 > 1,0986: Jensen eşitsizliği. Ortalama olasılık (*p*₀ + *p*₁ + *p*₂)/3 = 0,3333 = 1/3, ama −ln dışbükey olduğu için ortalama kayıp daha büyük.

### Kod: sıfırdan

Dosya dokuz başlatıcıyı (`sifir`, `sabit`, `lecun_normal`, `xavier_*`, `kaiming_*`, `torch_varsayilan`) NumPy ile yazar ve on bir deney yapar: formül kontrolü, 50 katmanlı ReLU ve tanh ağlarında aktivasyon std'si, farklı genişlikli ağda fan modları, simetri, başlangıç kaybı. Kod bu makinede çalıştırıldı (yaklaşık 5 saniye).

```
import math
import numpy as np

# Ağırlık şekli (fan_out, fan_in): y = W x. Doğrusal katmanda fan_in = girdi sayısı, fan_out = çıktı sayısı.

def sifir(shape, rng):
    return np.zeros(shape)

def sabit(shape, rng, c=0.5):
    return np.full(shape, c)

def normal(shape, rng, std):
    return rng.normal(0.0, std, shape)

def lecun_normal(shape, rng):
    fan_out, fan_in = shape
    return rng.normal(0.0, math.sqrt(1.0 / fan_in), shape)                  # Var = 1/fan_in

def xavier_normal(shape, rng, gain=1.0):
    fan_out, fan_in = shape
    return rng.normal(0.0, gain * math.sqrt(2.0 / (fan_in + fan_out)), shape)   # Var = 2/(fan_in+fan_out)

def xavier_uniform(shape, rng, gain=1.0):
    fan_out, fan_in = shape
    a = gain * math.sqrt(6.0 / (fan_in + fan_out))                          # U(-a,a) varyansı a^2/3
    return rng.uniform(-a, a, shape)

def kaiming_normal(shape, rng, mod="fan_in", gain=math.sqrt(2.0)):
    fan_out, fan_in = shape
    fan = fan_in if mod == "fan_in" else fan_out
    return rng.normal(0.0, gain / math.sqrt(fan), shape)                    # Var = 2/fan

def kaiming_uniform(shape, rng, mod="fan_in", gain=math.sqrt(2.0)):
    fan_out, fan_in = shape
    fan = fan_in if mod == "fan_in" else fan_out
    a = gain * math.sqrt(3.0 / fan)                                         # = sqrt(6/fan)
    return rng.uniform(-a, a, shape)

def torch_varsayilan(shape, rng):
    fan_out, fan_in = shape
    a = 1.0 / math.sqrt(fan_in)                                             # nn.Linear: U(-1/sqrt(fan_in), +1/sqrt(fan_in))
    return rng.uniform(-a, a, shape)

AKT = {"relu": lambda z: np.maximum(z, 0.0), "tanh": np.tanh, "dogrusal": lambda z: z}


def ileri_std(init, akt, genislik=256, derinlik=50, batch=512, seed=0):
    """Her katmanın çıkışının (aktivasyondan sonra) std'sini ve ön-aktivasyon varyansını döndürür."""
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(batch, genislik))                                  # girdi: N(0,1)
    std_h, var_z = [], []
    for _ in range(derinlik):
        W = init((genislik, genislik), rng)
        z = h @ W.T                                                         # y = W x, satır biçimi
        h = AKT[akt](z)
        std_h.append(h.std()); var_z.append(z.var())
    return np.array(std_h), np.array(var_z)


def ileri_geri(init, genislikler, seed=0, batch=2048):
    """ReLU MLP; farklı genişlikler. İleri aktivasyon std'si ve geri gradyan RMS'ini katman katman döndürür."""
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(batch, genislikler[0]))
    Ws, Zs, Hs = [], [], [h]
    for n_in, n_out in zip(genislikler[:-1], genislikler[1:]):
        W = init((n_out, n_in), rng)
        z = h @ W.T
        h = np.maximum(z, 0.0)
        Ws.append(W); Zs.append(z); Hs.append(h)
    g = rng.normal(size=h.shape)                                            # çıkıştan gelen gradyan: N(0,1)
    geri = [np.sqrt((g ** 2).mean())]
    for W, z in zip(reversed(Ws), reversed(Zs)):
        g = (g * (z > 0)) @ W                                               # ReLU geçidi, sonra W^T ile geri
        geri.append(np.sqrt((g ** 2).mean()))
    return [x.std() for x in Hs[1:]], geri[::-1]                            # geri: girişten çıkışa sıralı


def ce_kayip(logit, y):
    logit = logit - logit.max(1, keepdims=True)
    log_p = logit - np.log(np.exp(logit).sum(1, keepdims=True))
    return -log_p[np.arange(len(y)), y].mean()


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    rng = np.random.default_rng(0)

    print("=== 1. Başlatıcıların std ve sınırları (fan_in = fan_out = 256) ===")
    n = 256
    print(f"LeCun normal       std = {math.sqrt(1/n):.4f}")
    print(f"Xavier normal      std = {math.sqrt(2/(2*n)):.4f}   (gain=1)")
    print(f"Xavier uniform     a   = {math.sqrt(6/(2*n)):.4f}   (std = a/sqrt(3) = {math.sqrt(6/(2*n))/math.sqrt(3):.4f})")
    print(f"Kaiming normal     std = {math.sqrt(2/n):.4f}")
    print(f"Kaiming uniform    a   = {math.sqrt(6/n):.4f}   (std = a/sqrt(3) = {math.sqrt(6/n)/math.sqrt(3):.4f})")
    print(f"PyTorch varsayılan a   = {1/math.sqrt(n):.4f}   (std = {1/math.sqrt(3*n):.4f}; Var = 1/(3 fan_in))")
    for ad, fn in [("xavier_normal", xavier_normal), ("xavier_uniform", xavier_uniform),
                   ("kaiming_normal", kaiming_normal), ("kaiming_uniform", kaiming_uniform)]:
        W = fn((n, n), rng)
        print(f"  ölçülen {ad:16s} std = {W.std():.4f}  min/max = {W.min():.3f}/{W.max():.3f}")

    print("\n=== 2. Elle örnek: n_in = 2, w_i = +-s eşit olasılıkla, x = (1, 2) ===")
    s = 1.0
    sonuc = []
    for w1 in (-s, s):
        for w2 in (-s, s):
            y = w1 * 1 + w2 * 2
            sonuc.append(y)
            print(f"w = ({w1:+.1f}, {w2:+.1f})  ->  y = {y:+.2f}   y^2 = {y*y:.4f}")
    Ey2 = np.mean(np.square(sonuc))
    print(f"E[y] = {np.mean(sonuc):.4f}   E[y^2] = {Ey2:.4f}   formül n*Var(w)*E[x^2] = {2 * s**2 * (1 + 4) / 2:.4f}")

    print("\n=== 3. Var(y) = n_in Var(w) E[x^2] (Monte Carlo, normal ve düzgün w) ===")
    for n_in in [16, 256, 1024]:
        x = rng.normal(size=(20000, n_in)) * 1.5 + 0.0                      # E[x^2] = 2.25
        var_w = 0.02
        for ad in ["normal", "düzgün"]:
            # her örnek için ayrı W çek: beklenti hem x hem W üzerinden
            Wm = (rng.normal(0, math.sqrt(var_w), (20000, n_in)) if ad == "normal"
                  else rng.uniform(-math.sqrt(3 * var_w), math.sqrt(3 * var_w), (20000, n_in)))
            y = (Wm * x).sum(1)
            print(f"n_in={n_in:5d} {ad:7s} Var(y) ölçülen = {y.var():8.4f}   formül = {n_in * var_w * 2.25:8.4f}")

    print("\n=== 4. ReLU: E[relu(z)^2] = 0.5 * E[z^2] (z simetrik, sıfır ortalamalı) ===")
    z = rng.normal(0, 3.0, 1000000)
    print(f"E[z^2] = {np.mean(z**2):.4f}   E[relu(z)^2] = {np.mean(np.maximum(z,0)**2):.4f}   oran = {np.mean(np.maximum(z,0)**2)/np.mean(z**2):.4f}")

    print("\n=== 5. 50 katmanlı ReLU ağı: aktivasyon std'si (genişlik 256, girdi N(0,1)) ===")
    secim = [0, 4, 9, 24, 49]
    print(f"{'ilklendirme':30s} katman: 1, 5, 10, 25, 50")
    for ad, init in [("sıfır", sifir), ("sabit 0.5", sabit), ("normal std=0.01", lambda s, r: normal(s, r, 0.01)),
                     ("normal std=0.2", lambda s, r: normal(s, r, 0.2)),
                     ("PyTorch varsayılan", torch_varsayilan), ("LeCun (1/n)", lecun_normal),
                     ("Xavier normal", xavier_normal), ("Kaiming normal", kaiming_normal),
                     ("Kaiming uniform", kaiming_uniform)]:
        st, _ = ileri_std(init, "relu")
        print(f"{ad:30s}", " ".join(f"{v:10.3e}" for v in st[secim]))

    print("\n=== 6. 50 katmanlı tanh ağı: aktivasyon std'si ===")
    print(f"{'ilklendirme':30s} katman: 1, 5, 10, 25, 50")
    for ad, init in [("normal std=0.01", lambda s, r: normal(s, r, 0.01)),
                     ("normal std=0.2", lambda s, r: normal(s, r, 0.2)),
                     ("LeCun (1/n)", lecun_normal),
                     ("Xavier normal gain=1", xavier_normal),
                     ("Xavier normal gain=5/3", lambda s, r: xavier_normal(s, r, gain=5.0 / 3.0)),
                     ("Kaiming normal (gain sqrt2)", kaiming_normal)]:
        st, _ = ileri_std(init, "tanh")
        print(f"{ad:30s}", " ".join(f"{v:10.3e}" for v in st[secim]))

    print("\n=== 7. Genişlikleri farklı ReLU ağı: fan_in kipi ve fan_out kipi ===")
    gen = [256, 512, 128, 512, 256, 64, 256, 128, 512]
    for mod in ["fan_in", "fan_out"]:
        ileri, geri = ileri_geri(lambda s, r, m=mod: kaiming_normal(s, r, mod=m), gen)
        print(f"kip={mod:8s} ileri std (katman 1..8): ", " ".join(f"{v:6.3f}" for v in ileri))
        print(f"{'':16s} geri RMS (giriş..çıkış) : ", " ".join(f"{v:6.3f}" for v in geri))
    print("kuram: fan_in kipinde giriş/çıkış geri gradyan RMS oranı sqrt(n_son/n_ilk) = sqrt(2) = 1.414 (üstel değil; sonlu genişlik ve örnekleme farkı var).")

    print("\n=== 8. Simetri: sıfır ve sabit ilklendirme (2-4-2 tanh MLP, 200 adım SGD) ===")
    def egit(W1, W2, adim=200, lr=0.5):
        r = np.random.default_rng(5)
        X = r.normal(size=(64, 2)); y = (X[:, 0] * X[:, 1] > 0).astype(int)       # XOR benzeri etiket
        W1, W2 = W1.copy(), W2.copy(); b1 = np.zeros(4); b2 = np.zeros(2)
        for _ in range(adim):
            h = np.tanh(X @ W1.T + b1); z = h @ W2.T + b2
            p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            dz = p.copy(); dz[np.arange(64), y] -= 1; dz /= 64
            dW2 = dz.T @ h; dh = dz @ W2; dz1 = dh * (1 - h * h); dW1 = dz1.T @ X
            W1 -= lr * dW1; b1 -= lr * dz1.sum(0); W2 -= lr * dW2; b2 -= lr * dz.sum(0)
        return W1, W2, ce_kayip(np.tanh(X @ W1.T + b1) @ W2.T + b2, y)
    for ad, W1, W2 in [("sıfır", np.zeros((4, 2)), np.zeros((2, 4))),
                       ("sabit (0.5 ve 0.3)", np.full((4, 2), 0.5), np.full((2, 4), 0.3)),
                       ("rastgele (std 0.5)", np.random.default_rng(1).normal(0, 0.5, (4, 2)), np.random.default_rng(2).normal(0, 0.5, (2, 4)))]:
        W1s, W2s, kayip = egit(W1, W2)
        satir_fark = np.abs(W1s - W1s[0]).max()
        print(f"{ad:20s} son kayıp = {kayip:.4f}   W1 satırları arası en büyük fark = {satir_fark:.2e}   |W1| max = {np.abs(W1s).max():.3f}")

    print("\n=== 9. Başlangıç kaybı: logit std'si s iken beklenen çapraz entropi (C = 10) ===")
    C = 10
    y = rng.integers(0, C, 200000)
    print(f"log C = {math.log(C):.4f}")
    for s_ in [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
        logit = rng.normal(0, s_, (200000, C))
        print(f"s = {s_:5.1f}  ->  başlangıç kaybı = {ce_kayip(logit, y):8.4f}")

    print("\n=== 10. Çıkış katmanını küçük ilklendirmek (3 katmanlı ReLU MLP, He) ===")
    for carpan in [1.0, 0.1, 0.01]:
        r = np.random.default_rng(7)
        X = r.normal(size=(4096, 128)); y = r.integers(0, C, 4096)
        W1 = kaiming_normal((256, 128), r); W2 = kaiming_normal((256, 256), r)
        W3 = kaiming_normal((C, 256), r) * carpan                          # çıkış katmanı ölçeklenir
        h = np.maximum(np.maximum(X @ W1.T, 0) @ W2.T, 0)
        print(f"çıkış W çarpanı = {carpan:5.2f}  ->  başlangıç kaybı = {ce_kayip(h @ W3.T, y):.4f}")

    print("\n=== 11. Sınıf dengesizliğinde çıkış sapması: öncelikler (0.7, 0.2, 0.1) ===")
    pi = np.array([0.7, 0.2, 0.1])
    y3 = rng.choice(3, 200000, p=pi)
    for ad, b in [("b = 0", np.zeros(3)), ("b = log(pi)", np.log(pi))]:
        logit = np.tile(b, (len(y3), 1))
        print(f"{ad:12s} başlangıç kaybı = {ce_kayip(logit, y3):.4f}")
    print(f"log 3 = {math.log(3):.4f}   H(pi) = {-(pi * np.log(pi)).sum():.4f}")
```

Beklenen çıktı (gerçek çıktı):

```
=== 1. Başlatıcıların std ve sınırları (fan_in = fan_out = 256) ===
LeCun normal       std = 0.0625
Xavier normal      std = 0.0625   (gain=1)
Xavier uniform     a   = 0.1083   (std = a/sqrt(3) = 0.0625)
Kaiming normal     std = 0.0884
Kaiming uniform    a   = 0.1531   (std = a/sqrt(3) = 0.0884)
PyTorch varsayılan a   = 0.0625   (std = 0.0361; Var = 1/(3 fan_in))
  ölçülen xavier_normal    std = 0.0625  min/max = -0.281/0.296
  ölçülen xavier_uniform   std = 0.0625  min/max = -0.108/0.108
  ölçülen kaiming_normal   std = 0.0886  min/max = -0.406/0.368
  ölçülen kaiming_uniform  std = 0.0885  min/max = -0.153/0.153

=== 2. Elle örnek: n_in = 2, w_i = +-s eşit olasılıkla, x = (1, 2) ===
w = (-1.0, -1.0)  ->  y = -3.00   y^2 = 9.0000
w = (-1.0, +1.0)  ->  y = +1.00   y^2 = 1.0000
w = (+1.0, -1.0)  ->  y = -1.00   y^2 = 1.0000
w = (+1.0, +1.0)  ->  y = +3.00   y^2 = 9.0000
E[y] = 0.0000   E[y^2] = 5.0000   formül n*Var(w)*E[x^2] = 5.0000

=== 3. Var(y) = n_in Var(w) E[x^2] (Monte Carlo, normal ve düzgün w) ===
n_in=   16 normal  Var(y) ölçülen =   0.7227   formül =   0.7200
n_in=   16 düzgün  Var(y) ölçülen =   0.7178   formül =   0.7200
n_in=  256 normal  Var(y) ölçülen =  11.4790   formül =  11.5200
n_in=  256 düzgün  Var(y) ölçülen =  11.5919   formül =  11.5200
n_in= 1024 normal  Var(y) ölçülen =  45.8987   formül =  46.0800
n_in= 1024 düzgün  Var(y) ölçülen =  45.9637   formül =  46.0800

=== 4. ReLU: E[relu(z)^2] = 0.5 * E[z^2] (z simetrik, sıfır ortalamalı) ===
E[z^2] = 8.9938   E[relu(z)^2] = 4.5073   oran = 0.5012

=== 5. 50 katmanlı ReLU ağı: aktivasyon std'si (genişlik 256, girdi N(0,1)) ===
ilklendirme                    katman: 1, 5, 10, 25, 50
sıfır                           0.000e+00  0.000e+00  0.000e+00  0.000e+00  0.000e+00
sabit 0.5                       4.736e+00  1.271e+09  4.368e+19  1.772e+51 8.486e+103
normal std=0.01                 9.399e-02  1.501e-05  3.279e-10  1.597e-24  1.943e-48
normal std=0.2                  1.880e+00  4.804e+01  3.358e+03  5.359e+08  2.188e+17
PyTorch varsayılan              3.367e-01  9.975e-03  1.100e-04  2.331e-10  2.308e-20
LeCun (1/n)                     5.874e-01  1.432e-01  2.983e-02  1.260e-04  1.209e-08
Xavier normal                   5.874e-01  1.432e-01  2.983e-02  1.260e-04  1.209e-08
Kaiming normal                  8.308e-01  8.099e-01  9.544e-01  7.299e-01  4.058e-01
Kaiming uniform                 8.247e-01  8.796e-01  8.555e-01  1.243e+00  6.560e-01

=== 6. 50 katmanlı tanh ağı: aktivasyon std'si ===
ilklendirme                    katman: 1, 5, 10, 25, 50
normal std=0.01                 1.568e-01  1.028e-04  1.097e-08  1.302e-20  1.635e-40
normal std=0.2                  8.716e-01  8.496e-01  8.498e-01  8.499e-01  8.485e-01
LeCun (1/n)                     6.284e-01  3.215e-01  2.319e-01  1.466e-01  9.985e-02
Xavier normal gain=1            6.284e-01  3.215e-01  2.319e-01  1.466e-01  9.985e-02
Xavier normal gain=5/3          7.594e-01  6.548e-01  6.529e-01  6.545e-01  6.513e-01
Kaiming normal (gain sqrt2)     7.212e-01  5.674e-01  5.594e-01  5.607e-01  5.582e-01

=== 7. Genişlikleri farklı ReLU ağı: fan_in kipi ve fan_out kipi ===
kip=fan_in   ileri std (katman 1..8):   0.827  0.850  0.841  0.788  0.860  0.777  0.804  0.779
                 geri RMS (giriş..çıkış) :   1.297  0.915  1.815  0.923  1.341  2.718  1.394  1.986  0.999
kip=fan_out  ileri std (katman 1..8):   0.584  1.202  0.595  0.788  1.719  0.777  1.137  0.551
                 geri RMS (giriş..çıkış) :   0.917  0.915  0.907  0.923  0.948  0.961  0.986  0.993  0.999
kuram: fan_in kipinde giriş/çıkış geri gradyan RMS oranı sqrt(n_son/n_ilk) = sqrt(2) = 1.414 (üstel değil; sonlu genişlik ve örnekleme farkı var).

=== 8. Simetri: sıfır ve sabit ilklendirme (2-4-2 tanh MLP, 200 adım SGD) ===
sıfır                son kayıp = 0.6927   W1 satırları arası en büyük fark = 0.00e+00   |W1| max = 0.000
sabit (0.5 ve 0.3)   son kayıp = 0.6545   W1 satırları arası en büyük fark = 0.00e+00   |W1| max = 0.891
rastgele (std 0.5)   son kayıp = 0.1720   W1 satırları arası en büyük fark = 4.21e+00   |W1| max = 2.256

=== 9. Başlangıç kaybı: logit std'si s iken beklenen çapraz entropi (C = 10) ===
log C = 2.3026
s =   0.0  ->  başlangıç kaybı =   2.3026
s =   0.1  ->  başlangıç kaybı =   2.3070
s =   0.5  ->  başlangıç kaybı =   2.4130
s =   1.0  ->  başlangıç kaybı =   2.7302
s =   2.0  ->  başlangıç kaybı =   3.7833
s =   5.0  ->  başlangıç kaybı =   7.9795
s =  10.0  ->  başlangıç kaybı =  15.5486

=== 10. Çıkış katmanını küçük ilklendirmek (3 katmanlı ReLU MLP, He) ===
çıkış W çarpanı =  1.00  ->  başlangıç kaybı = 3.0640
çıkış W çarpanı =  0.10  ->  başlangıç kaybı = 2.3106
çıkış W çarpanı =  0.01  ->  başlangıç kaybı = 2.3027

=== 11. Sınıf dengesizliğinde çıkış sapması: öncelikler (0.7, 0.2, 0.1) ===
b = 0        başlangıç kaybı = 1.0986
b = log(pi)  başlangıç kaybı = 0.8034
log 3 = 1.0986   H(pi) = 0.8018
```

Çıktıyı oku.

- **1–4. bölümler:** formül ve sayımlar dersle uyuşuyor. Ölçülen std ve sınırlar tabloyla aynı.
- **5. bölüm (ReLU, 50 katman):** sıfır ilklendirmede her yer 0. Sabit 0,5 ile aktivasyon 10¹⁰³'e çıkar. std = 0,01 ile 10⁻⁴⁸. LeCun/Xavier ile 1,2×10⁻⁸, PyTorch varsayılanı ile 2,6×10⁻²⁰. Kaiming ile 0,4–0,9 arasında.
- **6. bölüm (tanh):** std = 0,2 (büyük) ile aktivasyon 0,85'te sabit: tanh sınırlı olduğu için patlamaz, doyar. Bu durumda sorun ileri geçişte değil, geri gradyanda ortaya çıkar (Konu 1).
- **7. bölüm:** fan\_in ve fan\_out modları farklı davranır; ikisi de katman sayısıyla üstel değişmez.
- **8. bölüm:** sıfır: kayıp 0,6927 (ln 2'ye çok yakın). Sabit: satırlar eşit (fark 0). Rastgele: kayıp 0,17.
- **9–11. bölümler:** başlangıç kaybı logit ölçeğiyle büyür; çıkış ağırlığını 0,01 ile çarpmak 2,3027'ye indirir; *b* = ln *π* dengesiz veride 1,0986'yı 0,80'e indirir.

**PyTorch karşılığı.** Bu makinede çalıştırıldı (PyTorch 2.15, CPU).

```
import torch.nn as nn

def ilklendir(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")   # std = sqrt(2/fan_in)
        nn.init.zeros_(m.bias)

model = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
model.apply(ilklendir)

# çıkış katmanı: logit'ler ~0 olsun; başlangıç kaybı log(10) = 2.303 civarında çıksın
nn.init.normal_(model[-1].weight, std=0.01)
nn.init.zeros_(model[-1].bias)

# tanh için kazanç:  nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain("tanh"))
```

Doğrulama: `nn.init` işlevleri şekil (512, 256) üzerinde dersin formülleriyle karşılaştırıldı. `xavier_uniform_` sınırı 0,0884 (√(6/768)); `xavier_normal_` std 0,0510 (√(2/768)); `kaiming_normal_(mode="fan_in")` std 0,0886 (√(2/256)); `mode="fan_out"` std 0,0625 (√(2/512)); `kaiming_uniform_` sınırı 0,1531 (√(6/256)); `xavier_uniform_(gain=calculate_gain("tanh"))` sınırı 5/3·0,0884 = 0,1473. `calculate_gain`: doğrusal ve sigmoid 1, tanh 5/3, ReLU √2, Leaky ReLU (eğim 0,2) 1,3868 (= √(2/1,04)). Dersteki parça (128-256-256-10, çıkış std 0,01) ile ilk batch kaybı 2,315 çıktı (ln 10 = 2,303).

### Sık yapılan hatalar

**Hata 1: Bütün ağırlıkları 0 ya da aynı sabit yapmak.** Belirti: kayıp ln *C* (ya da ln 2) civarında hiç düşmez. Neden: simetri (Bölüm 1). Düzeltme: rastgele ve katman genişliğine göre ölçeklenmiş ilklendirme.

**Hata 2: Sabit std kullanmak (ör. 0,01) ya da 1.** Belirti: ağ 3 katmanda iyi, 30 katmanda çalışmıyor. Neden: doğru std genişliğe bağlıdır (√(2/*n*)). Düzeltme: `kaiming_normal_` ya da `xavier_*`.

**Hata 3: Kaiming'i tanh ağında kullanmak ya da tersi.** Belirti: aktivasyon std'si katmanlarda yavaşça kayıyor. Neden: ReLU'nun yarıyı sıfırlaması tanh'ta yoktur. Düzeltme: ReLU için Kaiming, tanh için Xavier ve gerekirse 5/3 kazanç.

**Hata 4: Çıkış katmanını da He ile ilklendirmek.** Belirti: ilk adımda kayıp ln *C*'den büyük (ör. 3,06). Neden: logit'ler sıfır değil, softmax kendinden emin ve rastgele. Düzeltme: çıkış ağırlığını küçük ölçekle (0,01) ilklendir.

**Hata 5: fan\_in ve fan\_out'u karıştırmak.** Belirti: standart sapma yanlış; sinyal kayıyor. Neden: PyTorch'ta ağırlık şekli (*n*ₒᵤₜ, *n*ᵢₙ); fan\\_in ikinci boyuttur. Düzeltme: şekli yazdır; fan\\_in = *W*.shape[1].

**Hata 6: Başlangıç kaybını hiç kontrol etmemek.** Belirti: bir gün süren eğitim anlamsız çıkıyor. Neden: ilklendirme ya da veri hatası ilk adımda görünürdü. Düzeltme: ilk batch'te kaybı ln *C* ile karşılaştır (Ders 3.6).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir katmanda *n*ᵢₙ = 300, *n*ₒᵤₜ = 100. Xavier düzgün ilklendirmede *U*(−*a*, *a*) sınırı *a* kaçtır?

a) 0,1414 (√(6/300), yalnız fan\_in)

b) 0,1225 (√(6/400), toplamla)

c) 0,2449 (√(6/100), yalnız fan\_out)

d) 0,0707 (√(2/400), normal sürümün std'si)

**Soru 2.** Kaiming ilklendirmesindeki Var(*w*) = 2/*n*ᵢₙ'deki "2" çarpanı neyi telafi eder?

a) Ağırlıkların hem pozitif hem negatif değer almasını

b) Geri geçişte gradyanın *n*ₒᵤₜ terimle toplanmasını

c) ReLU'nun negatif yarıyı sıfırlayıp ikinci momenti yarıya indirmesini

d) Batch içindeki örneklerin birbirinden bağımsız olmamasını

**Soru 3.** İki katmanlı ReLU ağının bütün ağırlıkları (iki katman) ve gizli sapması 0 ile ilklendiriliyor. Eğitim sonunda en olası durum nedir?

a) Yalnız çıkış sapması öğrenir; ağ girdiyi görmeden sabit tahmin eder

b) Gizli birimler yavaş yavaş farklılaşır, ağ normal eğitilir

c) Gradyan NaN olur, çünkü sıfıra bölme gerekir

d) Kayıp hızla sıfıra iner, çünkü ağırlıklar zaten küçük

**Soru 4.** 20 katmanlı düz bir ReLU ağı, PyTorch `nn.Linear` varsayılanıyla (Var(*w*) = 1/(3*n*ᵢₙ)) ilklendirilmiş. Aktivasyon *standart sapması* girişten 20. katmana yaklaşık kaç katına iner?

a) 2,7×10⁻¹⁶ (6⁻²⁰; varyans oranı)

b) 1,7×10⁻⁵ (3⁻¹⁰; yarım ihmal)

c) 10⁻³ (2⁻¹⁰; yalnız ReLU yarısı)

d) 1,7×10⁻⁸ (6⁻¹⁰; std oranı)

**Soru 5.** 10 sınıflı bir problemde ilk batch'te kayıp 9,8 çıkıyor (beklenen yaklaşık 2,3). En olası neden hangisidir?

a) Öğrenme oranı çok küçük seçildiği için kayıp henüz düşmemiş

b) Çıkış katmanı büyük ilklendirilmiş; logit'ler büyük

c) Etiketlerde veri sızıntısı var; model cevabı önceden biliyor

d) Batch boyutu 1'den büyük olduğu için ortalama bozuluyor

### Kendin yap

1. **Kaynağa bakmadan yaz.** `kaiming_normal(shape, mode)` ve `xavier_uniform(shape)` fonksiyonlarını yaz. Test: şekil (512, 256) için Kaiming fan\_in std = √(2/256) = 0,0884 (fan\_out kipinde 0,0625) ve Xavier uniform sınırı √(6/768) = 0,0884 (örnek istatistiklerle doğrula, 4 hane).
2. **Bozup ölç.** 50 katmanlı tanh ağında kazancı 0,8, 1,0, 1,3, 5/3, 2,0 yap; her biri için 50. katmanda aktivasyon std'sini ve doygun birim oranını ölç. Hangi kazanç std'yi 0,5–0,7 arasında tutuyor? Bu ölçümü Konu 1'deki gradyan ölçümüyle birleştir: hangi kazançta gradyan da kararlı?
3. **Medium yazısı.** Başlık: "Neden 2? Kaiming ilklendirmesini sıfırdan türetmek ve 50 katmanda ölçmek". Üç şekil fikri: (1) *E*[ReLU(*z*)²] = (1/2)*E*[*z*²] için yarı boyalı Gauss eğrisi (Şekil 4 gibi); (2) beş ilklendirmenin 50 katmandaki aktivasyon std eğrileri (Şekil 1); (3) logit ölçeğine karşı başlangıç kaybı eğrisi (Şekil 5) ve ln *C* çizgisi.

## Konu 3: Batch Normalization

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 2).** He (Kaiming) ilklendirmesinde ağırlık varyansı neden 2/*n*ᵢₙ?

**Soru 2 (Konu 2).** 10 sınıflı bir sınıflandırıcıda ilklendirme doğruysa ilk kayıp kaç olmalı?

**Soru 3 (Konu 1).** 20 katmanlı sigmoid ağda geri geçişte gradyan en çok kaç kat küçülür?

### Neden gerekli

Konu 2'de ilklendirmeyi öğrendin. İlklendirme yalnız *başlangıç anını* düzeltir. İlk güncellemeden sonra ağırlıklar değişir. Her katmanın girdisinin ortalaması ve varyansı her adımda biraz kayar.

Katman 5'in girdisi, katman 1-4'ün ağırlıklarına bağlıdır. Bu ağırlıklar her adımda güncellenir. Katman 5, her adımda biraz farklı bir girdi dağılımına uyum sağlamak zorunda kalır. Hedef sürekli oynar.

Pratik sonuçlar:

- Öğrenme oranını (learning rate) küçük tutmak gerekir; büyütünce eğitim dağılır.
- İlklendirme dikkatli yapılmalıdır; biraz hatalı ilklendirme eğitimi başlatamaz.
- Sigmoid ve tanh gibi doygun (saturating) aktivasyonlarda girdi büyüyünce türev sıfıra gider (Ders 3.1, Konu 1).

BatchNorm (Ioffe ve Szegedy, 2015) basit bir fikirle bunu çözer: her katmanın girdisini *eğitim sırasında da* standartlaştır. Makale üç kazanç bildirir: çok daha yüksek öğrenme oranı, ilklendirmeye az duyarlılık ve hafif bir düzenlileştirme (regularization) etkisi. Bugün BatchNorm, evrişimli ağların neredeyse standart parçasıdır.

Bu ders BatchNorm'u üç parçada işler: ileri geçiş formülü, eğitim ile çıkarım (inference) farkı ve geri geçişin tam türetmesi. Sonra neden çalıştığına dair tartışmaya bakacağız; orada makalenin ilk açıklaması sonradan eleştirildi.

### Sezgi

Bir katmanın çıkışı *N*×*C* boyutlu bir matristir: *N* örnek (batch), *C* özellik. BatchNorm **her özelliği (her sütunu) ayrı ayrı** standartlaştırır. Bir sütunun ortalamasını ve varyansını batch'teki *N* örnekten hesaplar. Sonra sütundan ortalamayı çıkarır ve standart sapmaya böler.

![Batch ve özellik matrisi; BatchNorm her sütunun ortalamasını ve varyansını alır](gorsel/k3-sek-01.png)

*Şekil 1. BatchNorm istatistiği sütun boyunca (batch ekseninde) alınır. Her özellik kendi ortalamasına ve varyansına sahiptir. Örnekler arasında bilgi akar: bir örneğin çıkışı, batch'teki öbür örneklere bağlıdır.*

Standartlaştırınca her sütun ortalama 0, varyans 1 olur. Bu fazla kısıtlayıcıdır. Örneğin sigmoid'in girdisi hep *N*(0, 1) olursa sigmoid hep doğrusala yakın bölgede kalır; ağın ifade gücü azalır. Bu yüzden her özelliğe iki öğrenilebilir parametre eklenir:

- *γ* (ölçek): standart sapmayı geri verir.
- *β* (kayma): ortalamayı geri verir.

Ağ isterse normalizasyonu tamamen geri alabilir: *γ* = √(*σ*² + *ε*) ve *β* = *μ* seçilirse çıkış girdiye eşit olur. Yani BatchNorm ağın temsil gücünü azaltmaz; yalnız *parametrelemeyi* değiştirir. Katmanın çıkış ortalaması ve ölçeği artık önceki tüm ağırlıklara değil, yalnız iki sayıya (*β*, *γ*) bağlıdır. Bu, hareketli hedef sorununu hafifletir.

İkinci önemli nokta: eğitimde istatistik *batch'ten*, çıkarımda ise eğitim boyunca biriktirilmiş *hareketli ortalamalardan* gelir. Şekil 2 iki modu yan yana gösterir.

![Eğitim modunda batch istatistiği, çıkarım modunda hareketli ortalama kullanılır](gorsel/k3-sek-02.png)

*Şekil 2. Eğitim modunda istatistik o batch'ten hesaplanır ve hareketli ortalamaya karıştırılır. Çıkarım modunda yalnız kayıtlı hareketli ortalama kullanılır; batch'e bağlılık kalmaz.*

### Matematik: adım adım

#### 1. Eğitimde ileri geçiş

Tek bir özellik (tek kanal) için *m* değer alalım: *x*₁, …, *x*ₘ. Bu değerler batch'teki *m* örnekten gelir. (Evrişimde *m* başka biçimde sayılır; aşağıda göreceğiz.) Dört adım:

![Formül: \mu = \frac{1}{m}\sum_{i=1}^{m} x_i \qquad \sigma^2 = \frac{1}{m}\sum_{i=1}^{m} (x_i-\mu)^2](gorsel/k3-form-01.png)

![Formül: \hat{x}_i = \frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}} \qquad y_i = \gamma\,\hat{x}_i + \beta](gorsel/k3-form-02.png)

Simgeler:

- *μ*: batch ortalaması. *σ*²: batch varyansı; **yanlı** tahmindir, 1/*m* ile bölünür (1/(*m* − 1) ile değil).
- *ε*: çok küçük sabit (PyTorch varsayılanı 10⁻⁵). Varyans sıfırsa sıfıra bölmeyi önler.
- *x̂*ᵢ: normalleştirilmiş değer. *y*ᵢ: katmanın çıkışı.
- *γ*, *β*: özellik başına öğrenilebilir iki sayı. İlk değerleri *γ* = 1, *β* = 0.

#### 2. *x̂* gerçekten ortalama 0 ve varyans ≈ 1 mi?

Ortalama:

![Formül: \frac{1}{m}\sum_i \hat{x}_i = \frac{1}{\sqrt{\sigma^2+\epsilon}}\cdot\frac{1}{m}\sum_i (x_i-\mu) = \frac{1}{\sqrt{\sigma^2+\epsilon}}\,(\mu-\mu) = 0](gorsel/k3-form-03.png)

Varyans (ortalama sıfır olduğundan ikinci momente eşit):

![Formül: \frac{1}{m}\sum_i \hat{x}_i^{2} = \frac{1}{\sigma^2+\epsilon}\cdot\frac{1}{m}\sum_i (x_i-\mu)^2 = \frac{\sigma^2}{\sigma^2+\epsilon}](gorsel/k3-form-04.png)

*ε* varyanstan çok küçükse bu oran 1'e çok yakındır. *σ*² yaklaşık *ε* kadar küçükse oran 1'den belirgin sapar (kanal neredeyse sabit demektir).

> **Sonuç.** İleri geçiş: *x̂*ᵢ = (*x*ᵢ − *μ*)/√(*σ*² + *ε*), *y*ᵢ = *γx̂*ᵢ + *β*. *x̂*'in ortalaması tam 0, varyansı *σ*²/(*σ*² + *ε*) ≈ 1.

#### 3. Çıkarım: hareketli ortalamalar

Çıkarımda tek bir örnek gelebilir. Tek örnekten ortalama ve varyans hesaplamak anlamsızdır. Üstelik çıkışın başka örneklere bağlı olması istenmez. Çözüm: eğitim sırasında her adımda istatistiklerin üstel hareketli ortalamasını (EMA) tut:

![Formül: r_\mu \leftarrow (1-\alpha)\,r_\mu + \alpha\,\mu_B \qquad r_{\sigma^2} \leftarrow (1-\alpha)\,r_{\sigma^2} + \alpha\,\sigma^2_B\cdot\frac{m}{m-1}](gorsel/k3-form-05.png)

Simgeler: *α* hareketli ortalama katsayısıdır (PyTorch'ta `momentum=0.1`; adı momentum olsa da Ders 3.3'teki momentum ile ilgisi yoktur). `μ_B, σ_B^2` o adımdaki batch istatistikleridir. *m*/(*m* − 1) çarpanı yanlı varyansı yansıza çevirir; PyTorch hareketli varyansa yansız tahmini koyar, normalizasyonda ise yanlı olanı kullanır. İlk değerler `r_μ = 0, r_(σ^2) = 1`.

Makaledeki Algoritma 2 EMA değil, eğitim bittikten sonra birçok mini-batch üzerinden düz ortalama kullanır: `E[x] = E_B[μ_B]`, `Var[x] = (m/(m − 1)) E_B[σ_B^2]`. *m*/(*m* − 1) çarpanı orada da vardır. Makale, eğitim sırasında doğruluğu izlemek için bunun yerine hareketli ortalama kullanılabileceğini de yazar. PyTorch bu ikinci yolu izler.

Çıkarımda formül şu olur:

![Formül: y = \gamma\,\frac{x-r_\mu}{\sqrt{r_{\sigma^2}+\epsilon}} + \beta](gorsel/k3-form-06.png)

Bu, *x*'in *sabit bir doğrusal* fonksiyonudur: *y* = *a* *x* + *c* ile `a = γ/√(r_(σ^2) + ε)` ve `c = β − a r_μ`. Bu yüzden çıkarımda BatchNorm önceki doğrusal ya da evrişim katmanının içine katlanabilir: `W′ = a W, b′ = a (b − r_μ) + β` (her çıkış kanalı için ayrı *a*). Hız kazandırır; eğitimde bu yapılamaz çünkü istatistik batch'e bağlıdır.

> **Sonuç.** Eğitim modu: batch istatistiği. Çıkarım modu: hareketli ortalama, sabit doğrusal fonksiyon. İki mod farklı fonksiyonlardır; ikisinin yakın olması için *r* değerlerinin batch istatistiklerini iyi izlemesi gerekir.

#### 4. Geri geçişin tam türetmesi (hesap grafı ile)

Amaç: kayıp *L* için ∂*L*/∂*x*ᵢ, ∂*L*/∂*γ*, ∂*L*/∂*β*. Üst katmandan gelen gradyanı *g*ᵢ = ∂*L*/∂*y*ᵢ diye adlandır (bilinen sayılar).

Önce ileri geçişi atomik düğümlere böl (Şekil 3). Ders 3.1'deki gibi her düğümün yerel türevini yaz, sonra zincir kuralını (chain rule) uygula. Kritik nokta: *x*ᵢ kaybı **üç ayrı yoldan** etkiler. Ders 3.1'de öğrendiğin gibi birden çok yol varsa katkılar *toplanır*.

![BatchNorm hesap grafı; x_i üç yoldan çıkışa ulaşır](gorsel/k3-sek-03.png)

*Şekil 3. BatchNorm'un hesap grafı. *x*ᵢ çıkışa üç yoldan ulaşır: doğrudan (mavi), batch ortalaması *μ* üzerinden (yeşil), batch varyansı *v* ve *s* üzerinden (turuncu). Geri geçiş üç katkıyı toplar.*

Düğümler (*v* varyansı, *s* ters standart sapmayı gösterir):

![Formül: \mu=\frac1m\sum_j x_j,\quad d_i = x_i-\mu,\quad v=\frac1m\sum_j d_j^{2},\quad s=(v+\epsilon)^{-1/2},\quad \hat{x}_i = d_i\,s,\quad y_i=\gamma\hat{x}_i+\beta](gorsel/k3-form-07.png)

Adımları sondan başa doğru ilerleyelim.

![Türetme kartı: 4. Geri geçişin tam türetmesi (hesap grafı ile)](gorsel/k3-tur-01.png)

*Türetme kartı: Geri geçişin tam türetmesi (hesap grafı ile) (adımlar numaralı).*

**Makaledeki altı formülle karşılaştırma.** Ioffe ve Szegedy (Bölüm 3) grafı biraz farklı böler: `σ_B^2`'yi *x* ve `μ_B`'nin doğrudan fonksiyonu sayar, ayrı bir *s* düğümü kullanmaz. Makalenin altı kısmi türevi (ℓ yerine *L*, ∂ℓ/∂*y*ᵢ yerine *g*ᵢ yazdık):

![Formül: \frac{\partial L}{\partial\hat{x}_i}=g_i\,\gamma,\qquad \frac{\partial L}{\partial\sigma_B^2}=\sum_i\frac{\partial L}{\partial\hat{x}_i}(x_i-\mu_B)\cdot\Big(-\tfrac12\Big)(\sigma_B^2+\epsilon)^{-3/2}](gorsel/k3-form-08.png)

![Formül: \frac{\partial L}{\partial\mu_B}=\Big(\sum_i\frac{\partial L}{\partial\hat{x}_i}\cdot\frac{-1}{\sqrt{\sigma_B^2+\epsilon}}\Big)+\frac{\partial L}{\partial\sigma_B^2}\cdot\frac{\sum_i -2(x_i-\mu_B)}{m}](gorsel/k3-form-09.png)

![Formül: \frac{\partial L}{\partial x_i}=\frac{\partial L}{\partial\hat{x}_i}\cdot\frac{1}{\sqrt{\sigma_B^2+\epsilon}}+\frac{\partial L}{\partial\sigma_B^2}\cdot\frac{2(x_i-\mu_B)}{m}+\frac{\partial L}{\partial\mu_B}\cdot\frac1m,\qquad \frac{\partial L}{\partial\gamma}=\sum_i g_i\hat{x}_i,\qquad \frac{\partial L}{\partial\beta}=\sum_i g_i](gorsel/k3-form-10.png)

Eşleme: `∂L/∂σ_B^2` bizim ∂*L*/∂*v*'mizdir (adım 4; `d_i = x_i − μ_B`, `s = (σ_B^2 + ε)^(−1/2)`). ∂*L*/∂*x*ᵢ'nin üç terimi bizim doğrudan, varyans ve ortalama yollarımızdır (adım 7). `∂L/∂μ_B`'nin ikinci terimi `Σ_i (x_i − μ_B) = 0` olduğundan sıfırdır; makale bu terimi sadeleştirmeden yazar, biz adım 6'da attık. Son sonuç aynıdır.

> **Sonuç.** `dL/dx_i = s [ g^_i - mean(g^) - x^_i * mean(g^ x^) ]`, burada çubuk batch ortalamasıdır, *ĝ* = *γg*, *s* = 1/√(*σ*² + *ε*). Ayrıca ∂*L*/∂*β* = Σ *g*ᵢ, ∂*L*/∂*γ* = Σ *g*ᵢ*x̂*ᵢ. Kodda tek satırdır.

#### 5. Sonucu okumak

Formül şunu söyler: gelen gradyan *ĝ* üzerinden önce *ortalaması* çıkarılır, sonra **x̂* yönündeki bileşeni* çıkarılır. Geriye kalan gradyan, "1 vektörüne" ve "*x̂* vektörüne" dik olur. Kontrol:

![Formül: \sum_i \frac{\partial L}{\partial x_i} = s\Big[\sum_i\hat g_i - m\,\overline{\hat g} - \overline{\hat g\hat{x}}\sum_i\hat{x}_i\Big] = s\,[\,m\overline{\hat g}-m\overline{\hat g}-0\,]=0](gorsel/k3-form-11.png)

Çünkü Σᵢ *x̂*ᵢ = 0 (bölüm 2). Benzer biçimde `sum_i x^_i dL/dx_i = s [ m mean(g^ x^) - 0 - mean(g^ x^) sum_i x^_i^2 ] = s m mean(g^ x^) (1 - σ²/(σ²+ε)) ≈ 0` çıkar (Σᵢ *x̂*ᵢ² = *mσ*²/(*σ*² + *ε*) olduğunu bölüm 2'de gördük).

Anlamı: ileri geçişte *x̂* ortalamayı ve ölçeği zaten sabitler. Bu iki serbestlik yönünde gradyan olmamalı; geri geçiş bunları temizler. Ayrıca bu formül, bir örneğin gradyanının *öbür örneklere de* bağlı olduğunu gösterir (ortalama terimleri). BatchNorm örnekleri birbirine bağlar.

> **Sonuç.** BatchNorm'dan geçen gradyan, batch üzerinde toplamı sıfırdır: Σᵢ ∂*L*/∂*x*ᵢ = 0. Sabit bir gradyan (ör. *L* = Σ *y*ᵢ) BatchNorm'dan geçince tam sıfır olur.

#### 6. BatchNorm öncesindeki sapma neden gereksiz

Doğrusal katmanın çıkışı *z*ᵢ = *w*ᵀ*u*ᵢ + *b* olsun (*u*ᵢ katmanın girdisi, *b* sapma). BatchNorm'a girer. *z*'nin ortalaması *z̄* = *w*ᵀ*ū* + *b*. Ortalama çıkarılınca:

![Formül: z_i-\bar z = (w^\top u_i + b) - (w^\top\bar u + b) = w^\top u_i - w^\top\bar u](gorsel/k3-form-12.png)

*b* sadeleşti. Çıktı *b*'ye hiç bağlı değildir. Bu yüzden ∂*L*/∂*b* = Σᵢ ∂*L*/∂*z*ᵢ = 0 (bölüm 5'teki toplam sıfır sonucu). Sapmanın işini BatchNorm'un *β*'sı yapar. Sapmayı kaldırmak (`bias=False`) parametre ve bellek tasarrufudur; zararı yoktur.

> **Sonuç.** BatchNorm'dan hemen önceki sapma *b* çıktıyı değiştirmez ve gradyanı tam sıfırdır: ∂*L*/∂*b* = Σᵢ ∂*L*/∂*z*ᵢ = 0. Sapmanın işini *β* yapar.

#### 7. Evrişim katmanında hangi eksenler

Evrişimli çıkışın şekli (*N*, *C*, *H*, *W*) (batch, kanal, yükseklik, genişlik). Evrişim aynı çekirdeği her konumda uygular; bir kanalın tüm konumları aynı özelliğin örnekleridir. Bu yüzden BatchNorm **kanal başına bir** *μ* ve *σ*² alır; ortalama *N*, *H*, *W* eksenleri üzerinden hesaplanır:

![Formül: \mu_c = \frac{1}{NHW}\sum_{n,h,w} x_{n,c,h,w},\qquad m = N\cdot H\cdot W](gorsel/k3-form-13.png)

Parametre sayısı: *γ* ve *β* kanal başına birer tane, yani 2*C* eğitilebilir sayı. Hareketli ortalamalar da 2*C* sayıdır ama bunlar parametre değil *buffer*'dır (gradyan almaz, `state_dict`'te kaydedilir). Tamamen bağlı ((*N*, *C*)) girdide *m* = *N*'dir. Geri geçiş formülü aynı kalır; toplamlar yine *m* elemanlı gruplar üzerindedir (Şekil 4).

![Evrişimde BatchNorm: bir kanalın tüm örnekleri ve konumları tek grup](gorsel/k3-sek-04.png)

*Şekil 4. Evrişimde BatchNorm: seçili kanalın (mavi) tüm örnekleri ve tüm konumları tek bir gruptur. Bu grup *m* = *N*·*H*·*W* değerden oluşur ve tek bir *μ*, *σ*² çiftini belirler.*

#### 8. Küçük batch'te bozulma

BatchNorm, gerçek veri dağılımının ortalamasını ve varyansını *m* örnekten *tahmin eder*. Bu bölümde *σ*² gerçek (nüfus) varyansı, *σ̂*² = (1/(*m* − 1)) Σᵢ(*x*ᵢ − *μ*)² onun yansız tahminidir (ters standart sapma *s* ile karıştırmamak için şapkalı yazıyoruz). Gauss dağılımlı veride *σ̂*²'nin varyansı bilinen bir sonuçtur: (*m* − 1)*σ̂*²/*σ*², *m* − 1 serbestlik dereceli ki-kare dağılımına uyar; ki-karenin varyansı 2(*m* − 1) olduğundan

![Formül: \mathrm{Var}(\hat\sigma^2) = \frac{\sigma^4}{(m-1)^2}\cdot 2(m-1) = \frac{2\sigma^4}{m-1} \quad\Rightarrow\quad \frac{\mathrm{std}(\hat\sigma^2)}{\sigma^2} = \sqrt{\frac{2}{m-1}}](gorsel/k3-form-14.png)

Yani varyans tahmininin göreli hatası √(2/(*m* − 1)). *m* = 2 için 1,41 (hata ölçeğin kendisinden büyük); *m* = 8 için 0,53; *m* = 32 için 0,25; *m* = 256 için 0,09. Benzer biçimde ortalama tahmininin standart sapması *σ*/√*m*'dir. Küçük batch'te her adımda normalizasyon gürültülü olur.

![Varyans tahmininin göreli hatası batch boyutuna göre](gorsel/k3-sek-05.png)

*Şekil 5. Varyans tahmininin göreli standart sapması √(2/(*m* − 1)) (çizgi) ve 20 000 Gauss batch'inden ölçülen değerler (noktalar). Eksenler: *m* logaritmik. Küçük *m*'de BatchNorm'un normalizasyonu güvenilmez.*

Sonuçlar:

- Batch'te tek değer varsa (*m* = 1) varyans 0 olur ve *x̂* = 0 çıkar; PyTorch bu durumda hata verir.
- Eğitim ile çıkarım arasındaki fark büyür: eğitimde gürültülü batch istatistiği, çıkarımda düzgün hareketli ortalama.
- Gürültünün bir yararı vardır: hafif düzenlileştirme etkisi. Bu etki batch küçüldükçe artar ama kararlılık pahasınadır.
- Çözüm yolları: büyük batch, **çok GPU'da senkron istatistik** (SyncBatchNorm, Ders 3.6) ya da batch'e bağlı olmayan normalizasyon (LayerNorm, GroupNorm; Konu 4).

> **Sonuç.** Gauss veride yansız varyans tahmininin göreli hatası √(2/(*m* − 1)); ortalama tahmininin standart sapması *σ*/√*m*. Batch küçüldükçe BatchNorm'un normalizasyonu gürültülü olur.

#### 9. BatchNorm neden çalışır? Bir eleştiri

Makale şu açıklamayı yaptı: eğitim sırasında bir katmanın girdi dağılımı sürekli değişir; buna **iç kovaryans kayması** (internal covariate shift) dediler. BatchNorm bu kaymayı azaltır, böylece eğitim hızlanır.

Santurkar ve arkadaşları (2018, "How Does Batch Normalization Help Optimization?") bu açıklamayı sınadı. İki bulgu öne çıkar:

- BatchNorm'dan hemen sonra *kasıtlı* olarak her aktivasyona gürültü eklediler. Gürültünün ortalaması sıfırdan, varyansı birden farklıydı ve dağılımı her adımda değişiyordu (kovaryans kaymasını artırdılar). Bu "gürültülü BatchNorm" ağı, standart BatchNorm ağıyla neredeyse aynı başarıyı verdi ve BatchNorm'suz ağdan belirgin biçimde iyi eğitildi. Demek ki kaymanın azalması başarının nedeni olamaz. Kendi (gradyana dayalı) kayma ölçümlerinde BatchNorm'lu ağların kayması çoğu zaman benzer, hatta daha büyüktü.
- BatchNorm kayıp yüzeyini ve gradyanı *daha pürüzsüz* yapar: kaybın Lipschitz sabiti ve gradyanın (etkin) Lipschitz sabiti küçülür. Gradyan yönü adım boyunca daha tutarlı kalır, bu yüzden daha büyük öğrenme oranı güvenle kullanılır.

Bu makale bu listedeki kaynaklardan biri değildir; adı ve yılı yukarıdadır. Güncel görüş şöyle özetlenebilir: BatchNorm'un yararı, kayıp yüzeyini pürüzsüzleştirmesi, büyük öğrenme oranına izin vermesi ve gradyan ölçeğini kontrol etmesidir. Kesin ve tek bir kuramsal açıklama üzerinde uzlaşma yoktur. Bu dersin iddiası yalnız şudur: iç kovaryans kayması açıklaması deneyle zayıflatıldı; BatchNorm yine de pratikte çok işe yarar.

### Elle örnek

Bir özellik, batch'te *m* = 4 örnek: *x* = [1, 3, 5, 7]. Parametreler *γ* = 2, *β* = 1. Basitlik için *ε* = 0 alalım (kodda 10⁻⁵; fark ihmal edilebilir). Üst katmandan gelen gradyan *g* = [1, 0, −1, 2]. Sayılar dört ondalığa yuvarlandı; son hanelerde ±0,0001 fark olabilir.

#### İleri geçiş

![Türetme kartı: İleri geçiş](gorsel/k3-tur-02.png)

*Türetme kartı: İleri geçiş (adımlar numaralı).*

#### Geri geçiş (hesap grafı adımlarıyla)

![Türetme kartı: Geri geçiş (hesap grafı adımlarıyla)](gorsel/k3-tur-03.png)

*Türetme kartı: Geri geçiş (hesap grafı adımlarıyla) (adımlar numaralı).*

#### Kısa formülle aynı sonuç

Sonuç formülü: `s [ g^_i - mean(g^) - x^_i * mean(g^ x^) ]`. Ortalamalar: `mean(g^) = 4/4 = 1`; `mean(g^ x^) = 1,7889/4 = 0,4472`. Birinci eleman: 0,4472[2 − 1 − (−1,3416)(0,4472)] = 0,4472·1,6 = 0,7155. İkinci: 0,4472[0 − 1 − (−0,4472)(0,4472)] = 0,4472·(−0,8) = −0,3578. Üçüncü: 0,4472[−2 − 1 − (0,4472)(0,4472)] = 0,4472·(−3,2) = −1,4311. Dördüncü: 0,4472[4 − 1 − (1,3416)(0,4472)] = 0,4472·2,4 = 1,0733. İki yol aynı sonucu verir.

#### Kontroller

- Σᵢ ∂*L*/∂*x*ᵢ = 0,7155 − 0,3578 − 1,4311 + 1,0733 = −0,0001 ≈ 0. Beklenen sıfır.
- Merkezi farkla sayısal gradyan (*h* = 10⁻⁶): [0,7155, −0,3578, −1,4311, 1,0733]. Eşleşiyor.

### Kod: sıfırdan

Aşağıdaki NumPy kodu şunları yapar: (1) (*N*, *C*) ve (*N*, *C*, *H*, *W*) girdileri aynı sınıfla işler; (2) geri geçişi hem kısa formülle hem hesap grafı adımlarıyla yazar; (3) sayısal gradyanla karşılaştırır; (4) hareketli ortalamaları ve eğitim/çıkarım farkını gösterir; (5) sapmanın gereksiz olduğunu doğrular.

Dikkat: gradyan denetiminde *L* = Σ *y* kullanılmaz. Bölüm 5'e göre bu durumda ∂*L*/∂*x* tam sıfırdır ve test hiçbir şeyi sınamaz. Sabit rastgele ağırlıklarla *L* = Σ *w* *y* kullanıyoruz.

```
import numpy as np

class BatchNorm:
    """Kanal ekseni 1 olan (N,C) ya da (N,C,H,W) girdi için BatchNorm."""
    def __init__(self, C, eps=1e-5, momentum=0.1):
        self.gamma = np.ones(C)            # ölçek parametresi, ilk değer 1
        self.beta = np.zeros(C)            # kayma parametresi, ilk değer 0
        self.eps, self.momentum = eps, momentum
        self.run_mean = np.zeros(C)        # hareketli ortalama (buffer, eğitilmez)
        self.run_var = np.ones(C)          # hareketli varyans (buffer)
        self.egitim = True                 # True: train() modu, False: eval() modu

    def _eksen(self, x):
        # Kanal dışındaki bütün eksenler üzerinden istatistik alınır.
        ek = tuple(i for i in range(x.ndim) if i != 1)
        sekil = [1] * x.ndim
        sekil[1] = x.shape[1]              # parametreleri x ile broadcast etmek için
        return ek, tuple(sekil)

    def ileri(self, x):
        ek, sk = self._eksen(x)
        if self.egitim:
            mu = x.mean(axis=ek, keepdims=True)          # batch ortalaması
            var = x.var(axis=ek, keepdims=True)          # yanlı varyans (1/m)
            m = x.size // x.shape[1]                     # kanal başına değer sayısı
            a = self.momentum
            self.run_mean = (1 - a) * self.run_mean + a * mu.reshape(-1)
            # PyTorch hareketli varyansa yansız (m/(m-1)) tahmini koyar
            self.run_var = (1 - a) * self.run_var + a * var.reshape(-1) * m / (m - 1)
            s = 1.0 / np.sqrt(var + self.eps)            # s = 1/sqrt(var+eps)
            xh = (x - mu) * s                            # normalleştirilmiş değer
            self.onbellek = (xh, s)                      # geri geçiş için sakla
        else:
            mu = self.run_mean.reshape(sk)               # çıkarımda sabit istatistik
            var = self.run_var.reshape(sk)
            xh = (x - mu) / np.sqrt(var + self.eps)
        return self.gamma.reshape(sk) * xh + self.beta.reshape(sk)

    def geri(self, g):
        """Kısa formül: dx = s*(gh - ort(gh) - xh*ort(gh*xh)), gh = gamma*g."""
        xh, s = self.onbellek
        ek, sk = self._eksen(g)
        self.dbeta = g.sum(axis=ek)                      # dL/dbeta  = toplam g
        self.dgamma = (g * xh).sum(axis=ek)              # dL/dgamma = toplam g*xh
        gh = g * self.gamma.reshape(sk)                  # dL/dxh
        return s * (gh - gh.mean(axis=ek, keepdims=True)
                    - xh * (gh * xh).mean(axis=ek, keepdims=True))

    def geri_graf(self, g):
        """Aynı sonuç, hesap grafının düğümlerini tek tek geçerek."""
        xh, s = self.onbellek
        ek, sk = self._eksen(g)
        m = g.size // g.shape[1]
        d = xh / s                                       # d = x - mu
        gh = g * self.gamma.reshape(sk)                  # dL/dxh
        dd = gh * s                                      # d'ye doğrudan yol
        ds = (gh * d).sum(axis=ek, keepdims=True)        # dL/ds
        dv = -0.5 * s**3 * ds                            # dL/dvar
        dd = dd + dv * 2 * d / m                         # var üzerinden gelen yol
        dmu = -dd.sum(axis=ek, keepdims=True)            # dL/dmu
        return dd + dmu / m                              # x'e doğrudan + mu yolu

def sayisal_grad(f, x, h=1e-6):
    """Merkezi farkla df/dx; x'in her elemanını sırayla oynatır."""
    gr = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        eski = x[i]
        x[i] = eski + h; fp = f()
        x[i] = eski - h; fm = f()
        x[i] = eski
        gr[i] = (fp - fm) / (2 * h)
    return gr

rng = np.random.default_rng(0)

# ---- 1) Gradyan denetimi (N,C) ----
bn = BatchNorm(3)
bn.gamma = rng.normal(1, 0.3, 3); bn.beta = rng.normal(0, 0.3, 3)
x = rng.normal(2.0, 3.0, (6, 3))
w = rng.normal(size=(6, 3))            # sabit rastgele ağırlık: L = sum(w*y)
# Dikkat: L = sum(y) alınırsa dL/dx tam sıfır çıkar (BN çıktısının toplamı hep sabit).
L = lambda: (w * bn.ileri(x)).sum()
y = bn.ileri(x)
dx = bn.geri(w)
dxg = bn.geri_graf(w)                  # önbellek sayısal türevden önce kullanılmalı
print("dx graf  vs kısa     :", np.abs(dxg - dx).max())
print("dx kısa  vs sayısal  :", np.abs(dx - sayisal_grad(L, x)).max())
print("dgamma vs sayısal    :", np.abs(bn.dgamma - sayisal_grad(L, bn.gamma)).max())
print("dbeta  vs sayısal    :", np.abs(bn.dbeta - sayisal_grad(L, bn.beta)).max())
print("sum_i dx_i (kanal başı):", dx.sum(axis=0).round(12))

# ---- 2) Evrişim biçimi (N,C,H,W): istatistik N,H,W üzerinden ----
bc = BatchNorm(4)
xc = rng.normal(5.0, 2.0, (8, 4, 5, 5))
yc = bc.ileri(xc)
print("conv y ortalama (kanal):", yc.mean(axis=(0, 2, 3)).round(6))
print("conv y varyans  (kanal):", yc.var(axis=(0, 2, 3)).round(4))
print("kanal başı m = N*H*W   :", 8 * 5 * 5)
xs = rng.normal(size=(2, 4, 3, 3)); ws = rng.normal(size=xs.shape)
bc2 = BatchNorm(4); bc2.gamma = rng.normal(1, .2, 4)
Lc = lambda: (ws * bc2.ileri(xs)).sum()
bc2.ileri(xs); dxc = bc2.geri(ws)
print("conv dx vs sayısal    :", np.abs(dxc - sayisal_grad(Lc, xs)).max())

# ---- 3) Hareketli ortalamalar ve eğitim/çıkarım farkı ----
bn2 = BatchNorm(1)
for _ in range(100):                                   # gerçek dağılım: N(3, 2^2)
    bn2.ileri(rng.normal(3.0, 2.0, (32, 1)))
print("run_mean:", bn2.run_mean.round(3), " run_var:", bn2.run_var.round(3), "(beklenen 3 ve 4)")
a = np.array([[3.0]])
b1 = np.vstack([a, rng.normal(3, 2, (31, 1))])         # aynı örnek, farklı komşular
b2 = np.vstack([a, rng.normal(9, 2, (31, 1))])
bn2.egitim = True
print("train: aynı örnek, iki batch ->", bn2.ileri(b1)[0].round(3), bn2.ileri(b2)[0].round(3))
bn2.egitim = False
print("eval : aynı örnek, iki batch ->", bn2.ileri(b1)[0].round(3), bn2.ileri(b2)[0].round(3))

# ---- 4) BatchNorm öncesi sapma gereksizdir ----
W = rng.normal(size=(5, 3)); xin = rng.normal(size=(16, 5))
b_a, b_b = np.zeros(3), np.array([10.0, -4.0, 7.0])
bn3 = BatchNorm(3)
ya = bn3.ileri(xin @ W + b_a); yb = bn3.ileri(xin @ W + b_b)
print("sapma değişince çıktı farkı:", np.abs(ya - yb).max())
dz = bn3.geri(rng.normal(size=ya.shape))               # dL/d(W x + b)
print("dL/db = sum_i dz_i        :", dz.sum(axis=0).round(12))
```

Beklenen çıktı (bu makinede gerçekten çalıştırıldı; sayılar tohuma bağlıdır):

```
dx graf  vs kısa     : 2.7755575615628914e-16
dx kısa  vs sayısal  : 1.2157222173403426e-09
dgamma vs sayısal    : 1.1335394844991242e-09
dbeta  vs sayısal    : 7.294671533486508e-10
sum_i dx_i (kanal başı): [-0.  0.  0.]
conv y ortalama (kanal): [ 0.  0. -0.  0.]
conv y varyans  (kanal): [1. 1. 1. 1.]
kanal başı m = N*H*W   : 200
conv dx vs sayısal    : 3.5450831714634035e-09
run_mean: [3.106]  run_var: [3.826] (beklenen 3 ve 4)
train: aynı örnek, iki batch -> [-0.062] [-2.24]
eval : aynı örnek, iki batch -> [-0.342] [-0.342]
sapma değişince çıktı farkı: 2.220446049250313e-15
dL/db = sum_i dz_i        : [ 0. -0.  0.]
```

Çıktıyı oku:

- Kısa formül ile hesap grafı adımları 10⁻¹⁶ düzeyinde aynı sonucu verir: türetme tutarlı.
- Sayısal gradyanla fark 10⁻⁹ düzeyinde; bu merkezi farkın hata mertebesidir (Ders 3.1).
- Batch'te toplam gradyan sıfırdır (Σᵢ *dx*ᵢ = 0).
- Evrişim biçiminde her kanalın ortalaması 0, varyansı 1; kanal başına *m* = 8·5·5 = 200.
- Hareketli ortalamalar 100 adımda gerçek değerlere (3 ve 4) yaklaşır; tam oturmaz çünkü *α* = 0,1 etkin pencere yaklaşık 10 batch'tir ve her batch gürültülüdür.
- Eğitim modunda aynı örnek farklı komşularla farklı çıktı verir (−0,062 ve −2,24); çıkarım modunda iki çıktı aynıdır.
- Sapma değişince çıktı farkı 10⁻¹⁵ (yuvarlama): sapma etkisiz. ∂*L*/∂*b* = 0.

#### PyTorch karşılığı

```
import torch
import torch.nn as nn

# Linear + BatchNorm1d: sapma gereksiz, bias=False yazılır
model = nn.Sequential(
    nn.Linear(64, 128, bias=False),
    nn.BatchNorm1d(128),        # momentum=0.1, eps=1e-5 varsayılan
    nn.ReLU(),
    nn.Linear(128, 10),
)
# Evrişim: BatchNorm2d, kanal sayısı C verilir
blok = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU())

model.train()                   # istatistik batch'ten, hareketli ortalama güncellenir
# ... eğitim döngüsü ...
model.eval()                    # istatistik kayıtlı r_mu, r_var; güncelleme yok
with torch.no_grad():
    cikis = model(torch.randn(1, 64))   # tek örnek: yalnız eval modunda geçerli
```

Bu kod bu makinede çalıştırıldı (PyTorch 2.15, CPU). Çıkış şekilleri: tek örnek eval çıkışı `[1, 10]`, `blok` çıkışı `[2, 16, 8, 8]`. `BatchNorm1d` eğitim modunda kanal başına tek değer görürse `ValueError: Expected more than 1 value per channel when training` verir. Dersteki NumPy sınıfı da `nn.BatchNorm1d/2d` ile karşılaştırıldı: çıkış, *dx*, *dγ*, *dβ*, `running_mean`, `running_var` (yansız) ve eval çıkışı 10⁻¹⁴ altında örtüşür.

### Sık yapılan hatalar

**Hata 1: model.eval() unutmak.** Belirti: eğitim doğruluğu yüksek, test doğruluğu garip biçimde düşük ya da çıktı batch'in bileşimine göre oynuyor; tek örnekle hata. Neden: eğitim modu batch istatistiği kullanır; çıkarım verisi küçük ya da tek sınıflıysa istatistik bozuktur. Düzeltme: değerlendirmeden önce `model.eval()`, sonra eğitime dönerken `model.train()`. Doğrulamayı `torch.no_grad()` içinde yapmak *yetmez*: `no_grad` gradyanı kapatır, BatchNorm modunu değiştirmez.

**Hata 2: Dondurulmuş (frozen) ağda BatchNorm.** Belirti: ağırlıkları dondurup ince ayar yapıyorsun ama hareketli ortalamalar değişiyor, eski model bozuluyor. Neden: `requires_grad=False` yalnız *γ*, *β*'yı dondurur; buffer'lar train modunda her ileri geçişte güncellenir. Düzeltme: dondurulan BatchNorm katmanlarını `eval()` modunda tut.

**Hata 3: Gradyan denetiminde L = Σ y.** Belirti: sayısal ve analitik gradyan sıfır, test "geçti". Neden: BatchNorm'dan geçen sabit gradyan sıfır olur (bölüm 5). Düzeltme: rastgele sabit ağırlıkla *L* = Σ *w*ᵢ*y*ᵢ kullan.

**Hata 4: Küçük batch ve karışık batch.** Belirti: batch 2-4 iken kayıp gürültülü, doğrulama çıkarımı kararsız. Neden: istatistik gürültülü (Şekil 5). Batch örnekleri sıralıysa (hep aynı sınıf) istatistik veriyi temsil etmez. Düzeltme: batch'i büyüt, karıştır (`shuffle`), olmuyorsa GroupNorm'a geç (Konu 4).

**Hata 5: BatchNorm'dan önce sapma bırakmak.** Belirti: hata yok ama gereksiz parametre. Neden: sapma ortalama çıkarmayla silinir (bölüm 6). Düzeltme: `bias=False`.

**Hata 6: Çok GPU'da yerel istatistik.** Belirti: toplam batch 256 ama GPU başına 8 örnek; eğitim kötü. Neden: her GPU kendi *m* = 8 örneğinden istatistik alır. Düzeltme: SyncBatchNorm (Ders 3.6) ya da batch'e bağımsız normalizasyon.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Evrişim çıkışı (*N*, *C*, *H*, *W*) = (16, 32, 8, 8). BatchNorm2d her kanalın ortalamasını kaç değerden hesaplar?

a) 16 değerden (yalnız batch ekseni)

b) 1024 değerden (N·H·W)

c) 2048 değerden (C·H·W)

d) 32768 değerden (N·C·H·W)

**Soru 2.** Eğitimden sonra `model.eval()` çağırmadan bir test batch'i verirsen ne olur?

a) Gradyan hesaplanır ve ağırlıklar yanlışlıkla güncellenir

b) Hareketli ortalamalar kullanılır, çıktı her batch'te aynı kalır

c) Model ilk batch'te eval gibi çalışır, sonra eğitime geçer

d) Test örneğinin çıktısı, batch'teki öbür örneklere bağlı olur

**Soru 3.** *ε* = 0, *γ* = 1, *β* = 0 ile *x* = [1, 3, 5, 7] normalleştirilince *x* = 7 için çıktı kaçtır?

a) 1,342 = 3/√5

b) 0,600 = 3/5

c) 3,000 = 3/1

d) 0,894 = 2/√5

**Soru 4.** Bir doğrusal katman *z* = *Wu* + *b*, hemen ardından BatchNorm gelir. ∂*L*/∂*b* nedir?

a) Gelen gradyanın batch ortalaması, sıfırdan farklı bir değer

b) *γ* ile aynı, yani eğitimde en hızlı değişen parametre

c) Tam sıfır: geri geçişte gradyanın batch toplamı sıfırdır

d) Yalnız batch boyutu 1 iken sıfır, aksi hâlde sıfır değil

**Soru 5.** İç kovaryans kayması açıklamasına yöneltilen eleştirinin temel deneyi nedir?

a) BatchNorm'u tamamen kaldırıp eğitimin hiç değişmediğini göstermek

b) BatchNorm çıkışına gürültü ekleyip dağılımı kaydırmak; eğitim yine hızlı kaldı

c) BatchNorm'un yalnız küçük batch'lerde işe yaradığını deneyle göstermek

d) Hareketli ortalamaların hiç güncellenmediğini deneyle ölçmek

### Kendin yap

1. **Kaynağa bakmadan yaz.** (*N*, *C*) girdili bir `BatchNorm` sınıfı yaz: `ileri` (eğitim ve eval) ve `geri`. *L* = Σ *w* *y* ile sayısal gradyan denetimi yap. Beklenen: *dx*, *dγ*, *dβ* için en büyük fark 10⁻⁷'den küçük. Sonra kısa formülü kullanmadan, yalnız hesap grafı adımlarıyla geri geçişi yaz ve iki sonucu karşılaştır.
2. **Bozup ölç.** Tek özellikli *N*(0, 1) veriyle *m* ∈ {2, 8, 32, 128} batch boyutu için: hareketli ortalamayı 1000 adım biriktir; sonra yeni batch'lerde eğitim modu çıktısı ile eval modu çıktısı arasındaki ortalama mutlak farkı ölç. Beklenen: fark *m* büyüdükçe azalır, yaklaşık 1/√*m* ile orantılı. Sonucu Şekil 5'teki eğriyle karşılaştır.
3. **Medium yazısı.** Başlık önerisi: "BatchNorm'un geri geçişi: 3 satırlık formülün 9 adımlık türetmesi". Üç şekil fikri: (1) hesap grafında üç yolu üç renge boyayıp her yolun formüldeki terimini göstermek; (2) gradyanın "1" ve *x̂* yönlerinden temizlenmesini (iz düşüm) iki boyutlu bir oklarla göstermek; (3) batch boyutuna göre eğitim/çıkarım çıktı farkı grafiği (kendi ölçümün).

## Konu 4: LayerNorm, GroupNorm ve RMSNorm

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 3).** Evrişim çıkışı (*N*, *C*, *H*, *W*) olan bir katmanda BatchNorm, her kanalın ortalamasını kaç değerden hesaplar?

**Soru 2 (Konu 3).** Batch boyutu küçülünce BatchNorm neden bozulur?

**Soru 3 (Ders 3.1).** Bir değişken kayba iki ayrı yoldan etki ediyorsa türevler nasıl birleştirilir?

### Neden gerekli

Konu 3'te BatchNorm'un gücünü ve zayıflıklarını gördün. Zayıflıkların hepsi tek bir noktadan çıkar: istatistik **batch'teki öbür örneklerden** hesaplanır.

- **Küçük batch.** Tespit ve bölütlemede görüntüler büyüktür; GPU başına 1-2 görüntü sığar. İstatistik gürültülü olur (Konu 3, Şekil 5).
- **Eğitim ile çıkarım farklı.** Eğitimde batch istatistiği, çıkarımda hareketli ortalama. İki mod iki ayrı fonksiyondur; `eval()` unutmak sessiz hata üretir.
- **Diziler.** Metinde cümle uzunlukları farklıdır, dolgu (padding) vardır. Özyinelemeli (recurrent) ağda her zaman adımı için ayrı istatistik gerekir. Üretken (autoregressive) dil modelinde istatistik zaman ekseninden geçerse gelecekteki tokenlerin bilgisi şimdiki tokene sızar.
- **Örnekler birbirine bağlı.** Çıkış, batch'in bileşimine bağlıdır. Gradyan hesabı da bu yüzden batch'e bağımlıdır.

Çözüm: istatistiği *tek bir örneğin içinden* hesapla. Bu ders bu fikrin üç sürümünü anlatır:

- **LayerNorm** (Ba, Kiros ve Hinton, 2016): bir örneğin bütün özellikleri üzerinden. Transformer'ların ve dil modellerinin standardı.
- **GroupNorm** (Wu ve He, 2018): bir örneğin kanal *grupları* üzerinden. Küçük batch'li görüntü işlemede BatchNorm'a alternatif.
- **RMSNorm** (Zhang ve Sennrich, 2019): LayerNorm'dan ortalama çıkarmayı atar. Güncel büyük dil modellerinde yaygın.

Hepsinin matematiği Konu 3'teki ile aynıdır. Fark yalnız "toplamı hangi indislerin üzerinden alıyoruz" sorusunda. Bu yüzden ders, önce bu ortak çerçeveyi kurar.

### Sezgi

Her normalizasyon üç parçadır:

1. Bir **istatistik kümesi** *S* seç (tensörün hangi elemanları bir arada ortalanır).
2. *S* üzerinden `μ_S` ve `σ_S^2` hesapla; her elemandan `μ_S` çıkar, `√(σ_S^2 + ε)`'ye böl.
3. Öğrenilebilir ölçek *γ* ve kayma *β* ile yeniden ölçekle (Konu 3'teki neden aynı: ifade gücünü korumak).

Yöntemleri yalnız adım 1 ayırır. Şekil 1, (*N*, *C*, *H*, *W*) tensöründe tek bir istatistiğin hangi elemanlardan hesaplandığını gösterir. Her hücre bir (örnek, kanal) çiftidir; hücrenin içinde *H*×*W* konum vardır.

![Batch, Layer, Instance ve Group normalizasyonunun istatistik kümeleri](gorsel/k4-sek-01.png)

*Şekil 1. Aynı tensör, dört istatistik kümesi. Renkli hücreler tek bir *μ*, *σ*² çiftine girer. BatchNorm sütun boyunca, LayerNorm satır boyunca, InstanceNorm tek hücre içinde, GroupNorm satırın bir diliminde ortalar. GroupNorm'da iki renk iki ayrı istatistiktir.*

Şekilden üç çıkarım:

- BatchNorm'un kümesi *n* eksenini içerir; öbür üçünün kümesi içermez. Bu yüzden öbür üçü batch'ten bağımsızdır.
- LayerNorm = tek grup (*G* = 1) GroupNorm. InstanceNorm = her kanal ayrı grup (*G* = *C*) GroupNorm.
- Kümenin boyutu |*S*| istatistiğin güvenilirliğini belirler. InstanceNorm'da |*S*| = *H*·*W* küçüktür; tam bağlı katmanda *H* = *W* = 1 olduğundan InstanceNorm sıfır bilgi bırakır (aşağıda göreceksin).

### Matematik: adım adım

#### 1. Ortak çerçeve

*S* kümesindeki elemanlar *x*ⱼ, *j* ∈ *S* ve |*S*| = *m* olsun. Konu 3'teki gibi:

![Formül: \mu_S = \frac1m\sum_{j\in S}x_j,\qquad \sigma_S^2=\frac1m\sum_{j\in S}(x_j-\mu_S)^2,\qquad \hat{x}_j=\frac{x_j-\mu_S}{\sqrt{\sigma_S^2+\epsilon}},\qquad y_j=\gamma\,\hat{x}_j+\beta](gorsel/k4-form-01.png)

Aşağıdaki tablo her yöntemin *S*'sini, istatistik sayısını ve *γ*, *β* şeklini verir (*γ*, *β* *S*'den bağımsız olarak aşağıdaki eksende öğrenilir).

![Tablo](gorsel/k4-tab-01.png)

Not: PyTorch'ta `nn.LayerNorm(normalized_shape)` son eksenler üzerinden normalleştirir ve *γ*, *β* `normalized_shape` şeklindedir (eleman başına). `nn.GroupNorm(G, C)` ise kanal başına *γ*, *β* kullanır. Dizilerde (transformer) tablonun son satırı geçerlidir: her token kendi *D* boyutlu vektörü üzerinden normalleşir.

#### 2. LayerNorm

Tek bir örnek, *D* özellik: *x* ∈ ℝᴰ.

![Formül: \mu=\frac1D\sum_{j=1}^{D}x_j,\qquad \sigma^2=\frac1D\sum_{j=1}^{D}(x_j-\mu)^2,\qquad y_j=\gamma_j\,\frac{x_j-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_j](gorsel/k4-form-02.png)

Burada *γ*ⱼ, *β*ⱼ özellik başına öğrenilir (BatchNorm'daki kanal başına parametrenin karşılığı; makalede kazanç *g* ve sapma *b* adını taşır). Makalenin formülünde *ε* yoktur; PyTorch 10⁻⁵ ekler. Makale normalizasyonu doğrusal katmanın toplam girdisine, aktivasyondan önce uygular. *μ* ve *σ*² yalnız bu örneğin değerlerinden gelir. Sonuçlar:

- Çıkış, batch'teki öbür örneklerden bağımsızdır. Batch boyutu 1 olabilir.
- Eğitimde ve çıkarımda **aynı** formül uygulanır. Hareketli ortalama yoktur; `train()`/`eval()` farkı yoktur.
- Bedeli: çıkarımda istatistik her örnek için yeniden hesaplanır. BatchNorm'un çıkarımda doğrusal katmana katlanması (Konu 3, bölüm 3) LayerNorm'da *yapılamaz*.

**Geri geçiş.** Konu 3, bölüm 4'teki türetme hiçbir yerde "*i* batch örneğidir" demedi. Yalnız şunu kullandı: *m* elemanlı bir küme üzerinde *μ*, *v*, *s* hesaplanıyor ve toplamlar bu küme üzerinde alınıyor. Sözlük: *i* → *j*, *m* → *D*, toplamlar *j* = 1..*D* üzerinden. *ĝ*ⱼ = *γ*ⱼ*g*ⱼ ile (*g*ⱼ = ∂*L*/∂*y*ⱼ):

![Formül: \frac{\partial L}{\partial x_j}=s\Big[\hat g_j-\frac1D\sum_{k=1}^{D}\hat g_k-\hat{x}_j\,\frac1D\sum_{k=1}^{D}\hat g_k\hat{x}_k\Big],\qquad s=\frac{1}{\sqrt{\sigma^2+\epsilon}}](gorsel/k4-form-03.png)

Parametre gradyanlarında toplam, *öbür* eksenler üzerinden alınır (örnekler, tokenler): `∂L/∂γ_j = Σ_(n,t) g_(n,t,j)x̂_(n,t,j)` ve `∂L/∂β_j = Σ_(n,t) g_(n,t,j)`.

Bu formülün bir yorumu daha var. Geri geçiş *J*ᵀ*ĝ* çarpımını verir (*J* = ∂*x̂*/∂*x*). Formülü *ĝ*'nin doğrusal fonksiyonu olarak yazarsak matris çıkar; matris simetrik olduğundan *J* = *J*ᵀ:

![Formül: \frac{\partial \hat{x}}{\partial x} = s\Big(I-\frac1D\mathbf{1}\mathbf{1}^\top-\frac1D\,\hat{x}\hat{x}^\top\Big)=s\,P](gorsel/k4-form-04.png)

Burada **1** bütün elemanları 1 olan vektördür. *ε* = 0 için Σⱼ *x̂*ⱼ = 0 ve ‖*x̂*‖² = *D* olduğundan *u* = **1**/√*D* ve *v* = *x̂*/√*D* birbirine dik birim vektörlerdir. *P* = *I* − *uu*ᵀ − *vv*ᵀ bu iki yönü söküp atan bir **dik iz düşümdür** (*P*² = *P*, normu 1). Yani LayerNorm'un Jacobian'ı, iki yönü (sabit kaydırma ve çıkışın kendi yönü) siler ve 1/*σ* ile ölçekler. Bölüm 7'de buna ihtiyaç duyacağız.

> **Sonuç.** LayerNorm: *y* = *γ*⊙(*x* − *μ*)/√(*σ*² + *ε*) + *β*, istatistik örnek içinden. Geri geçiş Konu 3'teki formülün aynısıdır; toplamlar özellik ekseni üzerindedir. Jacobian'ı *s* *P*; *P* bir dik iz düşüm. Eğitim ve çıkarım aynıdır.

#### 3. GroupNorm

Kanalları ardışık *G* gruba böl; her grupta *C*/*G* kanal vardır (*C*, *G*'ye tam bölünmelidir). Örnek *n* ve grup *g* için:

![Formül: \mu_{n,g}=\frac{1}{(C/G)HW}\sum_{c\in g}\sum_{h,w}x_{n,c,h,w},\qquad \hat{x}_{n,c,h,w}=\frac{x_{n,c,h,w}-\mu_{n,g(c)}}{\sqrt{\sigma^2_{n,g(c)}+\epsilon}},\qquad y=\gamma_c\hat{x}+\beta_c](gorsel/k4-form-05.png)

*g*(*c*) kanal *c*'nin grubudur. `γ_c, β_c` kanal başınadır. Uç durumlar: *G* = 1 için istatistik kümesi LayerNorm'unki olur (fark: *γ*, *β* kanal başına); *G* = *C* için InstanceNorm olur.

Wu ve He (2018) varsayılan olarak *G* = 32 kullandı. Sezgileri: SIFT ve HOG gibi klasik öznitelikler zaten grup grup normalleştirilir; derin ağın kanalları da frekans, şekil, aydınlatma, doku gibi etkenlere göre gruplanabilir (ör. bir filtre ile yatay aynası benzer yanıt dağılımı verir). Grup içi istatistik bu benzer kanalları birlikte ölçekler. Makale GroupNorm'un hata oranının batch boyutundan neredeyse bağımsız kaldığını, BatchNorm'un ise batch küçülünce belirgin kötüleştiğini bildirir: ImageNet'te ResNet-50, GPU başına 2 görüntüyle GroupNorm %24,1, BatchNorm %34,7 hata verir (32'den 2'ye kadar GroupNorm %24,0-24,2 arasında kalır). Geri geçiş: LayerNorm formülü, her (örnek, grup) kümesi için ayrı uygulanır (kümeler birbirinden ayrık olduğundan sonuçlar bağımsızdır).

**InstanceNorm** (Ulyanov ve ark., 2016) *S* = {(*h*, *w*)} üzerinden, her (örnek, kanal) çifti için hesaplar. Stil aktarımı ve görüntü üretiminde kullanılır: bir görüntünün kanal başına kontrast ve ortalamasını silmek, stili silmek gibidir. Sınıflandırmada nadiren tercih edilir: kanalın küresel ortalaması sınıf bilgisi taşıyabilir ve InstanceNorm onu siler.

#### 4. RMSNorm

LayerNorm iki iş yapar: ortalamayı çıkarır (yeniden ortalama, re-centering) ve ölçeği standartlaştırır (yeniden ölçekleme, re-scaling). Zhang ve Sennrich (2019) birincinin gereksiz olduğunu, asıl yararın ölçek değişmezliğinden geldiğini savundu ve ortalamayı attı:

![Formül: \mathrm{RMS}(x)=\sqrt{\frac1D\sum_{j=1}^{D}x_j^2+\epsilon},\qquad y_j=\gamma_j\,\frac{x_j}{\mathrm{RMS}(x)}](gorsel/k4-form-06.png)

(RMS: kök ortalama kare, root mean square). Genelde *β* yoktur. LayerNorm ile ilişki için bir özdeşlik gerekli:

![Formül: \frac1D\sum_j x_j^2=\sigma^2+\mu^2](gorsel/k4-form-07.png)

İspat: Σⱼ(*x*ⱼ − *μ*)² = Σⱼ *x*ⱼ² − 2*μ* Σⱼ *x*ⱼ + *Dμ*². Σⱼ *x*ⱼ = *Dμ* olduğundan orta terim −2*Dμ*² olur; toplam Σⱼ *x*ⱼ² − *Dμ*². *D*'ye bölünce *σ*² = (1/*D*) Σⱼ *x*ⱼ² − *μ*². Yani RMS² = *σ*² + *μ*² + *ε*. Sonuçlar:

- *μ* = 0 ise RMS = *σ* ve RMSNorm = LayerNorm (*β* = 0 ile). Kodda doğrulayacağız.
- *μ* ≠ 0 ise RMSNorm, vektörün ortalama bileşenini *korur*: çıktının ortalaması 0 değildir.
- Hesap: bir azaltma (reduction) ve bir çıkarma işlemi daha az. Makale çeşitli modellerde çalışma süresinde %7 ile %64 arasında kısalma bildirir; kazanç modele ve uygulamaya bağlıdır.

Makaleyle üç ayrıntı. (1) Makalenin formülünde *ε* yoktur: RMS(*a*) = √((1/*n*) Σᵢ *a*ᵢ²); *ε* sıfıra bölmeyi önlemek için uygulamalarda eklenir. (2) Sapma isteğe bağlıdır: katman *y* = *f*(*Wx*/RMS(*a*)⊙*g* + *b*) biçimindedir; *b* normalizasyondan sonra eklenir (*g* bizim *γ*'mızdır). (3) Gerekçe: yazarlar ortalama çıkarmanın gizli durumların ve gradyanların varyansını azaltmadığını, LayerNorm'un başarısını yeniden ölçeklemeye karşı değişmezliğin açıkladığını savunur; yeniden ortalamaya karşı değişmezliği "vazgeçilebilir" sayar. Bu bir varsayımdır; makale onu deneyle destekler, ispatlamaz.

**pRMSNorm.** Makale ikinci bir sürüm önerir: RMS'yi yalnız ilk *p*% elemandan tahmin et, `mean-RMS(a) = sqrt((1/k) * sum_{i=1..k} a_i^2)`, *k* = ⌈*n*·*p*⌉. Deneylerin çoğunda *p* = %6,25 kullanılır. Fikir: elemanlar bağımsız ve benzer dağılımlıysa kısmi örnek RMS'yi yeterince iyi tahmin eder. Makale bu sürümün beklenen hız kazancını her zaman vermediğini de bildirir.

**Geri geçiş.** `r = (mean(x^2) + ε)^(-1/2)` olsun, `mean(x^2) = (1/D) * sum_j x_j^2`; *x̃*ⱼ = *x*ⱼ*r*; *y*ⱼ = *γ*ⱼ*x̃*ⱼ; *ĝ*ⱼ = *γ*ⱼ*g*ⱼ. Adımlar:

![Türetme kartı: 4. RMSNorm](gorsel/k4-tur-01.png)

*Türetme kartı: RMSNorm (adımlar numaralı).*

![Formül: \frac{\partial L}{\partial x_i}=r\Big[\hat g_i-\tilde x_i\,\frac1D\sum_{j=1}^{D}\hat g_j\tilde x_j\Big],\qquad \frac{\partial L}{\partial\gamma_j}=\sum_{n,t}g_{n,t,j}\,\tilde x_{n,t,j}](gorsel/k4-form-08.png)

LayerNorm formülüyle karşılaştır: LayerNorm'da bir terim fazla vardı, −(1/*D*) Σⱼ *ĝ*ⱼ (gradyanın ortalaması çıkarılır). RMSNorm'da yok, çünkü ileri geçişte ortalama çıkarılmadı. Jacobian: *r* (*I* − *x̃x̃*ᵀ/*D*); bu da bir dik iz düşümdür (yalnız *x̃* yönünü siler, çünkü ‖*x̃*‖² = *D* ve *ε* = 0).

> **Sonuç.** RMSNorm: *y* = *γ*⊙*x*/RMS(*x*). Geri geçiş: `r [ g^ - x~ * mean(g^ x~) ]`. LayerNorm'dan farkı: ortalama çıkarma yok, gradyandan ortalama çıkarma yok. Özdeşlik: RMS² = *σ*² + *μ*².

#### 5. Eğitim ve çıkarımda aynı davranış

LayerNorm, GroupNorm, InstanceNorm ve RMSNorm hareketli ortalama tutmaz. Tek bir örnek, tek bir ileri geçişle normalleşir. Sonuçları:

- `model.train()` ile `model.eval()` bu katmanların çıktısını değiştirmez (değişen yalnız dropout gibi öbür katmanlardır).
- Örnek sayısı 1 olabilir; padding'li ya da farklı uzunlukta diziler sorun çıkarmaz (dolgu konumları yalnız kendi tokenlerinin istatistiğini etkiler).
- Dağıtık eğitimde SyncBatchNorm gibi bir ek iletişim gerekmez.

#### 6. Ağırlık ölçeğine değişmezlik ve etkin öğrenme oranı

Bir doğrusal katmanın ardından normalizasyon gelsin: *z* = *Wx*, *y* = Norm(*z*). *W*'yu *a* > 0 ile çarpalım. *z* → *az*; ortalama *μ* → *aμ*; standart sapma *σ* → *aσ*. *ε* = 0 alınırsa:

![Formül: \frac{az-a\mu}{a\sigma}=\frac{z-\mu}{\sigma}\quad\Rightarrow\quad \mathrm{Norm}(aWx)=\mathrm{Norm}(Wx)](gorsel/k4-form-09.png)

RMSNorm için RMS(*az*) = *a* RMS(*z*) olduğundan aynı sonuç. Yani kayıp *L*(*W*), *W*'nun *ölçeğine* bağlı değildir: *L*(*aW*) = *L*(*W*) (*ε* çok küçük olduğu sürece). Üç sonuç türetelim.

![Türetme kartı: 6. Ağırlık ölçeğine değişmezlik ve etkin öğrenme oranı](gorsel/k4-tur-02.png)

*Türetme kartı: Ağırlık ölçeğine değişmezlik ve etkin öğrenme oranı (adımlar numaralı).*

**Etkin öğrenme oranı.** *Ŵ* = *W*/‖*W*‖ birim yönü olsun. Adım 2'de *a* = 1/‖*W*‖ alırsak ∇*L*(*Ŵ*) = ‖*W*‖∇*L*(*W*), yani ∇*L*(*W*) = ∇*L*(*Ŵ*)/‖*W*‖. Adımın boyu *η*‖∇*L*(*W*)‖ = *η*‖∇*L*(*Ŵ*)‖/‖*W*‖. Yön değişimi (açı Δ*φ*; parametre simgesi *θ* ile karışmasın diye *φ*) yaklaşık adım boyunun ‖*W*‖'ya oranıdır:

![Formül: \Delta\varphi\approx\frac{\eta\,\|\nabla L(\hat W)\|}{\|W\|^2}\quad\Rightarrow\quad \eta_{\text{etkin}}=\frac{\eta}{\|W\|^2}](gorsel/k4-form-10.png)

Yani ağırlık normu büyüdükçe yön değişimi küçülür: öğrenme oranı kendiliğinden azalır. Bu, ağırlık sönümünün (Ders 3.3) normalizasyonlu ağlarda neden "öğrenme oranını ayarlayan" bir mekanizma gibi davrandığının da nedenidir: sönüm normu geri çeker, norm ile etkin oran dengeye gelir. Bu dengenin kuramı bu derste türetilmez. Kaynak: LayerNorm makalesi (Bölüm 5.2.2) ağırlık vektörünün büyümesiyle "örtük öğrenme oranı azalması"nı Fisher bilgisi üzerinden gösterir; RMSNorm makalesi (Bölüm 4.2) gradyanın ağırlık ölçeğiyle ters orantılı olmasını "örtük öğrenme oranı uyarlayıcısı" diye adlandırır.

> **Sonuç.** Normalizasyondan önceki *W* için *L*(*aW*) = *L*(*W*); ∇*L* ⊥ *W*; ∇*L*(*aW*) = ∇*L*(*W*)/*a*. Düz SGD'de ‖*W*‖ hiç azalmaz: ‖*W*′‖² = ‖*W*‖² + *η*²‖∇*L*‖². Etkin öğrenme oranı *η*/‖*W*‖².

Bu değişmezlik *yalnız normalizasyondan önceki ağırlıklar* için geçerlidir. *γ*, *β*, son sınıflandırma katmanı ve normalizasyonsuz katmanların ağırlıkları ölçeğe duyarlıdır. Ayrıca değişmezlik türüne göre yöntemler ayrılır. Aşağıdaki tablo kodda sayısal olarak doğrulanır (✓: çıktı değişmez):

![Tablo](gorsel/k4-tab-02.png)

Nedenler: BatchNorm özellik başına normalleştirir; bir satır (bir çıkış özelliği) kendi ölçeğini siler. LayerNorm ve RMSNorm çıkış özelliklerini *birlikte* normalleştirir; tek satırın ölçeği özellikler arası oranı değiştirir. Her satıra aynı *u* eklemek *z*'ye *u*ᵀ*x* sabitini ekler; bu sabit bir örnekte bütün özelliklerde aynıdır ve LayerNorm'un ortalama çıkarması onu siler, RMSNorm silmez. Bu tablo bu derste kodla ölçüldü. Aynı sonuçlar makalelerin Tablo 1'inde de vardır: LayerNorm makalesi BatchNorm ve LayerNorm için, RMSNorm makalesi RMSNorm için. Makalelerdeki adlar: ağırlık matrisini ölçekleme (satır 1), ağırlık vektörünü ölçekleme (satır 2), tek örneği ölçekleme (satır 3), ağırlık matrisini yeniden ortalama (satır 4).

![Ağırlık normunun büyümesi ve etkin öğrenme oranının düşmesi](gorsel/k4-sek-02.png)

*Şekil 2. Kodda ölçülen: *y* = LN(*Wx*) ağında düz SGD (*η* = 0,5) ile ağırlık normu hiç azalmaz, artar (sol). Etkin öğrenme oranı *η*/‖*W*‖² kendiliğinden düşer (sağ). Noktalar 301 adımın her birinde ölçüldü.*

#### 7. Pre-norm ve post-norm

Bir transformer ya da artık blokta (Konu 5) alt blok *F* (dikkat ya da MLP) ve normalizasyon iki biçimde yerleştirilir (Şekil 3):

![Formül: \text{post-norm:}\quad x_{l+1}=\mathrm{LN}\big(x_l+F(x_l)\big)\qquad\qquad \text{pre-norm:}\quad x_{l+1}=x_l+F\big(\mathrm{LN}(x_l)\big)](gorsel/k4-form-11.png)

![Post-norm ve pre-norm blok yerleşimleri](gorsel/k4-sek-03.png)

*Şekil 3. Post-norm (özgün Transformer): normalizasyon toplamdan sonra gelir, kimlik yolu da normalizasyondan geçer. Pre-norm: normalizasyon alt bloğun girişindedir, kimlik yolu (kenardaki ok) normalizasyonsuz akar.*

**Gradyan yolu.** Bir bloğun girişine göre türevi yazalım. Pre-norm:

![Formül: \frac{\partial x_{l+1}}{\partial x_l}=I+\frac{\partial F(\mathrm{LN}(x_l))}{\partial x_l}](gorsel/k4-form-12.png)

Birim matris terimi sayesinde gradyan çıkıştan girişe, hiçbir normalizasyon Jacobian'ına uğramadan akabilir. Bu "toplam yapısı"nı Konu 5'te ayrıntılı işleyeceğiz. Post-norm:

![Formül: \frac{\partial x_{l+1}}{\partial x_l}=s_l\,P_l\Big(I+\frac{\partial F(x_l)}{\partial x_l}\Big)](gorsel/k4-form-13.png)

Burada *s*ₗ*P*ₗ bölüm 2'deki LayerNorm Jacobian'ıdır (*s*ₗ = 1/*σ*ₗ, *σ*ₗ toplamın standart sapması; *γ* = 1 aldık, aksi hâlde soldan diag(*γ*) çarpanı da gelir). *M* blok boyunca bu çarpan *M* kez uygulanır. Her *P*ₗ normu 1 olan bir iz düşümdür; ölçek ∏ₗ *s*ₗ toplamların standart sapmalarına bağlıdır. Çarpım Konu 1'deki kaybolan/patlayan gradyan yapısına benzer. Xiong ve arkadaşları (2020) pre-norm'u icat etmedi (önceki çalışmalara atfeder); katkıları kuramsal analizdir. İlklendirme anında son katmanın ağırlık gradyanı için post-norm'da derinlikten bağımsız *O*(*d*√(ln *d*)), pre-norm'da *O*(*d*√(ln *d*/*M*)) üst sınırı verdiler (*d*: gizli boyut). Yani post-norm'da çıkışa yakın katmanların gradyanı büyüktür; bu yüzden öğrenme oranı warmup'ı gerekir. Pre-norm'da warmup'ı kaldırıp benzer son sonuca daha hızlı ulaştıklarını deneyle gösterdiler.

**Artık akımın büyüklüğü.** Pre-norm'da her blok akıma yeni bir terim *F*(LN(*x*)) ekler ve akım normalleşmez; büyüklüğü derinlikle artar. Post-norm'da her blok akımı yeniden normalleştirir; büyüklük sabit kalır (Şekil 4, kod çıktısı). Bu yüzden pre-norm modellerde son çıkıştan önce bir normalizasyon daha konur.

> **Sonuç.** Pre-norm: ∂*x*ₗ₊₁/∂*x*ₗ = *I* + ∂*F*/∂*x*; kimlik yolunda normalizasyon Jacobian'ı yok. Post-norm: *s*ₗ*P*ₗ (*I* + ∂*F*/∂*x*); her blokta bir normalizasyon Jacobian'ı çarpılır. Pre-norm akımı derinlikle büyür, post-norm akımı her blokta yeniden ölçeklenir.

![Pre-norm ve post-norm artık akımın standart sapması bloklar boyunca](gorsel/k4-sek-04.png)

*Şekil 4. Kodda ölçülen artık akım büyüklüğü (std), 12 blok, *D* = 64, rastgele ağırlıklar. Pre-norm'da akım blok başına büyür; post-norm'da her blokta yeniden 1'e çekilir. Yalnız bu yapay kurulumun sonucudur; büyüme hızı *F*'nin ölçeğine bağlıdır.*

Pratik özet: özgün Transformer ve BERT post-norm kullanır. GPT-2 ve ViT pre-norm kullanır. Güncel büyük dil modelleri (ör. LLaMA ailesi) pre-norm ve RMSNorm birlikte kullanır. Pre-norm eğitimi kolaylaştırır; bazı çalışmalarda post-norm, doğru ayarlanırsa biraz daha iyi sonuç verebilir.

#### 8. RMSNorm ile LayerNorm'un geometrisi (D=2)

*D* = 2 alalım: *x* = (*x*₁, *x*₂). RMSNorm: *y* = √2 *x*/‖*x*‖. Her vektör √2 yarıçaplı çembere ışınsal olarak taşınır. LayerNorm: önce ortalama çıkar: *x* − *μ***1** = ((*x*₁ − *x*₂)/2)(1, −1). Bu vektör *x*₁ + *x*₂ = 0 doğrusu üzerindedir. Sonra *σ* = |*x*₁ − *x*₂|/2'ye böl: sonuç ±(1, −1) (iki nokta). Şekil 5 bunu gösterir.

![D=2 için RMSNorm çembere, LayerNorm iki noktaya taşır](gorsel/k4-sek-05.png)

*Şekil 5. *D* = 2 için çıktıların geometrisi. RMSNorm (turuncu) her girdiyi (mavi) yarıçapı √2 olan çembere taşır. LayerNorm (yeşil) ortalama doğrusu *x*₁ + *x*₂ = 0 üzerindeki iki noktadan birine düşürür: çıktının ortalaması 0.*

Genel *D* için LayerNorm çıktıları, "toplamı sıfır" hiper düzlemi ile √*D* yarıçaplı küreyi kesen bir küre (boyutu *D* − 2) üzerindedir. RMSNorm çıktıları √*D* yarıçaplı kürenin (boyutu *D* − 1) tamamındadır. RMSNorm bir serbestlik derecesini daha korur: vektörün ortalama bileşenini.

#### 9. Hangi mimaride hangisi

![Tablo](gorsel/k4-tab-03.png)

Bu tablo yaygın uygulamaları özetler; kesin bir kural değildir. Her yeni görev için ölçmek gerekir.

### Elle örnek

Tek bir örnek, *D* = 4 özellik: *x* = [1, 3, 5, 7] (Konu 3'teki sayılar; orada bu dört sayı dört *örnekti*, şimdi dört *özellik*). *γ* = 1, *β* = 0, *ε* = 0. Üst gradyan *g* = [1, 0, −1, 2].

#### LayerNorm

![Türetme kartı: LayerNorm](gorsel/k4-tur-03.png)

*Türetme kartı: LayerNorm (adımlar numaralı).*

#### RMSNorm (aynı *x* ve *g*)

![Türetme kartı: RMSNorm (aynı x ve g)](gorsel/k4-tur-04.png)

*Türetme kartı: RMSNorm (aynı x ve g) (adımlar numaralı).*

#### GroupNorm: *C* = 4 kanal, *H* = *W* = 1, *G* = 2

Gruplar [1, 3] ve [5, 7]. Grup 1: *μ* = 2, *σ*² = 1, çıktı [−1, 1]. Grup 2: *μ* = 6, *σ*² = 1, çıktı [−1, 1]. Sonuç [−1, 1, −1, 1]. Karşılaştırma:

- *G* = 1: LayerNorm ile aynı, [−1,34, −0,45, 0,45, 1,34]. Kanallar arası sıralama korunur.
- *G* = 2: [−1, 1, −1, 1]. Gruplar arası fark silindi; grup içi fark korundu.
- *G* = 4 (InstanceNorm): her küme tek elemanlı, *σ*² = 0, çıktı 0/√*ε* = 0. *H* = *W* = 1 iken InstanceNorm tüm bilgiyi siler.

### Kod: sıfırdan

NumPy kodu beş iş yapar: (1) BatchNorm, LayerNorm, InstanceNorm ve GroupNorm'u tek `normalle` işleviyle, yalnız eksenleri değiştirerek yazar ve eksenleri doğrular; (2) LayerNorm ve RMSNorm sınıflarını geri geçişle birlikte yazıp sayısal gradyanla sınar; (3) ağırlık ölçeği değişmezlik tablosunu ölçer; (4) *y* = LN(*Wx*) ağında SGD ile ağırlık normunun büyümesini ve etkin öğrenme oranını izler; (5) pre-norm ve post-norm akım büyüklüğünü ölçer.

```
import numpy as np
rng = np.random.default_rng(0)

# ---------- 1) Tek işlev, farklı eksenler ----------
def normalle(x, eksen, eps=1e-5):
    mu = x.mean(axis=eksen, keepdims=True)           # istatistik kümesi S üzerinden ortalama
    var = x.var(axis=eksen, keepdims=True)           # yanlı varyans (1/|S|)
    return (x - mu) / np.sqrt(var + eps)

def bn(x):    return normalle(x, (0, 2, 3))          # kanal başına: N, H, W üzerinden
def ln(x):    return normalle(x, (1, 2, 3))          # örnek başına: C, H, W üzerinden
def inorm(x): return normalle(x, (2, 3))             # örnek ve kanal başına: H, W üzerinden
def gn(x, G):
    N, C, H, W = x.shape
    xg = x.reshape(N, G, C // G, H, W)               # kanalları G gruba böl
    return normalle(xg, (2, 3, 4)).reshape(N, C, H, W)

N, C, H, W = 4, 6, 5, 5
x = rng.normal(3.0, 2.0, (N, C, H, W))
print("küme boyutu |S|   BN:", N*H*W, " LN:", C*H*W, " IN:", H*W, " GN(G=2):", (C//2)*H*W)
print("istatistik sayısı BN:", C, " LN:", N, " IN:", N*C, " GN(G=2):", N*2)

# Her yöntemde ortalaması 0 ve varyansı 1 olan kümeyi doğrula
print("BN kanal  ort max:", abs(bn(x).mean(axis=(0,2,3))).max().round(8), " var:", bn(x).var(axis=(0,2,3)).round(3))
print("LN örnek  ort max:", abs(ln(x).mean(axis=(1,2,3))).max().round(8), " var:", ln(x).var(axis=(1,2,3)).round(3))
print("IN ö+kanal ort max:", abs(inorm(x).mean(axis=(2,3))).max().round(8))
print("GN grup   ort max:", abs(gn(x,2).reshape(N,2,-1).mean(axis=2)).max().round(8))
print("GN(G=1) == LN :", np.allclose(gn(x, 1), ln(x)))
print("GN(G=C) == IN :", np.allclose(gn(x, C), inorm(x)))

# Batch'ten bağımsızlık: 0. örneği değiştir, 1. örneğin çıktısı değişiyor mu?
x2 = x.copy()
x2[0] = rng.normal(10.0, 5.0, (C, H, W))
for ad, fn in [("BN", bn), ("LN", ln), ("IN", inorm), ("GN", lambda t: gn(t, 2))]:
    print("örnek 0 değişince örnek 1 çıktı farkı %s: %.2e" % (ad, abs(fn(x)[1] - fn(x2)[1]).max()))

# ---------- 2) LayerNorm ve RMSNorm: ileri ve geri geçiş ----------
def sayisal_grad(f, a, h=1e-6):
    gr = np.zeros_like(a)
    it = np.nditer(a, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        eski = a[i]
        a[i] = eski + h; fp = f()
        a[i] = eski - h; fm = f()
        a[i] = eski
        gr[i] = (fp - fm) / (2 * h)
    return gr

class LayerNorm:
    def __init__(self, D, eps=1e-5):
        self.gamma, self.beta, self.eps = np.ones(D), np.zeros(D), eps
    def ileri(self, x):                                  # x: (..., D); son eksen üzerinden
        mu = x.mean(-1, keepdims=True)
        var = x.var(-1, keepdims=True)
        s = 1.0 / np.sqrt(var + self.eps)
        xh = (x - mu) * s
        self.onb = (xh, s)
        return self.gamma * xh + self.beta
    def geri(self, g):
        xh, s = self.onb
        ek = tuple(range(g.ndim - 1))                    # son eksen dışındaki eksenler
        self.dbeta = g.sum(axis=ek)
        self.dgamma = (g * xh).sum(axis=ek)
        gh = g * self.gamma
        return s * (gh - gh.mean(-1, keepdims=True) - xh * (gh * xh).mean(-1, keepdims=True))

class RMSNorm:
    def __init__(self, D, eps=1e-6):
        self.gamma, self.eps = np.ones(D), eps          # beta yok
    def ileri(self, x):
        ms = (x ** 2).mean(-1, keepdims=True)            # ortalama kare
        r = 1.0 / np.sqrt(ms + self.eps)
        xt = x * r                                       # ortalama çıkarma yok
        self.onb = (xt, r)
        return self.gamma * xt
    def geri(self, g):
        xt, r = self.onb
        ek = tuple(range(g.ndim - 1))
        self.dgamma = (g * xt).sum(axis=ek)
        gh = g * self.gamma
        return r * (gh - xt * (gh * xt).mean(-1, keepdims=True))   # ortalama terimi yok

xs = rng.normal(1.0, 2.0, (3, 4, 8))                     # (B, T, D): 3 cümle, 4 token, 8 öznitelik
w = rng.normal(size=xs.shape)                            # L = sum(w * y)
for ad, katman in [("LayerNorm", LayerNorm(8)), ("RMSNorm", RMSNorm(8))]:
    katman.gamma = rng.normal(1, 0.3, 8)
    if ad == "LayerNorm": katman.beta = rng.normal(0, 0.3, 8)
    L = lambda: (w * katman.ileri(xs)).sum()
    katman.ileri(xs); dx = katman.geri(w)
    print("%-9s dx hata: %.1e  dgamma hata: %.1e" % (ad, abs(dx - sayisal_grad(L, xs)).max(),
                                                   abs(katman.dgamma - sayisal_grad(L, katman.gamma)).max()))
    if ad == "LayerNorm": print("%-9s dbeta hata: %.1e" % (ad, abs(katman.dbeta - sayisal_grad(L, katman.beta)).max()))

# Ortalama kare = var + ort^2  ve  ortalaması 0 olan girdide RMSNorm == LayerNorm (beta=0)
v = rng.normal(2.0, 3.0, 8)
print("ortalama kare = var + ort^2 :", np.isclose((v**2).mean(), v.var() + v.mean()**2))
v0 = v - v.mean()
print("ort=0 iken RMSNorm == LayerNorm:", np.allclose(RMSNorm(8, 1e-12).ileri(v0), LayerNorm(8, 1e-12).ileri(v0)))
print("ort!=0 iken fark (max)         :", abs(RMSNorm(8, 1e-12).ileri(v) - LayerNorm(8, 1e-12).ileri(v)).max().round(3))

# ---------- 3) Ağırlık ölçeğine değişmezlik ----------
E = 1e-12                                                # değişmezlik için epsilon çok küçük
LNf  = lambda z: normalle(z, (-1,), E)                   # örnek başına, çıkış öznitelikleri üzerinden
RMSf = lambda z: z / np.sqrt((z**2).mean(-1, keepdims=True) + E)
BNf  = lambda z: normalle(z, (0,), E)                    # öznitelik başına, batch üzerinden
X = rng.normal(size=(8, 5)); Wm = rng.normal(size=(6, 5)); u = rng.normal(size=5)
def fark(norm, W2, X2=None):
    X2 = X if X2 is None else X2
    return abs(norm(X2 @ W2.T) - norm(X @ Wm.T)).max()
W_tum = 3 * Wm                                           # bütün W'yu 3 ile çarp
W_sat = Wm.copy(); W_sat[0] *= 3                         # yalnız bir satırı 3 ile çarp
X_orn = X.copy(); X_orn[0] *= 3                          # yalnız bir örneği 3 ile çarp
W_kay = Wm + np.ones((6, 1)) * u                         # her satıra aynı u'yu ekle
print("%-26s %9s %9s %9s" % ("değişiklik", "BN", "LN", "RMS"))
for ad, W2, X2 in [("W -> 3W", W_tum, None), ("tek satır w_k -> 3 w_k", W_sat, None),
                   ("tek örnek x_n -> 3 x_n", Wm, X_orn), ("her satıra aynı u ekle", W_kay, None)]:
    print("%-26s %9.1e %9.1e %9.1e" % (ad, fark(BNf, W2, X2), fark(LNf, W2, X2), fark(RMSf, W2, X2)))

# ---------- 4) Etkin öğrenme oranı: y = LN(W x), SGD ----------
Xd = rng.normal(size=(16, 3)); Td = rng.normal(size=(16, 4))
Wd = rng.normal(size=(4, 3)); eta = 0.5
norm_gecmisi, kare_toplam, ic_carpim = [], 0.0, []
n0 = np.sum(Wd ** 2)
for adim in range(301):
    z = Xd @ Wd.T
    mu = z.mean(1, keepdims=True); s = 1 / np.sqrt(z.var(1, keepdims=True) + E)
    zh = (z - mu) * s                                    # LN çıkışı (gamma=1, beta=0)
    g = (zh - Td) / len(Xd)                              # dL/dzh, L = 0.5*mean(sum (zh - T)^2)
    dz = s * (g - g.mean(1, keepdims=True) - zh * (g * zh).mean(1, keepdims=True))
    dW = dz.T @ Xd
    norm_gecmisi.append(np.sqrt(np.sum(Wd ** 2)))
    ic_carpim.append(abs(np.sum(Wd * dW)))               # <W, grad> sıfır olmalı
    kare_toplam += eta ** 2 * np.sum(dW ** 2)
    if adim in (0, 50, 100, 200, 300):
        print("adım %3d  ||W|| = %.4f  etkin oran = eta/||W||^2 = %.4f  kayıp = %.4f" % (
            adim, norm_gecmisi[-1], eta / norm_gecmisi[-1] ** 2, 0.5 * np.sum((zh - Td) ** 2) / len(Xd)))
    Wd = Wd - eta * dW
print("max |<W, grad>| : %.1e" % max(ic_carpim))
print("||W_301||^2 = %.6f ; ||W_0||^2 + eta^2*toplam||grad||^2 = %.6f" % (np.sum(Wd**2), n0 + kare_toplam))

# ---------- 5) Pre-norm ve post-norm: artık akımın büyüklüğü ----------
D, DERINLIK = 64, 12
Wa = [rng.normal(0, np.sqrt(2 / D), (D, D)) for _ in range(DERINLIK)]
Wb = [rng.normal(0, np.sqrt(1 / D), (D, D)) for _ in range(DERINLIK)]
F = lambda h, i: np.maximum(h @ Wa[i].T, 0) @ Wb[i].T    # alt blok: doğrusal-ReLU-doğrusal
LN1 = lambda h: normalle(h, (-1,), 1e-5)
xp = xq = rng.normal(size=(32, D))
std_pre, std_post = [], []                               # her bloktan sonra akımın std'si
for i in range(DERINLIK):
    xp = xp + F(LN1(xp), i)                              # pre-norm : x + F(LN(x))
    xq = LN1(xq + F(xq, i))                              # post-norm: LN(x + F(x))
    std_pre.append(xp.std()); std_post.append(xq.std())
    if i in (0, 2, 5, 8, 11):
        print("blok %2d  std(pre-norm akımı) = %.2f   std(post-norm akımı) = %.2f" % (i + 1, xp.std(), xq.std()))
```

Beklenen çıktı (bu makinede gerçekten çalıştırıldı; sayılar tohuma bağlıdır):

```
küme boyutu |S|   BN: 100  LN: 150  IN: 25  GN(G=2): 75
istatistik sayısı BN: 6  LN: 4  IN: 24  GN(G=2): 8
BN kanal  ort max: 0.0  var: [1. 1. 1. 1. 1. 1.]
LN örnek  ort max: 0.0  var: [1. 1. 1. 1.]
IN ö+kanal ort max: 0.0
GN grup   ort max: 0.0
GN(G=1) == LN : True
GN(G=C) == IN : True
örnek 0 değişince örnek 1 çıktı farkı BN: 1.93e+00
örnek 0 değişince örnek 1 çıktı farkı LN: 0.00e+00
örnek 0 değişince örnek 1 çıktı farkı IN: 0.00e+00
örnek 0 değişince örnek 1 çıktı farkı GN: 0.00e+00
LayerNorm dx hata: 1.2e-09  dgamma hata: 7.1e-10
LayerNorm dbeta hata: 7.0e-10
RMSNorm   dx hata: 1.5e-09  dgamma hata: 6.1e-10
ortalama kare = var + ort^2 : True
ort=0 iken RMSNorm == LayerNorm: True
ort!=0 iken fark (max)         : 0.08
değişiklik                        BN        LN       RMS
W -> 3W                      1.0e-12   3.6e-12   3.7e-12
tek satır w_k -> 3 w_k       2.7e-13   9.1e-01   9.5e-01
tek örnek x_n -> 3 x_n       1.2e+00   3.6e-12   3.7e-12
her satıra aynı u ekle       2.4e+00   1.3e-15   2.2e+00
adım   0  ||W|| = 3.1774  etkin oran = eta/||W||^2 = 0.0495  kayıp = 3.5834
adım  50  ||W|| = 3.7512  etkin oran = eta/||W||^2 = 0.0355  kayıp = 1.9382
adım 100  ||W|| = 4.7828  etkin oran = eta/||W||^2 = 0.0219  kayıp = 2.0831
adım 200  ||W|| = 5.1410  etkin oran = eta/||W||^2 = 0.0189  kayıp = 1.9429
adım 300  ||W|| = 5.6249  etkin oran = eta/||W||^2 = 0.0158  kayıp = 1.9315
max |<W, grad>| : 1.1e-09
||W_301||^2 = 31.686702 ; ||W_0||^2 + eta^2*toplam||grad||^2 = 31.686702
blok  1  std(pre-norm akımı) = 1.38   std(post-norm akımı) = 1.00
blok  3  std(pre-norm akımı) = 2.09   std(post-norm akımı) = 1.00
blok  6  std(pre-norm akımı) = 2.77   std(post-norm akımı) = 1.00
blok  9  std(pre-norm akımı) = 3.63   std(post-norm akımı) = 1.00
blok 12  std(pre-norm akımı) = 3.87   std(post-norm akımı) = 1.00
```

Çıktıyı oku:

- Küme boyutları ve istatistik sayıları tablodakilerle aynı. *G* = 1 LayerNorm'a, *G* = *C* InstanceNorm'a eşit.
- Örnek 0 değişince örnek 1'in çıktısı yalnız BatchNorm'da değişir (fark 1,93). Öbür üçünde tam 0.
- LayerNorm ve RMSNorm gradyanları sayısal gradyanla 10⁻⁹ düzeyinde uyuşur.
- Ortalaması 0 olan girdide RMSNorm ile LayerNorm aynıdır; ortalaması 0 olmayan girdide fark 0,08.
- Değişmezlik tablosu bölüm 6'daki ile aynıdır (10⁻¹² civarı: değişmez; ∼ 1: değişir).
- SGD ile ‖*W*‖ 3,18'den 5,62'ye büyür; etkin öğrenme oranı 0,050'den 0,016'ya düşer. ⟨*W*, ∇*L*⟩ ≈ 10⁻⁹ (dik), ve ‖*W*‖² = ‖*W*₀‖² + *η*² Σ ‖∇*L*‖² eşitliği altı hane tutar.
- Pre-norm akımının std'si 1,38'den 3,87'ye çıkar; post-norm hep 1,00.

#### PyTorch karşılığı

```
import torch
import torch.nn as nn

D = 64
ln = nn.LayerNorm(D)                 # eps=1e-5, gamma ve beta eleman başına
rms = nn.RMSNorm(D)                  # yeni PyTorch sürümlerinde var; yoksa aşağıdaki sınıfı kullan
gn = nn.GroupNorm(num_groups=8, num_channels=64)    # C, G'ye bölünmeli
inorm = nn.InstanceNorm2d(64, affine=True)

class RMSNormEl(nn.Module):          # elle yazılmış RMSNorm
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.g = nn.Parameter(torch.ones(d))        # yalnız gamma, beta yok
    def forward(self, x):
        r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)   # 1/RMS
        return self.g * x * r

# Pre-norm blok: x + F(LN(x))
class OnNormBlok(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.f = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        return x + self.f(self.norm(x))
```

Bu kod bu makinede çalıştırıldı (PyTorch 2.15, CPU). `nn.RMSNorm`'in varsayılan `eps` değeri `None`'dır: girdi türünün makine epsilon'u kullanılır (`float32` için yaklaşık 1,2×10⁻⁷); el yazımında 10⁻⁶ açıkça verilir. Dersteki NumPy `LayerNorm`, `RMSNorm`, `normalle` tabanlı GroupNorm ve InstanceNorm, `nn.LayerNorm`, `nn.RMSNorm`, `nn.GroupNorm`, `nn.InstanceNorm2d` ile 10⁻¹⁵ düzeyinde (çıkış, *dx*, *dγ*) örtüşür; elle örnekteki gradyanlar da `F.layer_norm` ve `F.rms_norm` ile (*ε* = 0) aynı çıkar.

### Sık yapılan hatalar

**Hata 1: Yanlış eksen.** Belirti: LayerNorm yazdın ama çıktı batch'e bağlı ya da ortalama sıfır değil. Neden: `mean(axis=0)` (batch) yerine `mean(axis=-1)` gerekir. Düzeltme: kodda yaptığımız gibi, ortalamayı aldığın eksende çıktının ortalamasının 0 olduğunu ve öbür örnekleri değiştirince çıktının değişmediğini sına.

**Hata 2: GroupNorm'da C, G'ye bölünmüyor.** Belirti: `num_channels must be divisible by num_groups` hatası. Düzeltme: *G*'yi *C*'nin böleni seç (ör. *C* = 48 için *G* = 8 ya da 6).

**Hata 3: Tam bağlı çıktıda InstanceNorm.** Belirti: çıktı neredeyse sıfır, kayıp düşmüyor (PyTorch'un `InstanceNorm`'u eğitimde `ValueError: Expected more than 1 spatial element when training` verir). Neden: *H* = *W* = 1 ise her küme tek elemanlıdır (bölüm "Elle örnek"). Düzeltme: LayerNorm ya da GroupNorm kullan.

**Hata 4: Pre-norm modelde son normalizasyonu unutmak.** Belirti: pre-norm yığının çıktısı büyük ve ölçeksiz; sınıflandırma başı kararsız. Neden: akım normalleşmeden derinlikle büyür (Şekil 4). Düzeltme: başlık katmanından önce bir LayerNorm ya da RMSNorm ekle.

**Hata 5: LayerNorm'dan önce sapma.** Belirti: gereksiz parametre. Neden: LayerNorm ortalama çıkarır; doğrusal katmanın sapması her satıra ortak olsaydı silinirdi, ancak sapma özellik başına farklı olduğundan LayerNorm onu *silmez*. BatchNorm'daki "sapma gereksiz" sonucu buraya doğrudan taşınmaz. Düzeltme: LayerNorm öncesi sapmayı bırakmak ya da kaldırmak bir tasarım tercihidir; ölç.

**Hata 6: Değişmezliği her ağırlığa yaymak.** Belirti: "ağırlık ölçeği önemsiz" diyerek çıkış katmanını ya da *γ*'yı ölçekleyip sonuç değişmesine şaşırmak. Düzeltme: değişmezlik yalnız normalizasyondan *hemen önceki* ağırlıklar için geçerlidir.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** GroupNorm: *C* = 64 kanal, *G* = 16 grup, *H* = *W* = 16. Tek bir ortalama kaç değerden hesaplanır?

a) 256 değerden (yalnız H·W)

b) 4096 değerden (G·H·W)

c) 1024 değerden ((C/G)·H·W)

d) 16384 değerden (C·H·W)

**Soru 2.** Hangisinin çıkarımda eğitimden farklı hesap yapması (kayıtlı istatistik kullanması) gerekir?

a) BatchNorm: çıkarımda hareketli ortalama kullanır

b) LayerNorm: çıkarımda kayıtlı sabit istatistik kullanır

c) RMSNorm: çıkarımda kayıtlı ortalama kare kullanır

d) GroupNorm: çıkarımda kayıtlı grup istatistiği kullanır

**Soru 3.** *x* = [1, 3, 5, 7], *γ* = 1, *ε* = 0. RMSNorm çıktısının ilk elemanı kaçtır?

a) −1,342 (ortalama çıkarılmış değer)

b) 0,250 (ortalama 4'e bölmek)

c) 0,048 (ortalama kareye, yani 21'e bölmek)

d) 0,218 (kök ortalama kareye, √21'e bölmek)

**Soru 4.** LayerNorm'dan hemen önceki *W* matrisini 2 ile çarparsak (*ε* ≈ 0) ne olur?

a) Gradyan iki katına çıkar, çıktı aynı kalır

b) Gradyan yarıya iner, çıktı aynı kalır

c) Gradyan aynı kalır, çıktı iki katına çıkar

d) Gradyan ve çıktı sıfıra gider

**Soru 5.** Pre-norm yerleşiminde kimlik (artık) yolunun önemi nedir?

a) Kimlik yolu da LayerNorm'dan geçer; gradyan her blokta ölçeklenir

b) Normalizasyon toplamdan sonra gelir, bu yüzden warmup gerekmez

c) Kimlik yolu normalizasyondan geçmez; gradyan doğrudan girişe akabilir

d) Alt blok atlanır; yalnız LayerNorm uygulanır, parametre gerekmez

### Kendin yap

1. **Kaynağa bakmadan yaz.** Tek bir `normalle(x, eksen)` işleviyle BatchNorm, LayerNorm, InstanceNorm ve GroupNorm yaz. (*N*, *C*, *H*, *W*) = (4, 6, 5, 5) girdide her yöntem için kümenin boyutunu ve istatistik sayısını yazdır; GroupNorm *G* = 1'in LayerNorm'a, *G* = *C*'nin InstanceNorm'a eşit olduğunu `np.allclose` ile doğrula. Beklenen: boyutlar 100, 150, 25, 75 ve sayılar 6, 4, 24, 8.
2. **Bozup ölç.** Girdi vektörüne sabit *c* ekle (*c* = 0, 1, 10, 100). LayerNorm çıktısı ve RMSNorm çıktısı nasıl değişir? Beklenen: LayerNorm çıktısı hiç değişmez (ortalama çıkarılır). RMSNorm çıktısı *c* büyüdükçe [1, 1, 1, 1] vektörüne yaklaşır (çünkü RMS ≈ *c* ve her eleman ≈ *c*). Bu, RMSNorm'un ortalama bilgisini koruduğunun ölçümüdür; bölüm 4 ile bağdaştır.
3. **Medium yazısı.** Başlık önerisi: "Dört normalizasyon, tek fikir: istatistiği hangi eksende alıyorsun?" Üç şekil fikri: (1) Şekil 1'deki dört panel, her panelde kümenin boyutu ve batch bağımlılığı ile; (2) *D* = 2 geometrisi: RMSNorm çemberi ve LayerNorm'un iki noktası; (3) kendi ölçümünle ‖*W*‖ büyümesi ve etkin öğrenme oranı eğrisi (Şekil 2 gibi, ama farklı *η* değerleriyle).

## Konu 5: Artık bağlantılar

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 1).** 50 katmanlı bir ağda her katman gradyanı 0,9 ile çarparsa girişe ulaşan gradyan ne kadar kalır?

**Soru 2 (Konu 2).** Bütün ağırlıkları sıfırla ilklendirmek neden çalışmaz?

**Soru 3 (Konu 4).** Pre-norm bloğunun formülü nedir ve kimlik yolu neden önemlidir?

### Neden gerekli

Konu 1'de kaybolan gradyanı, Konu 2-4'te üç çözümü gördün: doğru ilklendirme, normalizasyon, bunların birlikte kullanımı. Bunlarla 20-30 katmanlı düz (plain) ağlar eğitilir. Daha derine gidince yeni bir sorun çıkar.

He ve arkadaşları (2015) şu gözlemi bildirdi: CIFAR-10'da 56 katmanlı düz bir ağın *eğitim* hatası, 20 katmanlı düz ağınkinden yüksektir. Bu aşırı öğrenme (overfitting) değildir; aşırı öğrenmede eğitim hatası düşük, test hatası yüksektir. Burada eğitim hatasının kendisi kötüdür. Bu olguya **bozulma** (degradation) dendi.

Makalenin argümanı yapıcıdır (constructive). 56 katmanlı bir ağı şöyle kurabilirsin: 20 katmanlı iyi ağı al; üstüne 36 tane *kimlik* katmanı (*h* ↦ *h*) ekle. Bu ağ 20 katmanlıyla tam aynı fonksiyonu hesaplar, yani aynı eğitim hatasına ulaşabilir. Demek ki derin ağın eğitim hatası en az sığ ağınki kadar düşük olmalı. Ölçülen ise tersi. Çıkarım: eniyileyici (optimizer) bu çözümü bulamıyor. Kimlik fonksiyonunu yığılmış doğrusal olmayan katmanlarla temsil etmek zor.

Dikkat: makale bu bozulmanın kaybolan gradyandan kaynaklandığını *düşünmez*. Düz ağlarda BatchNorm vardır; yazarlar ileri sinyallerin sıfırdan farklı varyansta kaldığını ve geri gradyanların normunun sağlıklı olduğunu ölçtüklerini yazar. Tahminleri, derin düz ağların yakınsama hızının üstel biçimde düşük olabileceğidir; nedeni açık bırakırlar.

Çözüm: kimlik fonksiyonunu *bedava* yap. Katmana *H*(*x*)'i öğretmek yerine farkı *F*(*x*) = *H*(*x*) − *x*'i öğret; çıkışa *x*'i doğrudan ekle: *y* = *x* + *F*(*x*). Kimlik istendiğinde *F* → 0 yeterlidir; ağırlıkları sıfıra çekmek, yığılmış katmanlara kimliği öğretmekten kolaydır.

İkinci kazanç gradyan tarafındadır ve bu dersin asıl konusudur: gradyan için de bir kimlik yolu açılır. Çarpım yerine toplam görürüz. Bu gradyan çözümlemesi özgün makalede değil, aynı yazarların izleyen makalesinde (He ve ark., 2016, bölüm 5) yapılır.

### Sezgi

Artık blok iki yol sunar: bir *kısayol* (girdi aynen geçer) ve bir *dal* (girdiyi dönüştüren *F*). Çıkış ikisinin toplamıdır. Geri geçişte gradyan da iki yoldan akar ve yine toplanır (Ders 3.1: iki yoldan etki varsa türevler toplanır).

![Artık bloğun ileri ve geri geçişi](gorsel/k5-sek-01.png)

*Şekil 1. Artık blok. İleri geçiş (üst): çıkış *y* = *x* + *F*(*x*). Geri geçiş (alt): gelen gradyan *g* iki yoldan akar; kısayoldan olduğu gibi (kimlik), daldan *J*ᵀ*g* olarak. İkisi toplanıp girişe gider.*

Birçok blok art arda dizilince her blokta "kısayolu al ya da dalı al" seçimi vardır. Şekil 2 üç bloklu ağı açar: 2³ = 8 farklı yol çıkar. Yolların bir bölümü çok kısadır; en kısa yol hiç bloğa girmez (tam kimlik).

![Üç bloklu artık ağın sekiz yolu](gorsel/k5-sek-02.png)

*Şekil 2. Üç bloklu artık ağ, sekiz yola açılır. Yol uzunluğu, o yolda kaç dalın kullanıldığıdır: uzunluk 0 (1 yol), 1 (3 yol), 2 (3 yol), 3 (1 yol). Düz ağda yalnız uzunluğu 3 olan tek bir yol vardır.*

### Matematik: adım adım

#### 1. İleri geçiş: toplama açılımı

*l*-inci blok, giriş *x*ₗ ∈ ℝᴰ, dal fonksiyonu *F*ₗ (kendi ağırlıklarıyla):

![Formül: x_{l+1}=x_l+F_l(x_l)](gorsel/k5-form-01.png)

Bunu art arda yazalım. *x*ₗ₊₁ = *x*ₗ + *F*ₗ(*x*ₗ), *x*ₗ₊₂ = *x*ₗ₊₁ + *F*ₗ₊₁(*x*ₗ₊₁) = *x*ₗ + *F*ₗ(*x*ₗ) + *F*ₗ₊₁(*x*ₗ₊₁), ve böyle devam ederse (tümevarımla):

![Formül: x_M=x_l+\sum_{k=l}^{M-1}F_k(x_k)](gorsel/k5-form-02.png)

Düz ağda ise *x*ₗ₊₁ = *f*ₗ(*x*ₗ), yani `x_M = f_(M−1) (⋯f_l (x_l))` iç içe geçmiş bir bileşkedir. Artık ağda ise `x_M`, *x*ₗ artı bloğun düzeltmelerinin toplamıdır. Derin katman, sığ katmanın temsilini *doğrudan* görür.

#### 2. Geri geçiş: çarpım yerine toplam

`g_l: = ∇_(x_l) L ∈ ℝ^D` olsun (*L* kayıp). *J*ₗ: = ∂*F*ₗ/∂*x*ₗ (*D*×*D* Jacobian, Ders 3.2). Zincir kuralıyla:

![Formül: g_l=\Big(\frac{\partial x_{l+1}}{\partial x_l}\Big)^{\!\top}g_{l+1}=(I+J_l)^\top g_{l+1}=g_{l+1}+J_l^\top g_{l+1}](gorsel/k5-form-03.png)

Düz ağda aynı adım *g*ₗ = *J*ₗᵀ*g*ₗ₊₁ idi (kimlik terimi yok). Şimdi özyinelemeyi açalım. Yukarıdaki eşitliği *g*ₗ − *g*ₗ₊₁ = *J*ₗᵀ*g*ₗ₊₁ diye yazıp *k* = *l*, …, *M* − 1 için taraf tarafa topla. Sol taraf teleskopik toplamdır (*g*ₗ − *g*ₗ₊₁, *g*ₗ₊₁ − *g*ₗ₊₂, … ara terimler birbirini götürür) ve `g_l − g_M` kalır:

![Formül: g_l = g_M+\sum_{k=l}^{M-1}J_k^\top g_{k+1}](gorsel/k5-form-04.png)

Bu eşitlik tamdır (yaklaşık değil). Okunuşu: bir blokta gradyan, **üstten gelen gradyan `g_M` artı her bloğun getirdiği düzeltmelerin toplamıdır**. İlk terim `g_M` hiçbir Jacobian'la çarpılmaz; derinlikten bağımsızdır. Düz ağda tek terim vardı ve o, *M* − *l* tane Jacobian'ın çarpımıydı.

Aynı sonucu çarpım biçiminde de yazabiliriz: `g_l = (I + J_l)^T (I + J_(l+1))^T⋯(I + J_(M−1))^T g_M`. Parantezleri açınca her çarpanda "*I* ya da *J*" seçimi vardır; 2ᴹ⁻ˡ terim çıkar. Bu, Şekil 2'deki yol açılımıdır. İki blokta örnek (`g_M` sağda):

![Formül: (I+J_0)^\top(I+J_1)^\top g_2 = g_2 + J_1^\top g_2 + J_0^\top g_2 + J_0^\top J_1^\top g_2](gorsel/k5-form-05.png)

(Üç blokta 8 terim; kodda sayısal olarak doğrulanır.)

> **Sonuç.** Artık blokta *g*ₗ = *g*ₗ₊₁ + *J*ₗᵀ*g*ₗ₊₁ (düz ağda yalnız *J*ₗᵀ*g*ₗ₊₁). Açılmış hâli `g_l = g_M + Σ_(k=l)^(M−1) J_k^T g_(k+1)`: *M* − *l* çarpımlık tek terim yerine, ilk terimi `g_M` olan bir toplam.

#### 3. Gradyan büyüklüğü: ne zaman kaybolmaz, ne zaman patlar?

Her bloğun Jacobian'ı ‖*J*ₖᵀ*g*‖ ≤ *ρ*ₖ‖*g*‖ olsun (*ρ*ₖ: blok kazancı). Özyineleme *g*ₗ = *g*ₗ₊₁ + *J*ₗᵀ*g*ₗ₊₁ ve üçgen eşitsizliği:

![Formül: (1-\rho_l)\,\|g_{l+1}\|\;\le\;\|g_l\|\;\le\;(1+\rho_l)\,\|g_{l+1}\| \quad\Rightarrow\quad \prod_{k}(1-\rho_k)\le\frac{\|g_l\|}{\|g_M\|}\le\prod_{k}(1+\rho_k)](gorsel/k5-form-06.png)

(Sol eşitsizlik ‖*a* + *b*‖ ≥ ‖*a*‖ − ‖*b*‖'den gelir; çarpım biçimindeki alt sınır her *ρ*ₖ < 1 iken anlamlıdır.) Düz ağda oran ∏ₖ *ρ*ₖ idi: *ρ*ₖ = 0,9 ise 50 katmanda 0,9⁵⁰ (Konu 1), kaybolur. Artık ağda ise çarpan 1 ± *ρ*ₖ civarındadır. Dal kazançları küçükse (Σₖ *ρ*ₖ sınırlıysa) oran 1'e yakın kalır: `∏(1 + ρ_k) ≤ e^(Σρ_k)`.

Yani kimlik yolu gradyanın *kaybolmasını* önler. Fakat patlamayı otomatik önlemez: dal kazancı büyükse çarpan 1 + *ρ*ₖ 1'den çok büyük olur. Rastgele ilklendirilmiş dallarda daha ince bir sonuç vardır. Dalın ağırlıkları sıfır ortalamalı rastgele ise ve *g*ₗ₊₁'i bu ağırlıklardan bağımsız sayarsak (yaklaşım; *g*ₗ₊₁ aslında *x*ₗ₊₁ üzerinden onlara biraz bağlıdır) *E*⟨*g*ₗ₊₁, *J*ₗᵀ*g*ₗ₊₁⟩ = 0 (çapraz terim sıfır). Ayrıca *E*‖*J*ₗᵀ*g*‖² = *ρ*²‖*g*‖² olsun. O zaman ‖*a* + *b*‖² = ‖*a*‖² + 2⟨*a*, *b*⟩ + ‖*b*‖² açılımından

![Formül: \mathbb E\|g_l\|^2=\mathbb E\|g_{l+1}\|^2+\mathbb E\|J_l^\top g_{l+1}\|^2=(1+\rho^2)\,\mathbb E\|g_{l+1}\|^2 \quad\Rightarrow\quad \frac{\|g_0\|}{\|g_M\|}\approx(1+\rho^2)^{M/2}](gorsel/k5-form-07.png)

Bu sonuç iki şey söyler. (a) Dal kazancı *ρ* = 1 ise (örneğin *W*₁ He, *W*₂ varyansı 1/*D* olan iki katmanlı bir dal *ρ* = 1 verir; kodda ölçülür) gradyan blok başına √2 kat büyür; 50 blokta 2²⁵ ≈ 3×10⁷. (b) *ρ*² = 1/*M* seçilirse `(1 + 1/M)^(M/2) → √e ≈ 1,65`: derinlikten bağımsız ve sınırlı. İleri geçiş için de aynı: *x*ₗ₊₁ = *x*ₗ + *F*ₗ(*x*ₗ) ve *F*ₗ birbirinden bağımsız yaklaşık birim varyanslı ise Var(*x*ₗ₊₁) ≈ 2 Var(*x*ₗ). Kodda bu tahminleri ölçeceğiz. Sonuç: artık bağlantı tek başına yetmez; dalı ilklendirmede küçük tutmak ya da dalın girişini normalleştirmek gerekir (bölüm 7 ve Konu 3-4).

> **Sonuç.** Artık blokta *g*ₗ = *g*ₗ₊₁ + *J*ₗᵀ*g*ₗ₊₁. Açılımı: `g_l = g_M + Σ_(k≥l) J_k^T g_(k+1)`. Çarpım yerine toplam yapısı vardır; `g_M` terimi derinlikten bağımsız ulaşır. Rastgele dallarda `‖g_0‖/‖g_M‖ ≈ (1 + ρ^2)^(M/2)`: *ρ*² ∼ 1/*M* olmalı.

![Düz ve artık ağlarda gradyan normunun katmana göre değişimi](gorsel/k5-sek-03.png)

*Şekil 3. Kodda ölçülen gradyan normu `‖g_l‖/‖g_M‖` (log ekseni), 50 blok, *D* = 64. Düz ağda ağırlığı %10 oynatmak kaybolma ile patlama arasında gidip gelmeye yeter. Artık ağda dal 1/√*M* ile ölçekliyse eğri sınırlı kalır; sıfır ilklendirmede düz çizgidir; dal ölçeksizse patlar.*

#### 4. Boyut uyuşmazlığı: izdüşüm kısayolu

*x* + *F*(*x*) toplamı için *F*(*x*) ile *x* aynı şekilde olmalıdır. Bir blok kanal sayısını ya da çözünürlüğü değiştiriyorsa (ör. 64 kanaldan 128 kanala geçiş, adım 2 ile çözünürlüğü yarıya indirme) kimlik kısayolu olmaz. Kısayola bir **izdüşüm** (projection) koyulur:

![Formül: y=F(x)+W_s\,x](gorsel/k5-form-08.png)

Evrişimli ağda *W*ₛ, adımı 2 olan (gerekirse) 1×1 evrişimdir. ResNet makalesi üç seçeneği karşılaştırır: (A) boyut artışında kısayol sıfırlarla doldurulur, parametre eklenmez; (B) yalnız boyut değişen yerlerde izdüşüm kullanılır, öbürlerinde kimlik; (C) bütün kısayollar izdüşümdür. Makalenin Tablo 3'ünde üçü de düz ağdan iyidir; B, A'dan biraz, C de B'den çok az iyidir. Makalenin sonucu: izdüşüm kısayolları bozulma sorununu çözmek için gerekli değildir; bellek, süre ve model boyutunu küçük tutmak için C kullanılmaz. CIFAR-10 deneylerinde her yerde A (sıfır doldurma), ImageNet'teki 50 ve daha derin ağlarda B kullanılır. Parametre sayısı: 64 → 128 kanal için 1×1 izdüşüm 64·128 = 8192 ağırlıktır.

Gradyan tarafında bu bloklarda kimlik yolu *W*ₛᵀ ile değişir: *g*ₗ = *W*ₛᵀ*g*ₗ₊₁ + *J*ₗᵀ*g*ₗ₊₁. Yani yol bozulmaz ama tam kimlik de değildir. Bu geçişler ağda birkaç yerdedir; kimlik kısayolları çoğunluktadır.

#### 5. ResNet bloğu ve pre-activation sürümü

Özgün (He ve ark., 2015) temel blok, iki 3×3 evrişimle:

![Formül: y=\mathrm{ReLU}\big(x+F(x)\big),\qquad F(x)=\mathrm{BN}\big(\mathrm{Conv}(\mathrm{ReLU}(\mathrm{BN}(\mathrm{Conv}(x))))\big)](gorsel/k5-form-09.png)

Toplamadan *sonra* ReLU vardır. Bu yüzden kimlik yolu ReLU'dan geçer: *g*ₗ = (*I* + *J*ₗ)ᵀΛₗ *g*ₗ₊₁ (Λₗ ReLU maskesinin köşegen matrisi; Ders 3.1). Yol "neredeyse" kimliktir: *x* bir önceki ReLU'dan geldiğinden negatif değildir ve *F* küçükse maske çoğunlukla 1'dir; ama tam kimlik değildir.

He ve arkadaşları (2016, "Identity Mappings in Deep Residual Networks") **pre-activation** sürümünü önerdi: normalizasyon ve ReLU dalın *başına* alınır, toplamdan sonra hiçbir şey yoktur:

![Formül: y=x+F(x),\qquad F(x)=\mathrm{Conv}\big(\mathrm{ReLU}(\mathrm{BN}(\mathrm{Conv}(\mathrm{ReLU}(\mathrm{BN}(x)))))\big)](gorsel/k5-form-10.png)

Şimdi *x*ₗ₊₁ = *x*ₗ + *F*ₗ(*x*ₗ) tam eşitliktir; bölüm 1-2'deki bütün türetmeler harfiyen geçerlidir. Bölüm 1-2'deki iki eşitlik bu makalenin denklem (4) ve (5)'idir; makale derin birim indisi için *L* yazar, biz *M* yazıyoruz (*L* bu kursta kayıptır). Denklem (5), `∂L/∂x_l = ∂L/∂x_M (1 + ∂_(x_l) Σ_(k=l)^(M−1) F_k)`, gradyanın bir mini-batch'te kolay kolay sıfırlanmayacağını söyler: ikinci terimin batch'teki bütün örnekler için tam −1 olması gerekirdi. Özgün blokta toplamadan sonraki ReLU, kısayol sinyalini negatif olduğu yerde keser; makale bu etkinin çok derin ağlarda belirginleştiğini yazar. Yazarlar pre-activation sürümüyle 1001 katmanlı bir ağı eğitti (CIFAR-10'da mini-batch 128 ile %4,92, mini-batch 64 ile %4,62 hata). (Konu 4'teki pre-norm ile aynı fikir: normalizasyonu dala al, kimlik yolunu temiz bırak.) Şekil 4 iki yerleşimi yan yana verir.

![Özgün ve pre-activation ResNet blokları](gorsel/k5-sek-04.png)

*Şekil 4. Temel ResNet bloğu: özgün (solda) toplamadan sonra ReLU içerir, kimlik yolu ReLU'dan geçer. Pre-activation (sağda) BN ve ReLU'yu dalın başına koyar; kimlik yolu hiçbir işleme uğramaz.*

**Darboğaz (bottleneck) bloğu.** Derin ResNet'lerde (50 katman ve üstü) dal üç evrişimdir: 1×1 kanalı düşürür, 3×3 işi yapar, 1×1 kanalı geri artırır. 256 kanal için parametre sayıları (BN ve sapma hariç): iki 3×3 (256→256) 2·9·256·256 = 1 179 648; darboğaz (256→64→64→256) 256·64 + 9·64·64 + 64·256 = 16 384 + 36 864 + 16 384 = 69 632. Yaklaşık 17 kat az.

#### 6. Artık dalın son katmanını sıfır ilklendirme

Dalın son katmanının ağırlığı *W*₂ = 0 olsun (BN'li ağlarda: dalın son BN'sinin *γ* = 0; Goyal ve ark., 2017, Bölüm 5.1: bu seçim ileri ve geri sinyalin başlangıçta kimlik kısayolundan akmasını sağlar ve eğitimin başını kolaylaştırır; torchvision'da `zero_init_residual=True`). Dal *F*(*x*) = *W*₂ *ϕ*(*W*₁*x*) ise başlangıçta:

- *F*(*x*) = 0, yani her blok kimliktir: `x_M = x_0`. İleri geçişte varyans patlamaz (bölüm 3: *ρ* = 0 ise oran tam 1).
- Gradyan: `g_l = g_M` (bütün *J*ₖ = 0). Kodda ölçüm: oran 1,000.
- Ağ başlangıçta sığ bir ağ gibi davranır; öğrenme ilerledikçe dallar sıfırdan uzaklaşır ve etkin derinlik büyür.

Bu, Konu 2'deki "sıfır ilklendirme çalışmaz" ile çelişmez. Dalın *son* katmanı sıfırdır, ilk katmanı *W*₁ rastgeledir. *W*₂'nin gradyanı (türetme): ∂*L*/∂*W*₂ = *g*ₗ₊₁ *a*ᵀ, *a* = *ϕ*(*W*₁*x*). *a*'nın bileşenleri farklı olduğundan *W*₂'nin sütunları farklı gradyan alır; simetri kırılır. *W*₁'in gradyanı ise *W*₂ üzerinden akar: ∂*L*/∂*W*₁ = ((*W*₂ᵀ*g*ₗ₊₁)⊙*ϕ*′)*x*ᵀ. *W*₂ = 0 iken bu *ilk adımda* tam sıfırdır; *W*₂ bir adımda sıfırdan ayrıldıktan sonra *W*₁ de gradyan alır. Kodda bunu ölçeceğiz.

> **Sonuç.** *W*₂ = 0 ise blok başlangıçta kimliktir (`x_M = x_0`, `g_l = g_M`). İlk adımda ∇*W*₂ ≠ 0, ∇*W*₁ = 0; bir adım sonra ikisi de sıfırdan farklıdır. Ağ sığ başlar, eğitimle derinleşir.

#### 7. Stokastik derinlik (stochastic depth)

Huang ve arkadaşları (2016) eğitimde blokları rastgele kapatmayı önerdi. *l*-inci blok için *b*ₗ ∼ Bernoulli(*p*ₗ) (*p*ₗ: hayatta kalma olasılığı):

![Formül: x_{l+1}=x_l+b_l\,F_l(x_l)](gorsel/k5-form-11.png)

(Makale özgün ResNet bloğunu kullanır: *x*ₗ₊₁ = ReLU(*b*ₗ*F*ₗ(*x*ₗ) + *x*ₗ). Girdi önceki ReLU'dan geldiği için negatif değildir; *b*ₗ = 0 iken ReLU kimlik gibi davranır. Biz toplamdan sonra ReLU olmayan pre-activation biçimini yazıyoruz; sonuçlar aynıdır. Makale blok sayısı için *L* yazar; biz *M* yazıyoruz.)

*b*ₗ = 0 ise blok tamamen atlanır: ileri geçişte *x*ₗ₊₁ = *x*ₗ, geri geçişte *g*ₗ = *g*ₗ₊₁ ve dalın parametreleri o adımda gradyan almaz. Atlanabilmesi artık bağlantı sayesindedir: dal çıkarılınca kalan ağ hâlâ geçerli bir ağdır. Makalenin "doğrusal azalma" kuralı:

![Formül: p_l=1-\frac{l}{M}\,(1-p_M),\qquad p_M=0{,}5](gorsel/k5-form-12.png)

Yani ilk bloklar neredeyse hep açıktır; son blok yarı olasılıkla. Gerekçe: ilk bloklar sonraki bütün blokların kullandığı düşük düzey öznitelikleri çıkarır; bu yüzden daha sık açık tutulur. Beklenen blok sayısı Σₗ *p*ₗ. `M = 10, p_M = 0,5` için Σₗ₌₁¹⁰(1 − 0,05 *l*) = 10 − 0,05·55 = 7,25. Genel formül: Σₗ₌₁ᴹ(1 − (*l*/2*M*)) = *M* − (*M* + 1)/4 = (3*M* − 1)/4 (*M* = 10 için 7,25). Eğitimde ağ ortalama 7,25 bloklu bir ağdır; bu eğitimi hızlandırır. Makalede 110 katmanlı ResNet'in *M* = 54 bloğu için beklenen derinlik yaklaşık 40 bloktur ve eğitim süresi yaklaşık %25 kısalır.

**Çıkarımda.** Bütün bloklar açıktır. Beklenen değeri eşlemek için (dropout'taki gibi, Ders 3.5'te işlenecek) iki yol vardır. *E*[*b*ₗ] = *p*ₗ olduğundan:

![Formül: \mathbb E\big[x+b_lF(x)\big]=x+p_l\,F(x)](gorsel/k5-form-13.png)

(a) Özgün: çıkarımda dalı *p*ₗ ile çarp: *x* + *p*ₗ*F*(*x*). (b) Ters ölçekli (torchvision `StochasticDepth`, timm `DropPath`): eğitimde dalı *b*ₗ/*p*ₗ ile çarp; *E*[*b*ₗ/*p*ₗ] = 1 olduğundan çıkarımda hiçbir şey yapılmaz: *x* + *F*(*x*). Modern kod (b)'yi kullanır. Kodda iki özdeşliği Monte Carlo ile sınayacağız.

> **Sonuç.** Stokastik derinlik: *x*ₗ₊₁ = *x*ₗ + *b*ₗ*F*ₗ(*x*ₗ), *b*ₗ ∼ Bernoulli(*p*ₗ), `p_l = 1 − (l/M)(1 − p_M)`. *E*[*x* + *bF*(*x*)] = *x* + *pF*(*x*). Ters ölçekli uygulamada eğitimde *b*/*p* ile çarp, çıkarımda ölçekleme yapma.

Pratik: ViT ve ConvNeXt gibi modern mimarilerde "drop path rate" olarak bulunur; derinlikle birlikte artırılır. Torchvision'da `mode="row"` örnek başına, `mode="batch"` batch başına karar verir.

#### 8. Topluluk (ensemble) yorumu

Bölüm 2'deki açılım *M* bloklu ağı 2ᴹ yola ayırır. Her blok için "dalı kullan ya da kullanma" seçimi bağımsız ve eşit olasılıklıysa bir yolun uzunluğu (kullanılan dal sayısı) Binomial(*M*, 1/2) dağılır:

![Formül: P(\text{uzunluk}=j)=\binom{M}{j}\,2^{-M},\qquad \text{ortalama}=\frac M2,\qquad \text{std}=\frac{\sqrt M}{2}](gorsel/k5-form-14.png)

*M* = 20 için: 2²⁰ = 1 048 576 yol, ortalama uzunluk 10, std 2,24. En derin yol (20 dalın hepsi) yalnız 2⁻²⁰ ≈ 10⁻⁶ kütleye sahiptir. Yani "20 bloklu" ağın çoğu yolu yaklaşık 10 bloklukur: yol *sayısına* göre tipik uzunluk nominal derinliğin yarısıdır.

> **Sonuç.** *M* bloklu artık ağ 2ᴹ yola açılır; yol uzunluğu Binomial(*M*, 1/2): ortalama *M*/2, std √*M*/2. Bir bloğu silmek yolların yarısını (2ᴹ⁻¹ yol kalır) kaldırır; geri kalanlar geçerli ağlardır.

![20 bloklu artık ağda yol uzunluğu dağılımı](gorsel/k5-sek-05.png)

*Şekil 5. *M* = 20 bloklu artık ağda yol uzunluğu dağılımı *C*(20, *j*) · 2⁻²⁰ (formülden hesaplandı). Yolların çoğu 6 ile 14 arası uzunluktadır.*

Veit ve arkadaşları (2016) bu yorumu deneyle sınadı ("Residual Networks Behave Like Ensembles of Relatively Shallow Networks"): eğitilmiş bir ResNet'ten (CIFAR-10, 54 bloklu ResNet-110) tek bir bloğu silince doğruluk az düşer; düz bir ağdan (VGG) tek katman silince doğruluk şans düzeyine çöker. Alt örnekleme yapan blokları silmenin etkisi biraz daha büyüktür (ImageNet'te belirgin). Birden çok blok silinince hata ani değil, yumuşak artar. Bir bloğu silmek, o bloğu kullanan yolları kaldırır; kalan 2ᴹ⁻¹ yol (bloğu atlayanlar) hâlâ geçerli ağlardır. Düz ağda bir katmanı silmek, sonraki bütün katmanların girdi dağılımını bozar; hiçbir yol sağlam kalmaz. Kodda aynı deneyi küçük ölçekte yapacağız.

Veit ve arkadaşlarının ikinci bulgusu gradyanla ilgilidir. Bir yolun girişe taşıdığı gradyan, yoldaki blok sayısıyla yaklaşık üstel küçülür. Bunu yol sayısının binom dağılımıyla tartınca, ResNet-110'da (54 blok) gradyanın neredeyse tamamı 5-17 blok uzunluğundaki yollardan gelir; bu yollar bütün yolların yalnız %0,45'idir. Yani *gradyana göre* etkin derinlik, yol sayısına göre tipik uzunluktan (27) da kısadır. Yazarların vardığı sonuç: artık ağ gradyanı bütün derinlik boyunca korumaz; kısa yollar açarak derin ağı eğitilebilir kılar.

Dikkat: bu yorum bir *görüştür*; yollar parametre paylaşır ve bloklar doğrusal olmadığından toplam gerçek bir ortalama değildir. Stokastik derinlik bu yorumu eğitime taşır: her adımda 2ᴹ alt ağdan biri eğitilir.

### Elle örnek

Üç bloklu, skaler (*D* = 1) ağ. Her dal doğrusal: *F*ₖ(*x*) = *w*ₖ*x*, yani *J*ₖ = *w*ₖ. *w* = [*w*₀, *w*₁, *w*₂] = [0,5, −0,3, 0,2]. Üstten gelen gradyan *g*₃ = 1.

#### Düz ağ (*x*ₗ₊₁ = *w*ₗ*x*ₗ)

![Türetme kartı: Düz ağ (xₗ₊₁ = wₗxₗ)](gorsel/k5-tur-01.png)

*Türetme kartı: Düz ağ (xₗ₊₁ = wₗxₗ) (adımlar numaralı).*

Gradyan 33 kat küçüldü ve işaret değişti.

#### Artık ağ (*x*ₗ₊₁ = *x*ₗ + *w*ₗ*x*ₗ)

![Türetme kartı: Artık ağ (xₗ₊₁ = xₗ + wₗxₗ)](gorsel/k5-tur-02.png)

*Türetme kartı: Artık ağ (xₗ₊₁ = xₗ + wₗxₗ) (adımlar numaralı).*

#### Aynı sonuç, toplam formülüyle: *g*₀ = *g*₃ + Σₖ₌₀² *J*ₖ*g*ₖ₊₁

![Türetme kartı: Aynı sonuç, toplam formülüyle: g₀ = g₃ + Σₖ₌₀² Jₖgₖ₊₁](gorsel/k5-tur-03.png)

*Türetme kartı: Aynı sonuç, toplam formülüyle: g₀ = g₃ + Σₖ₌₀² Jₖgₖ₊₁ (adımlar numaralı).*

#### Aynı sonuç, 8 yolun toplamıyla

(1 + *w*₀)(1 + *w*₁)(1 + *w*₂) açılımı, uzunluğa göre:

- uzunluk 0: 1.
- uzunluk 1: *w*₀ + *w*₁ + *w*₂ = 0,5 − 0,3 + 0,2 = 0,4.
- uzunluk 2: *w*₀*w*₁ + *w*₀*w*₂ + *w*₁*w*₂ = −0,15 + 0,10 − 0,06 = −0,11.
- uzunluk 3: *w*₀*w*₁*w*₂ = −0,03 (düz ağın tek terimi).

Toplam: 1 + 0,4 − 0,11 − 0,03 = 1,26. Üç yazım da aynı. Düz ağın tek yolu bu toplamın *son terimidir* ve küçüktür; artık ağ öbür yedi yoldan da gradyan alır.

#### Büyük ölçek

50 bloğun hepsinde *w* = −0,1 (düz: çarpan 0,1 büyüklüğünde; artık: 1 + *w* = 0,9): düz oran (0,1)⁵⁰ = 10⁻⁵⁰; artık oran 0,9⁵⁰ = 5,2×10⁻³. Dal küçükse (*w* = 0,02) artık oran 1,02⁵⁰ = 2,69: kaybolma yok.

#### Stokastik derinlik hesabı

`M = 4, p_M = 0,5`: *p*ₗ = 1 − 0,125 *l*: *p* = [0,875, 0,75, 0,625, 0,5]. Beklenen blok sayısı 0,875 + 0,75 + 0,625 + 0,5 = 2,75. Özgün kuralda 2. bloğun çıkarım çıkışı *x* + 0,75 *F*(*x*); ters ölçekli kuralda eğitimde *x* + (*b*/0,75)*F*(*x*), çıkarımda *x* + *F*(*x*).

### Kod: sıfırdan

NumPy kodu altı iş yapar: (1) 50 bloklu düz ve artık ağlarda gradyan normunu (‖*g*ₗ‖) ölçer ve bölüm 3'ün tahminiyle karşılaştırır; (2) ∏(*I* + *J*ₖ) çarpımının sekiz yolun toplamına eşit olduğunu doğrular ve yol uzunluğu dağılımını verir; (3) sıfır ilklendirmede hangi gradyanın sıfır olduğunu ölçer; (4) stokastik derinlik özdeşliklerini Monte Carlo ile sınar; (5) küçük bir veride (iki ay) 5 ve 31 katmanlı düz ağı, 31 katmanlı artık ağı eğitir; (6) eğitilmiş ağlardan tek bir katman/blok silip kaybı ölçer.

```
import numpy as np, math, warnings
warnings.filterwarnings("ignore")          # taşan koşular (NaN) beklenen sonuçtur
rng = np.random.default_rng(0)

# ============ 1) Başlangıçta gradyan normu: düz ağ ve artık ağ, 50 blok ============
D, M, B = 64, 50, 32
h0 = rng.normal(size=(B, D))               # 32 örnek
v = rng.normal(size=D); v /= np.linalg.norm(v)    # L = v . h_son  ->  dL/dh_son = v (birim norm)

def duz_ag(c):                             # h' = ReLU(W h), W ~ N(0, c^2 * 2/D)  (c=1: He ilklendirmesi)
    return [rng.normal(0, c * np.sqrt(2 / D), (D, D)) for _ in range(M)]

def duz_gecis(Ws):
    h, maskeler = h0, []
    for W in Ws:                           # ileri
        z = h @ W.T; maskeler.append(z > 0); h = np.maximum(z, 0)
    g = np.tile(v, (B, 1)); normlar = [np.linalg.norm(g, axis=1).mean()]
    for W, m in zip(Ws[::-1], maskeler[::-1]):     # geri: g <- (g * mask) W
        g = (g * m) @ W; normlar.append(np.linalg.norm(g, axis=1).mean())
    return np.array(normlar[::-1]), h.std()        # normlar[l] = ||dL/dh_l||

def artik_ag(c2):                          # h' = h + W2 ReLU(W1 h);  W1 He, W2 ~ N(0, c2^2 / D)
    return [(rng.normal(0, np.sqrt(2 / D), (D, D)), rng.normal(0, c2 * np.sqrt(1 / D), (D, D))) for _ in range(M)]

def artik_gecis(blok):
    h, maskeler = h0, []
    for W1, W2 in blok:
        z = h @ W1.T; maskeler.append(z > 0); h = h + np.maximum(z, 0) @ W2.T
    g = np.tile(v, (B, 1)); normlar = [np.linalg.norm(g, axis=1).mean()]
    for (W1, W2), m in zip(blok[::-1], maskeler[::-1]):
        g = g + ((g @ W2) * m) @ W1        # geri: g <- g + J^T g   (kimlik terimi + dal terimi)
        normlar.append(np.linalg.norm(g, axis=1).mean())
    return np.array(normlar[::-1]), h.std()

egriler = {}
satirlar = [("düz,   c=0,9 (He'den %10 küçük)", lambda: duz_gecis(duz_ag(0.9))),
            ("düz,   c=1,0 (He)", lambda: duz_gecis(duz_ag(1.0))),
            ("düz,   c=1,1 (He'den %10 büyük)", lambda: duz_gecis(duz_ag(1.1))),
            ("artık, dal ölçeksiz (c2=1)", lambda: artik_gecis(artik_ag(1.0))),
            ("artık, dal 1/sqrt(M) ölçekli", lambda: artik_gecis(artik_ag(1 / np.sqrt(M)))),
            ("artık, 0,9/sqrt(M)", lambda: artik_gecis(artik_ag(0.9 / np.sqrt(M)))),
            ("artık, 1,1/sqrt(M)", lambda: artik_gecis(artik_ag(1.1 / np.sqrt(M)))),
            ("artık, son katman sıfır", lambda: artik_gecis(artik_ag(0.0)))]
# Beklenen oran: düz ağda c^M; artık ağda (1 + c2^2)^(M/2)   (bölüm 3'te türetilir)
beklenen = [0.9 ** M, 1.0, 1.1 ** M, 2 ** (M / 2), (1 + 1 / M) ** (M / 2),
            (1 + 0.81 / M) ** (M / 2), (1 + 1.21 / M) ** (M / 2), 1.0]
print("%-34s %12s %12s %12s" % ("ağ (50 blok, D=64)", "ölçülen", "beklenen", "std(h_M)"))
for (ad, fn), bek in zip(satirlar, beklenen):
    n, s = fn(); egriler[ad] = n
    print("%-34s %12.3e %12.3e %12.3e" % (ad, n[0] / n[-1], bek, s))

# ============ 2) Yol açılımı: Prod(I + J_k) = alt kümeler toplamı ============
Js = [rng.normal(0, 0.5, (4, 4)) for _ in range(3)]            # J_0, J_1, J_2
carpim = (np.eye(4) + Js[2]) @ (np.eye(4) + Js[1]) @ (np.eye(4) + Js[0])
toplam = np.zeros((4, 4))
for maske in range(8):                                          # 2^3 = 8 yol
    Yol = np.eye(4)
    for k in range(3):                                          # k büyükten küçüğe soldan sağa çarpılır
        if maske >> (2 - k) & 1: Yol = Yol @ Js[2 - k]
    toplam += Yol
print("\n(I+J2)(I+J1)(I+J0) == 8 yolun toplamı :", np.allclose(carpim, toplam))
Lyol = 20
p = [math.comb(Lyol, j) / 2 ** Lyol for j in range(Lyol + 1)]
print("M=20: yol sayısı 2^20 =", 2 ** Lyol, "; ortalama yol uzunluğu = %.1f ; std = %.3f" % (
    sum(j * q for j, q in enumerate(p)), math.sqrt(sum((j - 10) ** 2 * q for j, q in enumerate(p)))))
print("M=20: P(uzunluk <= 5) = %.4f ; P(uzunluk = 20, tam derin yol) = %.2e" % (sum(p[:6]), p[20]))

# ============ 3) Sıfır ilklendirme: ilk adımda hangi gradyan sıfır? ============
W1 = rng.normal(0, np.sqrt(2 / D), (D, D)); W2 = np.zeros((D, D))      # dalın son katmanı = 0
x = h0; z = x @ W1.T; a = np.maximum(z, 0); g = np.tile(v, (B, 1))     # blok çıkışı = x + a W2^T
dW2 = g.T @ a                                                           # dL/dW2
dW1 = (((g @ W2) * (z > 0)).T) @ x                                      # dL/dW1 (W2 = 0 olduğundan 0)
print("\nsıfır ilk. blok: |dW2| = %.3f  |dW1| = %.3f   blok çıkışı == girdi: %s" % (
    np.linalg.norm(dW2), np.linalg.norm(dW1), np.allclose(x + a @ W2.T, x)))
W2 = W2 - 0.1 * dW2                                                     # tek SGD adımı
dW1 = (((g @ W2) * (z > 0)).T) @ x
print("bir adım sonra:  |dW1| = %.3f  (artık sıfır değil)" % np.linalg.norm(dW1))

# ============ 4) Stokastik derinlik ============
L_blok, p_son = 10, 0.5
hayatta = [1 - (l / L_blok) * (1 - p_son) for l in range(1, L_blok + 1)]   # doğrusal azalan hayatta kalma olasılığı
print("\nM=10, p_M=0,5: hayatta kalma olasılıkları:", np.round(hayatta, 2))
print("beklenen blok sayısı = %.2f (en çok 10)" % sum(hayatta))
pl = hayatta[5]; xb = rng.normal(size=50); Fx = np.tanh(xb)               # tek blok, F(x) = tanh(x)
b = (rng.random((20000, 1)) < pl).astype(float)                             # Bernoulli(p_l) maskeleri
print("p_l = %.2f | E[x + b F(x)] - (x + p_l F(x))        = %.4f" % (pl, abs((xb + b * Fx).mean(0) - (xb + pl * Fx)).max()))
print("         | E[x + (b/p_l) F(x)] - (x + F(x)) (ters ölçekli) = %.4f" % abs((xb + b / pl * Fx).mean(0) - (xb + Fx)).max())

# ============ 5) Eğitim: düz ağ derinleşince zorlanır, artık ağ zorlanmaz ============
def iki_ay(n, r):
    t = r.uniform(0, np.pi, n // 2)
    a = np.c_[np.cos(t), np.sin(t)]; b_ = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    return np.vstack([a, b_]) + r.normal(0, 0.12, (n, 2)), np.r_[np.zeros(n // 2), np.ones(n // 2)]
X, y = iki_ay(400, np.random.default_rng(0))
W_ = 16                                                                     # genişlik

def kur(derinlik, artik, seed):            # derinlik = 1 (giriş) + gizli katmanlar; artıkta blok başına 2 katman
    r = np.random.default_rng(seed)
    n = (derinlik - 1) // 2 if artik else derinlik - 1
    dal = lambda: [r.normal(0, np.sqrt(2 / W_), (W_, W_)), np.zeros(W_)]
    bloklar = [dal() + ([np.zeros((W_, W_)), np.zeros(W_)] if artik else []) for _ in range(n)]   # artık: son katman sıfır
    return {"Wg": r.normal(0, 1.0, (W_, 2)), "bg": np.zeros(W_), "wc": r.normal(0, W_ ** -0.5, W_), "bc": 0.0, "B": bloklar, "artik": artik}

def ileri(m, atla=-1):
    z0 = X @ m["Wg"].T + m["bg"]; h = np.maximum(z0, 0); onb = []
    for i, p in enumerate(m["B"]):
        if i == atla: onb.append(None); continue                           # bu bloğu/katmanı kaldır (kimlik)
        z = h @ p[0].T + p[1]
        if m["artik"]:
            a = np.maximum(z, 0); onb.append((h, z, a)); h = h + a @ p[2].T + p[3]
        else:
            onb.append((h, z)); h = np.maximum(z, 0)
    s = np.clip(h @ m["wc"] + m["bc"], -30, 30); P = 1 / (1 + np.exp(-s))
    kayip = -np.mean(y * np.log(P + 1e-12) + (1 - y) * np.log(1 - P + 1e-12))
    return kayip, P, (z0, h, onb)

def adim_at(m, lr):
    kayip, P, (z0, h, onb) = ileri(m)
    ds = (P - y) / len(y); gwc = h.T @ ds; gbc = ds.sum(); g = np.outer(ds, m["wc"]); gr = []
    for p, o in zip(m["B"][::-1], onb[::-1]):
        if m["artik"]:
            h_, z, a = o; g2 = (g @ p[2]) * (z > 0)
            gr.append((g2.T @ h_, g2.sum(0), g.T @ a, g.sum(0))); g = g + g2 @ p[0]   # kimlik + dal
        else:
            h_, z = o; g2 = g * (z > 0); gr.append((g2.T @ h_, g2.sum(0))); g = g2 @ p[0]
    g0 = g * (z0 > 0)
    for p, q in zip(m["B"], gr[::-1]):
        for k in range(len(p)): p[k] -= lr * q[k]
    m["Wg"] -= lr * g0.T @ X; m["bg"] -= lr * g0.sum(0); m["wc"] -= lr * gwc; m["bc"] -= lr * gbc
    return kayip

ADIM, LR = 400, 0.05
gecmis, modeller = {}, {}
print("\nderinlik  tür     tohum1   tohum2   tohum3   (son eğitim kaybı)")
for derinlik, artik in [(5, False), (31, False), (31, True)]:
    sonlar = []
    for tohum in (1, 2, 3):
        m = kur(derinlik, artik, tohum); egri = []
        for it in range(ADIM):
            k = adim_at(m, LR)
            if it % 10 == 0: egri.append(k)
        gecmis[(derinlik, artik, tohum)] = egri; modeller[(derinlik, artik, tohum)] = m
        sonlar.append(ileri(m)[0])
    print("%8d  %-6s  %s   ortalama %.3f" % (derinlik, "artık" if artik else "düz", "  ".join("%.3f" % s for s in sonlar), np.mean(sonlar)))

# Tek blok kaldırma deneyi (tohum 1): artık ağ bir topluluk gibi davranıyorsa kayıp az değişir
print("\nBir katmanı/bloğu kaldırınca kayıp (tohum 1; kaldırmadan önceki kayıp parantezde):")
for ad, anahtar in [("düz   31 katman", (31, False, 1)), ("artık 31 katman", (31, True, 1))]:
    m = modeller[anahtar]; n = len(m["B"])
    sonuc = [ileri(m, atla=i)[0] for i in range(n)]
    print("%-16s (%.3f)  tek tek kaldırılınca kayıp: ortalama %.3f, en kötü %.3f" % (
        ad, ileri(m)[0], np.mean(sonuc), np.max(sonuc)))
```

Beklenen çıktı (bu makinede gerçekten çalıştırıldı, yaklaşık 7 saniye; sayılar tohuma bağlıdır):

```
ağ (50 blok, D=64)                      ölçülen     beklenen     std(h_M)
düz,   c=0,9 (He'den %10 küçük)       2.072e-02    5.154e-03    1.051e-02
düz,   c=1,0 (He)                     5.226e-01    1.000e+00    1.114e+00
düz,   c=1,1 (He'den %10 büyük)       6.511e+01    1.174e+02    7.657e+01
artık, dal ölçeksiz (c2=1)            1.720e+07    3.355e+07    2.295e+07
artık, dal 1/sqrt(M) ölçekli          1.640e+00    1.641e+00    1.568e+00
artık, 0,9/sqrt(M)                    1.549e+00    1.494e+00    1.506e+00
artık, 1,1/sqrt(M)                    1.599e+00    1.818e+00    1.742e+00
artık, son katman sıfır               1.000e+00    1.000e+00    1.001e+00

(I+J2)(I+J1)(I+J0) == 8 yolun toplamı : True
M=20: yol sayısı 2^20 = 1048576 ; ortalama yol uzunluğu = 10.0 ; std = 2.236
M=20: P(uzunluk <= 5) = 0.0207 ; P(uzunluk = 20, tam derin yol) = 9.54e-07

sıfır ilk. blok: |dW2| = 144.620  |dW1| = 0.000   blok çıkışı == girdi: True
bir adım sonra:  |dW1| = 487.629  (artık sıfır değil)

M=10, p_M=0,5: hayatta kalma olasılıkları: [0.95 0.9  0.85 0.8  0.75 0.7  0.65 0.6  0.55 0.5 ]
beklenen blok sayısı = 7.25 (en çok 10)
p_l = 0.70 | E[x + b F(x)] - (x + p_l F(x))        = 0.0029
         | E[x + (b/p_l) F(x)] - (x + F(x)) (ters ölçekli) = 0.0042

derinlik  tür     tohum1   tohum2   tohum3   (son eğitim kaybı)
       5  düz     0.172  0.026  0.031   ortalama 0.076
      31  düz     0.124  0.276  0.491   ortalama 0.297
      31  artık   0.011  0.011  0.008   ortalama 0.010

Bir katmanı/bloğu kaldırınca kayıp (tohum 1; kaldırmadan önceki kayıp parantezde):
düz   31 katman  (0.124)  tek tek kaldırılınca kayıp: ortalama 0.633, en kötü 4.185
artık 31 katman  (0.011)  tek tek kaldırılınca kayıp: ortalama 0.034, en kötü 0.137
```

![Düz ve artık ağlarda eğitim kaybı eğrileri](gorsel/k5-sek-06.png)

*Şekil 6. Koddaki eğitim deneyinin kayıp eğrileri (üç tohumun ortalaması, her 10 adımda bir nokta). 31 katmanlı düz ağın kaybı 5 katmanlıdan daha yavaş düşer ve sıçrar (ortalama eğri 200. adım civarında yükselir: tohumlardan biri dalgalanıyor); 31 katmanlı artık ağ en düşük kayba iner. Üç tohum, tek veri kümesi: eğilimi gösterir, kanıtlamaz.*

Çıktıyı oku:

- **Düz ağ kırılgandır.** He ilklendirmesi doğruyken oran 0,5 (1'e yakın); ağırlıkları %10 küçültünce 0,02 (50 kat kayıp), %10 büyütünce 65 (patlama). Ölçülen, beklenenin (*c*⁵⁰) 4 katı içinde; fark sonlu genişlikten (*D* = 64) gelen rastgelelik.
- **Artık ağ, dal ölçeksizse patlar:** oran 1,7×10⁷ (beklenen 2²⁵ = 3,4×10⁷). Kimlik yolu kaybolmayı önler, patlamayı değil.
- **Dal 1/√*M* ile ölçekliyse sınırlıdır:** ölçülen 1,640, beklenen (1 + 1/50)²⁵ = 1,641. Dalı %10 oynatınca 1,55 ve 1,60: neredeyse değişmez. Düz ağda aynı %10'luk oynatma oranı 0,02 ile 65 arasında savurdu. Artık yapı ilklendirme hatasına çok daha dayanıklı.
- **Sıfır ilklendirme:** oran tam 1,000; blok çıkışı girdiye eşit; ∇*W*₁ = 0 ama ∇*W*₂ ≠ 0; bir adımdan sonra ∇*W*₁ de sıfırdan farklı.
- **Stokastik derinlik:** iki özdeşlik Monte Carlo hatası (∼ 0,003) içinde tutuyor; beklenen blok sayısı 7,25.
- **Eğitim:** 31 katmanlı düz ağın son kaybı (ortalama 0,297), 5 katmanlı düz ağınkinden (0,076) yüksek; derinlik arttıkça bozulma. 31 katmanlı artık ağ en iyisi (0,010). Bu küçük bir deneydir (üç tohum, tek veri kümesi, *η* = 0,05); öğrenme oranı küçültülünce düz ağ da eğitilir ve fark azalır. Gözlemi tek başına kanıt sayma; makaledeki büyük ölçekli deneyin küçük bir benzeri olarak oku.
- **Blok silme:** düz ağdan tek katman silince kayıp ortalama 0,63'e çıkar (en kötü 4,2); artık ağdan tek blok silince 0,034 (en kötü 0,14). Topluluk yorumunun küçük ölçekli kanıtı.

#### PyTorch karşılığı

```
import torch
import torch.nn as nn
from torchvision.ops import StochasticDepth

class OnAktivasyonBlok(nn.Module):
    """Pre-activation temel blok: y = x + F(x), F = conv(relu(bn(conv(relu(bn(x))))))."""
    def __init__(self, c_giris, c_cikis, adim=1, sd_orani=0.0):   # sd_orani: dalın ATILMA olasılığı
        super().__init__()
        self.bn1 = nn.BatchNorm2d(c_giris)
        self.conv1 = nn.Conv2d(c_giris, c_cikis, 3, adim, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_cikis)
        self.conv2 = nn.Conv2d(c_cikis, c_cikis, 3, 1, 1, bias=False)
        # boyut ya da çözünürlük değişiyorsa izdüşüm kısayolu (1x1 evrişim)
        self.kisayol = None
        if adim != 1 or c_giris != c_cikis:
            self.kisayol = nn.Conv2d(c_giris, c_cikis, 1, adim, bias=False)
        self.sd = StochasticDepth(sd_orani, mode="row")   # dalı örnek başına kapatır; ters ölçekli
        nn.init.zeros_(self.conv2.weight)   # sıfır ilklendirme: dalın SON katmanı sıfır; dal başlangıçta 0 verir

    def forward(self, x):
        z = torch.relu(self.bn1(x))
        kisa = x if self.kisayol is None else self.kisayol(z)   # pre-act'te izdüşüm ReLU(BN(x)) üzerinden alınır
        dal = self.conv2(torch.relu(self.bn2(self.conv1(z))))
        return kisa + self.sd(dal)
```

Bu kod RTX 5070 Ti makinesinde, PyTorch 2.15 (CUDA 13.2) ve torchvision 0.29 ile, gerçek `torchvision.ops.StochasticDepth` kullanılarak çalıştırıldı (blok CPU'da çalıştı). Ölçüm (`conv2.weight` sıfır): çıkış girdiye eşit, `conv1`, `bn1`, `bn2` gradyanı 0, `conv2` gradyanı sıfırdan farklı. Ölçüm (`bn2.weight` sıfır, `conv2` rastgele): `conv1`, `conv2`, `bn2` gradyanının hepsi 0. Boyut değiştiren blok (8→16 kanal, adım 2): girdi [2, 8, 8, 8] ise çıkış [2, 16, 4, 4], girdi [2, 8, 4, 4] ise [2, 16, 2, 2]; izdüşüm 128 ağırlık. Notlar: (1) Pre-activation blokta dalın son katmanı `conv2`'dir ve ardında BN yoktur; sıfırlanan `conv2.weight`'tir. `bn2.weight`'i sıfırlamak burada dalı *ölü* bırakır: *γ* = 0, *β* = 0 iken BN çıkışı 0 olur; ReLU'nun 0'daki türevi 0'dır (PyTorch'ta), bu yüzden *γ*, *β* ve `conv1` gradyan almaz; `conv2`'nin girdisi 0 olduğundan onun gradyanı da 0 çıkar. (2) Özgün (post-activation) blokta son BN'nin *γ*'sını sıfırlamak doğrudur ve torchvision'daki `zero_init_residual=True` budur; orada BN çıkışından sonra toplama gelir ve *γ* gradyan alır. (3) İki iddiayı da kendin ölçerek doğrula (Kendin yap, görev 2'nin ek maddesi).

`StochasticDepth`'in kendisini ayrı dene (tohum 0, aynı makine):

```
import torch
from torchvision.ops import StochasticDepth

torch.manual_seed(0)
z = torch.ones(10000, 1, 1, 1)
sd = StochasticDepth(0.3, mode="row"); sd.train()
o = sd(z)
print("tutulan oran", round((o != 0).float().mean().item(), 4), "tutulanın değeri", o[o != 0].unique().tolist(), "ortalama", round(o.mean().item(), 4))
sd.eval(); print("eval kimlik:", torch.equal(sd(z), z))
zb = torch.ones(8, 1, 1, 1)
print("row  :", StochasticDepth(0.5, mode="row")(zb).flatten().tolist())
print("batch:", StochasticDepth(0.5, mode="batch")(zb).flatten().tolist())
print(sd)
```

```
tutulan oran 0.6972 tutulanın değeri [1.4285714626312256] ortalama 0.996
eval kimlik: True
row  : [2.0, 2.0, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0]
batch: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
StochasticDepth(p=0.3, mode=row)
```

Okuma: *p* atılma olasılığıdır. Tutulan örnekler 1/(1 − *p*) = 1,4286 ile çarpılır, bu yüzden eğitimde beklenen değer yaklaşık 1'dir. `mode="row"` her örnek için ayrı karar verir; `mode="batch"` bütün batch'i birden atar ya da tutar (burada hepsi 0). `eval()` modunda katman kimliktir. Bu ölçümlerin hepsi gerçek `torchvision.ops.StochasticDepth` ile alındı. `torchvision.models.ResNet` imzasında `zero_init_residual` var; `resnet18(zero_init_residual=True)` kurulunca `layer1[0].bn2.weight` normu 0'dır.

### Sık yapılan hatalar

**Hata 1: Boyut uyuşmazlığı.** Belirti: `RuntimeError: The size of tensor a must match the size of tensor b` toplama satırında. Neden: dal kanal ya da çözünürlüğü değiştirdi, kısayol değişmedi. Düzeltme: kısayola 1×1 izdüşüm (gerekirse adım 2) koy.

**Hata 2: Toplamadan sonra ReLU, "temiz kimlik yolu" beklemek.** Belirti: çok derin ağda (1000 katman) özgün blok kötü eğitiliyor. Neden: kimlik yolu ReLU'dan geçiyor (bölüm 5). Düzeltme: pre-activation sürümü ya da pre-norm.

**Hata 3: Artık bağlantı = patlamaya karşı koruma sanmak.** Belirti: artık ağda kayıp ilk adımlarda NaN. Neden: dal kazancı büyük, çarpan 1 + *ρ* büyük (kodda 1,7×10⁷). Düzeltme: dal çıkışını sıfır ya da küçük ilklendir; dalın girişini normalleştir; gerekirse gradyan kırpma (Konu 6).

**Hata 4: Stokastik derinlikte test zamanı ölçeği.** Belirti: çıkarım doğruluğu eğitimden belirgin düşük. Neden: iki kural karıştı: ters ölçekli eğitim ile çıkarımda *p* çarpanı (dal fazla küçülür) ya da ters ölçeksiz eğitim ile çıkarımda çarpansız dal (dal fazla büyük). Düzeltme: iki yöntemden birini seç. Ters ölçekli uygulamada çıkarımda `eval()` yeter; `StochasticDepth` eval modunda dalı olduğu gibi geçirir.

**Hata 5: İlk bloğa da stokastik derinlik uygulamak.** Belirti: eğitim kararsız. Neden: ilk bloklar sonraki blokların girdisini hazırlar; olasılık doğrusal azalmalıdır (*p*₁ 1'e yakın). Düzeltme: *p*ₗ kuralını kullan; kapatma oranını derinlikle artır.

**Hata 6: Sıfır ilklenmiş dalı "ölü" sanmak.** Belirti: ilk adımda dalın ilk katmanının gradyanı 0 görünüyor. Neden: *W*₂ = 0 iken ∇*W*₁ = 0; *W*₂ bir adımda güncellenince *W*₁ gradyan alır. Düzeltme: birkaç adım bekle; hata değildir.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Üç bloklu skaler artık ağ, *w* = [0,5, −0,3, 0,2] ve *g*₃ = 1. Giriş gradyanı *g*₀ kaçtır?

a) 1,26 (çarpım (1 + *w*ₖ))

b) −0,03 (çarpım *w*ₖ)

c) 0,40 (yalnız uzunluk-1 yollar)

d) 1,40 (kimlik artı uzunluk-1 yollar)

**Soru 2.** "56 katmanlı düz ağın eğitim hatası 20 katmanlıdan yüksek" gözlemi neyi gösterir?

a) Aşırı öğrenme: derin ağ eğitim verisini ezberliyor

b) Veri azlığı: derin ağ için örnek sayısı yetmiyor

c) Eniyileme zorluğu: kimlik çözümü bile bulunamıyor

d) Kaybolan gradyan: BatchNorm'lu ağda bile tek neden budur

**Soru 3.** Ters ölçekli stokastik derinlikte (*p* = 0,8) eğitimde dal *b*/*p* ile çarpılıyor. Çıkarımda ne yapılır?

a) Dal 0,8 ile çarpılır: *x* + 0,8*F*(*x*)

b) Hiçbir şey: *x* + *F*(*x*) hesaplanır

c) Dal 1/0,8 ile çarpılır: *x* + 1,25*F*(*x*)

d) Dal kapatılır: *x* aynen geçer

**Soru 4.** Dalın son katmanı *W*₂ = 0 ile ilklendirilmiş artık blokta ilk adımda hangi gradyan sıfırdır?

a) Dalın son katmanı *W*₂ için gradyan

b) Bloğun girişine giden gradyan *g*ₗ

c) Bütün parametreler için gradyan

d) Dalın ilk katmanı *W*₁ için gradyan

**Soru 5.** 10 bloklu artık ağ kaç yola açılır ve yolların ortalama uzunluğu nedir?

a) 10 yol; ortalama uzunluk 10

b) 100 yol; ortalama uzunluk 5

c) 1024 yol; ortalama uzunluk 5

d) 1024 yol; ortalama uzunluk 10

### Kendin yap

1. **Kaynağa bakmadan yaz.** *w* = [0,5, −0,3, 0,2] için artık zincirde *g*₀'ı üç yolla hesapla: (a) çarpım ∏(1 + *w*ₖ); (b) özyineleme *g*ₗ = (1 + *w*ₗ)*g*ₗ₊₁; (c) sekiz yolun toplamı (`itertools.product([0,1], repeat=3)` ile). Beklenen: üçü de 1,26. Aynı *w* ile düz ağın *g*₀ = −0,03 olduğunu göster.
2. **Bozup ölç.** Koddaki bölüm 1'de *M*'yi 50'den 100'e çıkar. Beklenen: "düz, c=0,9" oranı 0,9¹⁰⁰ ≈ 2,7×10⁻⁵ mertebesine düşer; "artık, dal 1/√*M* ölçekli" oran yaklaşık 1,65'te kalır (derinlikten bağımsız; *ρ*² = 1/*M* kullan); "ölçeksiz" oran 2⁵⁰ ≈ 10¹⁵'e çıkar. Ölçümünle `(1 + ρ^2)^(M/2)` formülünü karşılaştır. Ek madde: PyTorch bloğunu iki kez kur, birinde `conv2.weight`, ötekinde `bn2.weight` sıfırlansın; her ikisinde tek ileri-geri geçişten sonra `conv1`, `conv2` ve `bn2` gradyan normlarını yazdır. Beklenen (kodun altındaki not 1'e göre): `bn2.weight` sıfırlanınca üçünün gradyanı da 0; `conv2.weight` sıfırlanınca `conv2` gradyanı sıfırdan farklı.
3. **Medium yazısı.** Başlık önerisi: "Artık bağlantı neden çalışır? Gradyanın çarpım değil toplam olduğu yer". Üç şekil fikri: (1) üç bloklu ağın sekiz yola açılışı, uzunluğa göre renkli (Şekil 2 gibi); (2) kendi ölçümünle gradyan normu - katman grafiği (log ekseni; düz c=0,9/1,1 ile artık ölçeksiz/ölçekli); (3) tek blok silme deneyinin çubuk grafiği: düz ağa karşı artık ağ.

## Konu 6: Gradyan kırpma

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 5).** Dalı ölçeksiz bir artık ağda 50 blok sonunda gradyan neden patlar? Büyüklük mertebesi nedir?

**Soru 2 (Ders 3.3).** Adam'ın güncellemesi gradyan ölçeğine neden değişmezdir?

**Soru 3 (Ders 3.3).** Mini-batch gradyanının normu batch boyutu *B* ile nasıl değişir?

### Neden gerekli

Eğitimin 8000. adımında kayıp düşüyordu. Sonra bir adımda kayıp 50'ye sıçradı. Birkaç adım sonra `nan`. Eğitim öldü. Ağırlıklar geri dönülmez biçimde bozuldu.

Bu olayın tipik mekanizması şu: bir adımda gradyan normu normalin yüzlerce katı oldu. Ağırlıklara *η*·*g* çıkarıldı; adım o kadar büyüktü ki ağırlıklar kayıp yüzeyinin çok uzak, çok yüksek bir bölgesine fırladı. Orada gradyan daha da büyüktü. Kendini besleyen bir patlama.

Gradyan kırpma (gradient clipping) bu mekanizmayı keser: **gradyan ne kadar büyük olursa olsun adım boyunu bir üst sınırla sınırla.** Dil modellerinde ve özyinelemeli ağlarda standart bir araçtır. Dikkat: kırpma bir *güvenlik ağıdır*, hata ayıklamanın yerine geçmez. Bu derste önce aracı, sonra ne zaman ve nasıl kullanılacağını, en sonda NaN ayıklama sırasını öğreneceksin.

### Sezgi

Kayıp yüzeyinde bazı yerler *uçurum* (cliff) gibidir: ince bir duvarın bir yanında kayıp küçük, öbür yanında çok büyük. Duvarın yakınında gradyan çok büyüktür. Küçük bir öğrenme oranı bile, çarpım *η*‖*g*‖ büyük olduğu için ağırlığı uçurumdan fırlatır.

![Uçurum şeklindeki kayıp ve kırpmalı yörünge](gorsel/k6-sek-01.png)

*Şekil 1. Kodda kullanılan uçurum: *L*(*w*) = (*w*³⁰ − 0,5)² (logaritmik dikey eksen). Kırpmasız SGD *w* = 1,12 noktasında gradyan 47 283 olduğundan *w* = −46'ya fırlar ve NaN olur. Normu 1'e kırpılmış gradyanla her adım en çok *η* = 0,001 yol alır ve *w*\* ≈ 0,977'ye iner (noktalar her 10 adım).*

Kırpmanın fikri basittir: gradyanın *yönü* doğru bilgidir (kaybı artıran yönün tersi), *büyüklüğü* uçurumda güvenilmezdir. Yönü tut, büyüklüğü sınırla. İki yaygın yol vardır; ikisi de yönü aynı ölçüde korumaz (Şekil 2).

![Norma göre ve değere göre kırpmanın vektör üzerindeki etkisi](gorsel/k6-sek-02.png)

*Şekil 2. İki parametreli bir gradyan *g* = (3, 4), ‖*g*‖ = 5. Norma göre kırpma (*τ* = 1) vektörü aynı doğru üzerinde (0,6; 0,8)'e küçültür. Değere göre kırpma (*c* = 1) her bileşeni ayrı sıkıştırır ve (1; 1) verir; yön 53,1°'den 45°'ye döner.*

### Matematik: adım adım

#### 1. Patlayan gradyanın belirtileri

- **Kayıp:** aniden sıçrar (ör. 0,3 → 50), sonra `nan` ya da `inf` olur. Ya da sıçradıktan sonra yavaş yavaş geri döner.
- **Gradyan normu:** sıçrama adımında normal değerinin yüzlerce katı. İzlenirse kayıptan *önce* işaret verir.
- **Ağırlık normu:** bir adımda fırlar.
- **Doğruluk:** bir adımda şansa düşer ve sonra geri toparlanır.

Her sıçrama patlayan gradyan değildir: bozuk bir batch, çok yüksek öğrenme oranı, taşan bir işlem de aynı belirtiyi verir. Kırpma belirtiyi örter; neden başka yerdedir. Önce izle, sonra kırp.

#### 2. Kırpma neden işe yarar: adım boyu sınırı

Düz SGD: *θ*ₜ = *θ*ₜ₋₁ − *η* *g*ₜ (*g*ₜ: *θ*ₜ₋₁ noktasındaki gradyan). Adımın büyüklüğü *η*‖*g*ₜ‖; sınırsızdır. Norma göre kırpılmış gradyan *g*′ için ‖*g*′‖ ≤ *τ*, dolayısıyla

![Formül: \|\Delta\theta\|=\eta\,\|g'\|\le\eta\,\tau](gorsel/k6-form-01.png)

Yani adım boyu *ητ*'yı hiçbir zaman aşmaz. Uçurum ne kadar dik olursa olsun ağırlık en çok bu kadar yer değiştirir.

#### 3. Değere göre kırpma

*g* = (*g*₁, …, *g*ₙ) gradyan vektörü, *c* > 0 eşik. Her bileşen ayrı sıkıştırılır:

![Formül: g_i'=\max\!\big(-c,\ \min(c,\ g_i)\big)=\mathrm{clip}(g_i,-c,c)](gorsel/k6-form-02.png)

Özellikler:

- |*g*ᵢ| ≤ *c* olan bileşenler dokunulmadan kalır; büyükler ±*c*'ye sabitlenir.
- **İniş yönü korunur:** *g*ᵢ′ ile *g*ᵢ aynı işaretlidir (ya da *g*ᵢ′ = 0). Bu yüzden ⟨*g*, *g*′⟩ = Σᵢ *g*ᵢ*g*ᵢ′ ≥ 0; *g* ≠ 0 ise > 0. −*g*′ hâlâ kaybı azaltan (mini-batch için) bir yöndür.
- **Doğrultu değişir:** bileşenler farklı oranlarda küçülür. Örnek *g* = (3, 4), *c* = 1: *g*′ = (1, 1). Açı arctan(4/3) = 53,1° iken 45° olur. Kosinüs benzerliği: (3·1 + 4·1)/5·√2 = 7/7,071 = 0,9899.
- Eşiğin anlamı parametre sayısına bağlıdır: büyük modelde bileşen başına küçük değerler bile büyük bir norm yapar.

> **Sonuç.** Değere göre kırpma: *g*ᵢ′ = clip(*g*ᵢ, −*c*, *c*). İniş yönü korunur (⟨*g*, *g*′⟩ ≥ 0); doğrultu değişir (örnek: 53,1° → 45°).

#### 4. Norma göre kırpma

Bir eşik *τ* > 0. Kural: *g*'nin normu *τ*'yu aşıyorsa, *g*'yi öyle bir pozitif sayıyla çarp ki normu tam *τ* olsun:

![Formül: g'=s\,g,\qquad s=\min\!\Big(1,\ \frac{\tau}{\|g\|}\Big)](gorsel/k6-form-03.png)

Türetme: ‖*g*′‖ = *τ* istiyoruz; *g*′ = *s* *g* için ‖*g*′‖ = *s*‖*g*‖, buradan *s* = *τ*/‖*g*‖. Norm zaten *τ*'dan küçükse *s* = 1 (dokunma). Özellikler:

- ‖*g*′‖ = min(‖*g*‖, *τ*).
- **Yön tam korunur:** *g*′, *g*'nin pozitif katıdır; kosinüs 1.
- ⟨*g*, *g*′⟩ = *s*‖*g*‖² ≥ 0: iniş yönü.
- Kırpma yokken (‖*g*‖ ≤ *τ*) algoritma düz SGD'dir. Yani kırpma yalnız anormal adımlarda devreye girer.
- Etkin öğrenme oranı: *η*ₑₜₖᵢₙ = *η*·*s* = *η* min(1, *τ*/‖*g*‖). Normun büyüdüğü yerde öğrenme oranı kendiliğinden küçülür. Bu, Ders 3.3'teki *η* < 2/*λ*ₘₐₓ koşuluyla aynı ruhtadır: gradyanın (ve çoğu zaman eğriliğin) büyük olduğu yerde adım küçülür. Eşdeğerlik iddiası değildir; kırpma eğriliği ölçmez, yalnız gradyan normuna bakar.

**Kaynak: Pascanu, Mikolov ve Bengio (2013).** Norma göre kırpma bu makalenin Algoritma 1'idir: *ĝ* ← ∂ℰ/∂*θ*; ‖*ĝ*‖ ≥ eşik ise *ĝ* ← (eşik/‖*ĝ*‖)*ĝ*. (Bizim *τ*'muz makalenin "eşik"idir; kayıp ℰ bizim *L*'mizdir.) Gerekçeleri: gradyan patladığında eğrilik de patlar ve kayıp yüzeyinde dik bir *duvar* oluşur (makalenin Şekil 6'sı). Duvarın yakınında düz bir gradyan adımı vadinin çok ötesine fırlatır. Kırpma yönü koruyup adımı sınırlar; model duvarın yanındaki düzgün bölgede kalır. Yazarlar kırpmayı "öğrenme oranını gradyan normuna göre uyarlamak" diye de yorumlar. Kırpma bu makaleden önce de vardı: Mikolov eleman bazında (değere göre) kırpma kullanmıştı; makale norm kırpmayı bu fikrin kuramsal gerekçesi daha güçlü bir sürümü olarak sunar (mini-batch için hep iniş yönünde kalır) ve iki sürümün pratikte benzer davrandığını belirtir.

PyTorch'un `clip_grad_norm_` işlevi aynı formülü kullanır; kararlılık için paydaya 10⁻⁶ ekler: *s* = min(1, *τ*/(‖*g*‖ + 10⁻⁶)) ve **kırpmadan önceki** normu döndürür. İzleme için bu dönüş değerini kullan.

> **Sonuç.** Norma göre kırpma: *g*′ = *g*·min(1, *τ*/‖*g*‖). ‖*g*′‖ = min(‖*g*‖, *τ*); yön tam korunur; adım ≤ *ητ*; etkin öğrenme oranı *η* min(1, *τ*/‖*g*‖).

#### 5. Küresel (global) norm

Modelde birçok parametre tensörü vardır: *W*₁, *b*₁, *W*₂, … Gradyanları `g_1, …, g_K`. Hepsini tek bir uzun vektör gibi düşün; normu:

![Formül: \|g\|_{\text{küresel}}=\sqrt{\sum_{k=1}^{K}\|g_k\|^2}](gorsel/k6-form-04.png)

Kırpma bu küresel norma göre yapılır ve **aynı katsayı** *s* bütün tensörlere uygulanır. Böylece tensörler arasındaki oranlar (modelin "gradyan yönü") korunur. Tensörleri ayrı ayrı kırpmak bu oranları bozar: Elle örnekte göreceğiz.

Pratik ayrıntılar:

- **Sıra:** `backward()` → (AMP varsa `unscale_`, Ders 3.6) → kırp → `step()`. Kırpma gradyan hesaplandıktan sonra, güncellemeden önce olmalıdır.
- **AMP:** gradyanlar kayıp ölçeğiyle çarpılıdır (ör. 65 536 kat); önce `unscale_` yapılmazsa eşik anlamsız olur.
- **Gradyan biriktirme:** mikro-batch'lerin gradyanı toplandıktan sonra bir kez kırp (her mikro-batch'te değil; Ders 3.6).
- **DDP:** gradyanlar geri geçiş sırasında süreçler arasında ortalanır; kırpma bundan sonra her süreçte aynı değeri hesaplar (Ders 3.6).

#### 6. Eşik seçimi: gradyan normu dağılımına bak

Eşik bir hiperparametredir ve evrensel bir değeri yoktur. Pascanu ve arkadaşları da yeterince uzun bir süre boyunca ortalama gradyan normuna bakmayı önerir ve eğitimin eşiğe çok duyarlı olmadığını bildirir. Yöntem:

1. Kırpmayı kapat (ya da çok büyük bir eşik ver). Eğitimi bir süre çalıştır; her adımda küresel normu kaydet.
2. Normların dağılımına bak: ortanca, 90. ve 99. yüzdelik, en büyük değer. Kayıp sıçramaları ile norm sıçramalarını eşleştir.
3. Eşiği tipik normun biraz üstüne koy: ortancadan belirgin büyük, sıçramalardan küçük (ör. 90. yüzdelik; Tuning Playbook bu yüzdeliği başlangıç noktası olarak önerir). Kırpma yalnız nadir adımlarda tetiklenir.
4. Eğitimde **kırpılan adım oranını** izle. Oran sürekli %20-30'un üzerindeyse eşik düşük olabilir; yarıdan fazlasıysa (Tuning Playbook bunu "aşırı agresif" sayar ve böyle bir kırpma gerekiyorsa öğrenme oranını düşürmeyi önerir) eşik çok düşük ya da öğrenme oranı çok yüksektir; kırpma kalıcı bir öğrenme oranı azaltmasına dönüşmüştür.

Kural bağlıdır:

- **Kayıp ölçeği:** kayıp toplam yerine ortalama alınırsa gradyan *N* kat küçülür. Eşik taşınmaz.
- **Batch boyutu:** Soru 3'ün sonucu: batch büyüdükçe norm düşer. Batch'i değiştirirsen dağılımı yeniden ölç.
- **Hazır değerler:** dil modeli eğitiminde yaygın değer 1,0'dır (örneğin GPT-3 makalesi, Ek B: "küresel gradyan normunu 1,0'da kırpıyoruz"; makale metninden doğrulandı). Bu yalnız başlangıç noktasıdır; kendi normlarını ölç.

![Gradyan normunun eğitim boyunca değişimi ve yüzdelik çizgileri](gorsel/k6-sek-03.png)

*Şekil 3. Koddaki eğitimden (öğrenme oranı 0,6, kırpmasız) 1500 adımlık küresel gradyan normu (logaritmik eksen; tohum 2). Yatay çizgiler: tüm koşulların birleşik yüzdelikleri. Normun çoğu 0,6'nın altındadır; 17. adımda 13,6'ya çıkar (bu koşunun ortancası 0,16; yaklaşık 86 kat). Eşik, bu sıçramaların altına konur.*

#### 7. Adam ile etkileşim

Ders 3.3'ten: Adam güncellemesi *u*ₜ = *m̂*ₜ/(√(*v̂*ₜ) + *ε*), *m*ₜ = *β*₁*m*ₜ₋₁ + (1 − *β*₁)*g*ₜ, *v*ₜ = *β*₂*v*ₜ₋₁ + (1 − *β*₂)*g*ₜ²; varsayılan *β*₁ = 0,9, *β*₂ = 0,999.

![Türetme kartı: 7. Adam ile etkileşim](gorsel/k6-tur-01.png)

*Türetme kartı: Adam ile etkileşim (adımlar numaralı).*

![Adam güncelleme büyüklüğü sıçramadan sonra](gorsel/k6-sek-04.png)

*Şekil 4. Koddaki Adam deneyi: 3000. adımda gradyan 1000 katına çıkıyor. Eleman başına güncelleme büyüklüğü (50 adımlık ortalama). Kırpmasızda sıçrama adımı 3,05'e fırlar, sonra binlerce adım boyunca normalin çok altında kalır. *τ* = 15 ile kırpılınca güncelleme hiç bozulmaz (0,23).*

> **Sonuç.** Norma göre kırpma: *g*′ = *g*·min(1, *τ*/‖*g*‖); yön korunur, adım ≤ *ητ*. Değere göre kırpma yönü değiştirir. Küresel norm tüm tensörlere aynı katsayıyı uygular. Adam'da kırpma, sıçramanın *v*'yi uzun süre şişirmesini engeller; sabit katsayı Adam'ı değiştirmez. Eşik, kırpmasız normların dağılımından (ör. 90. yüzdelik) seçilir ve kırpılan adım oranı izlenir.

#### 8. Gradyan normunu izlemek

Her adımda şunları kaydet:

- Kırpmadan *önceki* küresel norm (`clip_grad_norm_`'in dönüş değeri).
- Kırpılan adım oranı (son 100 adımın hareketli ortalaması).
- Kayıp ve öğrenme oranı. Sıçramaları aynı grafikte karşılaştır.
- Sıçrama adımlarında batch'in kimliği (indeks listesi). Aynı örnekler tekrar tekrar sıçrama yapıyorsa sorun veridir.
- Ara sıra katman başına normlar (Konu 1, Ders 3.6). Sıçramanın hangi katmandan başladığını gösterir.

#### 9. NaN ayıklama sırası

Kayıp `nan` oldu. Aşağıdaki sırayla ilerle. Sıra, en ucuz ve en olası nedenden başlar; kırpma en sondadır çünkü kırpma NaN'ı düzeltemez (*g*·*s* ile *g* = NaN hâlâ NaN'dır; kodda gösterilir).

![NaN ayıklama sırası: veriden güvenlik ağına](gorsel/k6-sek-05.png)

*Şekil 5. NaN ayıklama sırası. Her adımda bir sonrakine yalnız o adımın nedeni elendiyse geç.*

![Türetme kartı: 9. NaN ayıklama sırası](gorsel/k6-tur-02.png)

*Türetme kartı: NaN ayıklama sırası (adımlar numaralı).*

Neden bu sıra: veri ve ileri geçiş hataları kırpmayla düzelmez; kırpma yalnız belirtiyi örter ve asıl nedeni gizler.

### Elle örnek

#### Norma göre kırpma, tek vektör

*g* = (3, 4), *τ* = 1.

![Türetme kartı: Norma göre kırpma, tek vektör](gorsel/k6-tur-03.png)

*Türetme kartı: Norma göre kırpma, tek vektör (adımlar numaralı).*

#### Küresel norm, iki tensör

`g_W = [[3, 0], [0, 4]]`, `g_b = (12)`, *τ* = 1,3.

![Türetme kartı: Küresel norm, iki tensör](gorsel/k6-tur-04.png)

*Türetme kartı: Küresel norm, iki tensör (adımlar numaralı).*

#### Uçurum: tek adım

*L*(*w*) = (*w*³⁰ − 0,5)², *w* = 1,12. *w*³⁰ = 29,96, *w*²⁹ = 26,75.

![Türetme kartı: Uçurum: tek adım](gorsel/k6-tur-05.png)

*Türetme kartı: Uçurum: tek adım (adımlar numaralı).*

#### Adam ve sıçrama: tek adım

Durağan hâl: *v* ≈ 1, *m* ≈ 0, *β*₁ = 0,9, *β*₂ = 0,999, bias düzeltmesi ihmal (geç adım). Bir koordinatta *g* = 100 geliyor.

![Türetme kartı: Adam ve sıçrama: tek adım](gorsel/k6-tur-06.png)

*Türetme kartı: Adam ve sıçrama: tek adım (adımlar numaralı).*

### Kod: sıfırdan

NumPy kodu beş iş yapar: (1) `global_norm`, `deger_kirp`, `norm_kirp` işlevlerini yazar ve elle örneklerle doğrular; (2) skaler uçurumda kırpmasız ve kırpmalı SGD'yi karşılaştırır; (3) Adam'ın sıçramaya tepkisini ölçer; (4) 14 doğrusal katmanlı (13 gizli + çıkış) düz bir ağda kırpmasız gradyan normlarını kaydedip yüzdeliklerden eşik seçer ve eşiklerin etkisini üç tohumda karşılaştırır; (5) NaN'lı gradyanda kırpmanın işe yaramadığını ve adımın atlanması gerektiğini gösterir.

```
import numpy as np, warnings
warnings.filterwarnings("ignore")                  # taşma uyarıları beklenen (uçurum deneyi)

# ============ 1) Kırpma işlevleri ============
def global_norm(gradlar):
    """Bütün parametre gradyanları tek bir uzun vektör gibi: sqrt(toplam ||g_k||^2)."""
    return float(np.sqrt(sum((g ** 2).sum() for g in gradlar)))

def deger_kirp(gradlar, c):
    """Her elemanı [-c, c] aralığına sıkıştırır (yön değişebilir)."""
    return [np.clip(g, -c, c) for g in gradlar]

def norm_kirp(gradlar, tau, eps=1e-6):
    """Küresel norm tau'dan büyükse bütün gradyanları aynı katsayıyla küçültür (yön korunur)."""
    n = global_norm(gradlar)                       # kırpmadan ÖNCEKİ norm (izlemek için döndürülür)
    katsayi = np.minimum(1.0, tau / (n + eps))     # PyTorch ile aynı: max_norm / (toplam_norm + 1e-6), en çok 1
    return [g * katsayi for g in gradlar], n

def kosinus(a, b):
    a, b = np.concatenate([x.ravel() for x in a]), np.concatenate([x.ravel() for x in b])
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

# Elle örnek 1: tek vektör g = (3, 4), ||g|| = 5
g = [np.array([3.0, 4.0])]
gn, n = norm_kirp(g, 1.0, eps=0.0)
gd = deger_kirp(g, 1.0)
print("norm kırpma (tau=1)  :", gn[0], " norm", global_norm(gn), " kosinüs", round(kosinus(g, gn), 4))
print("değer kırpma (c=1)   :", gd[0], " norm", round(global_norm(gd), 4), " kosinüs", round(kosinus(g, gd), 4))

# Elle örnek 2: iki tensör (W ve b), küresel norm
gW, gb = np.array([[3.0, 0.0], [0.0, 4.0]]), np.array([12.0])
gl, n = norm_kirp([gW, gb], 1.3, eps=0.0)
print("küresel norm (önce)  :", n, " katsayı", 1.3 / n, " sonra", round(global_norm(gl), 4))
print("kırpılmış W, b       :", gl[0].round(4).tolist(), gl[1].round(4).tolist())
ayri = [norm_kirp([t], 1.3, eps=0.0)[0][0] for t in (gW, gb)]       # her tensörü ayrı kırpmak
print("oran ||gb||/||gW||   : önce %.2f | küresel kırpma sonrası %.2f | tensör başına kırpma sonrası %.2f" % (
    12 / 5, global_norm([gl[1]]) / global_norm([gl[0]]), global_norm([ayri[1]]) / global_norm([ayri[0]])))

# ============ 2) Uçurum: skaler özyinelemeli ağ h_T = w^T, kayıp (w^T - y)^2 ============
T, y = 30, 0.5
kayip = lambda w: (w ** T - y) ** 2
grad = lambda w: 2 * (w ** T - y) * T * w ** (T - 1)
print("\nw* = y^(1/T) = %.4f ; w=1,12 noktasında gradyan = %.0f" % (y ** (1 / T), grad(1.12)))
eta, tau_u = 1e-3, 1.0
yol_k, yol_u = [np.float64(1.12)], [np.float64(1.12)]
for adim in range(300):
    yol_u.append(yol_u[-1] - eta * grad(yol_u[-1]))                              # kırpmasız
    gk = grad(yol_k[-1]); gk = gk if abs(gk) <= tau_u else tau_u * np.sign(gk)    # |g| <= tau (tek boyutta norm = |g|)
    yol_k.append(yol_k[-1] - eta * gk)                                            # kırpmalı
print("kırpmasız  w:", [float(np.round(w, 3)) for w in yol_u[:4]], "...", float(yol_u[-1]))
print("kırpmalı   w:", [round(float(w), 3) for w in (yol_k[0], yol_k[1], yol_k[10], yol_k[50], yol_k[100], yol_k[150], yol_k[300])])
print("kırpmalı son kayıp: %.2e" % kayip(yol_k[-1]))

# ============ 3) Adam ve ani sıçrama (spike) ============
rng = np.random.default_rng(0)
D = 100                                            # parametre sayısı
def adam_sicrama(tau, sicrama=1000.0, N=6000, b1=0.9, b2=0.999, eps=1e-8):
    m, v, U = np.zeros(D), np.zeros(D), []
    for t in range(1, N + 1):
        g = rng.normal(size=D)                     # normal gradyan: norm ~ 10
        if t == 3000: g = g * sicrama              # 3000. adımda 1000 kat sıçrama
        n = np.linalg.norm(g)
        if tau is not None and n > tau: g = g * tau / n
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        u = (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)    # Adam güncellemesi (lr'siz)
        U.append(np.linalg.norm(u) / np.sqrt(D))   # eleman başına ortalama büyüklük
    return np.array(U)
print("\nAdam güncelleme büyüklüğü (eleman başına, lr'siz):")
adam_sonuc = {}
for ad, tau in [("kırpmasız", None), ("norm kırpma tau=15", 15.0)]:
    U = adam_sicrama(tau); adam_sonuc[ad] = U
    print("%-20s normal %.3f | sıçrama adımı %.3f | sonraki 100 adım %.3f | 500. adımdan sonra %.3f | 2000. adımdan sonra %.3f" % (
        ad, U[2000:2900].mean(), U[2999], U[3000:3100].mean(), U[3500:3600].mean(), U[5000:5100].mean()))
print("tek sıçrama sınırı (1-b1)/sqrt(1-b2) = %.2f" % (0.1 / np.sqrt(0.001)))

# ============ 4) Gerçek bir eğitimde gradyan normu dağılımı ve eşik seçimi ============
def iki_ay(n, r):
    t = r.uniform(0, np.pi, n // 2)
    a = np.c_[np.cos(t), np.sin(t)]; b_ = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    return np.vstack([a, b_]) + r.normal(0, 0.12, (n, 2)), np.r_[np.zeros(n // 2), np.ones(n // 2)]
X, Y = iki_ay(400, np.random.default_rng(0))
H = 16
def kur(n, seed):                                  # düz ReLU ağı: 1 giriş + n gizli + 1 çıkış = 14 doğrusal katman
    r = np.random.default_rng(seed)
    return [r.normal(0, 1.0, (H, 2))] + [r.normal(0, np.sqrt(2 / H), (H, H)) for _ in range(n)] + [r.normal(0, H ** -0.5, (1, H))]

def egitim_adimi(Ws, lr, tau, r, bs=32):
    idx = r.choice(len(Y), bs, replace=False); xb, yb = X[idx], Y[idx]
    hs, ms = [xb], []
    for W in Ws[:-1]:
        z = hs[-1] @ W.T; ms.append(z > 0); hs.append(np.maximum(z, 0))
    p = 1 / (1 + np.exp(-np.clip((hs[-1] @ Ws[-1].T)[:, 0], -30, 30)))
    kayip_ = -np.mean(yb * np.log(p + 1e-12) + (1 - yb) * np.log(1 - p + 1e-12))
    gd = ((p - yb) / bs)[:, None]; gr = [None] * len(Ws)
    gr[-1] = gd.T @ hs[-1]; gd = gd @ Ws[-1]
    for i in range(len(Ws) - 2, -1, -1):           # geri geçiş (Ders 6, 8)
        gd = gd * ms[i]; gr[i] = gd.T @ hs[i]; gd = gd @ Ws[i]
    if tau is None: n = global_norm(gr)
    else: gr, n = norm_kirp(gr, tau)               # kırpma: geri geçişten sonra, güncellemeden önce
    for W, q in zip(Ws, gr): W -= lr * q
    return kayip_, n

LR, ADIM = 0.6, 1500
havuz, norm_seri = [], None
for tohum in (1, 2, 3):                            # kırpmasız koşular: normları kaydet
    Ws, r = kur(12, tohum), np.random.default_rng(5 + tohum)
    N = [egitim_adimi(Ws, LR, None, r)[1] for _ in range(ADIM)]
    havuz += N
    if tohum == 2: norm_seri = N                   # sıçrayan tohum: şekil için sakla
yuzdelik = np.percentile(havuz, [50, 75, 90, 99])
print("\nkırpmasız gradyan normu yüzdelikleri (50/75/90/99): %s ; en büyük %.1f" % (yuzdelik.round(3), max(havuz)))
print("%-12s %-8s  %s" % ("eşik", "değer", "tohum başına (son kayıp, en yüksek kayıp, kırpılan adım oranı)"))
for ad, tau in [("yok", None), ("p99", yuzdelik[3]), ("p90", yuzdelik[2]), ("p75", yuzdelik[1]), ("p50", yuzdelik[0])]:
    satir = []
    for tohum in (1, 2, 3):
        Ws, r = kur(12, tohum), np.random.default_rng(5 + tohum)
        K, Ns = zip(*[egitim_adimi(Ws, LR, tau, r) for _ in range(ADIM)])
        satir.append("(%.3f, %.2f, %.2f)" % (np.mean(K[-100:]), max(K), np.mean(np.array(Ns) > (tau or 1e18))))
    print("%-12s %-8s  %s" % (ad, "-" if tau is None else "%.2f" % tau, "  ".join(satir)))

# ============ 5) NaN koruması: sonlu olmayan gradyanda adımı atla ============
bozuk = [np.array([1.0, np.nan]), np.array([2.0])]
ham, n = norm_kirp(bozuk, 1.0)
print("\nNaN içeren gradyan: norm =", n, "| kırpmış gradyan:", ham[0], "(kırpma NaN'ı düzeltmez)")
print("adımı atla (np.isfinite(norm) == %s): güncelleme yapılmaz, bu batch kaydedilir" % bool(np.isfinite(n)))
```

Beklenen çıktı (bu makinede gerçekten çalıştırıldı, yaklaşık 4 saniye; sayılar tohuma bağlıdır):

```
norm kırpma (tau=1)  : [0.6 0.8]  norm 1.0  kosinüs 1.0
değer kırpma (c=1)   : [1. 1.]  norm 1.4142  kosinüs 0.9899
küresel norm (önce)  : 13.0  katsayı 0.1  sonra 1.3
kırpılmış W, b       : [[0.3, 0.0], [0.0, 0.4]] [1.2]
oran ||gb||/||gW||   : önce 2.40 | küresel kırpma sonrası 2.40 | tensör başına kırpma sonrası 1.00

w* = y^(1/T) = 0.9772 ; w=1,12 noktasında gradyan = 47283
kırpmasız  w: [1.12, -46.163, 9.365427753626412e+96, -inf] ... nan
kırpmalı   w: [1.12, 1.119, 1.11, 1.07, 1.02, 0.977, 0.977]
kırpmalı son kayıp: 9.98e-31

Adam güncelleme büyüklüğü (eleman başına, lr'siz):
kırpmasız            normal 0.228 | sıçrama adımı 3.048 | sonraki 100 adım 0.297 | 500. adımdan sonra 0.041 | 2000. adımdan sonra 0.068
norm kırpma tau=15   normal 0.229 | sıçrama adımı 0.229 | sonraki 100 adım 0.220 | 500. adımdan sonra 0.232 | 2000. adımdan sonra 0.225
tek sıçrama sınırı (1-b1)/sqrt(1-b2) = 3.16

kırpmasız gradyan normu yüzdelikleri (50/75/90/99): [0.258 0.396 0.592 1.443] ; en büyük 13.6
eşik         değer     tohum başına (son kayıp, en yüksek kayıp, kırpılan adım oranı)
yok          -         (0.262, 0.80, 0.00)  (0.471, 3.68, 0.00)  (0.269, 0.99, 0.00)
p99          1.44      (0.263, 0.96, 0.01)  (0.256, 4.92, 0.01)  (0.454, 0.83, 0.01)
p90          0.59      (0.253, 1.62, 0.18)  (0.248, 0.73, 0.16)  (0.252, 1.19, 0.21)
p75          0.40      (0.256, 0.89, 0.42)  (0.252, 0.77, 0.41)  (0.253, 0.77, 0.47)
p50          0.26      (0.256, 0.96, 0.76)  (0.250, 0.78, 0.73)  (0.253, 0.90, 0.80)

NaN içeren gradyan: norm = nan | kırpmış gradyan: [nan nan] (kırpma NaN'ı düzeltmez)
adımı atla (np.isfinite(norm) == False): güncelleme yapılmaz, bu batch kaydedilir
```

Çıktıyı oku:

- Elle örnekler birebir tutuyor: (3, 4) → (0,6; 0,8), küresel norm 13 → 1,3, oran 2,40 korunuyor; tensör başına kırpmada oran 1,00'a düşüyor.
- Uçurum: kırpmasız ilk adımda *w* = −46,16, sonra 10⁹⁶, −∞, NaN. Kırpmalı yol *w*\* = 0,977'ye iner (son kayıp 10⁻³⁰).
- Adam: sıçrama adımında güncelleme 3,05 (kuramsal sınır 3,16; normal 0,23). Sıçramadan 500 adım sonra 0,041, 2000 adım sonra 0,068 (normal 0,228): uzun süren yavaşlama. *τ* = 15 ile hep ≈ 0,23.
- Gradyan normu: ortanca 0,26, 90. yüzdelik 0,59, 99. yüzdelik 1,44, en büyük 13,6 (ortancanın 50 katı). Eşik tablosu (öğrenme oranı 0,6):  Kırpmasız: bir tohumda son kayıp 0,471 (sıçrama sonrası toparlanamıyor), en yüksek kayıp 3,68. p99 (1,44): kırpma neredeyse hiç tetiklenmiyor (%1) ve bir tohum yine 0,454'te kalıyor; bir tohumda en yüksek kayıp 4,92. Eşik fazla yüksek. p90 (0,59): üç tohum da 0,25 civarına iniyor; en yüksek kayıp 1,62'yi aşmıyor; adımların %16-21'i kırpılıyor. p75 (0,40): benzer sonuç, adımların %41-47'si kırpılıyor. p50 (0,26): son kayıplar yine 0,25 civarında, ama adımların %73-80'i kırpılıyor; kırpma fiilen kalıcı bir öğrenme oranı azaltmasına dönüşmüş.  Bu tek bir küçük deneydir. Sonuçlar yönü gösterir; kendi modelinde kendi dağılımını ölç.
- NaN'lı gradyan kırpmadan sonra da NaN. Çözüm: normu denetle, sonlu değilse adımı atla.

#### PyTorch karşılığı

```
import torch
from torch import nn

model = nn.Linear(10, 1)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
MAX_NORM = 1.0                                   # eşik: kırpmasız normların dağılımından seçilir
loss_fn = nn.MSELoss()

def egitim_adimi(x, y):
    opt.zero_grad(set_to_none=True)
    loss = loss_fn(model(x), y)
    if not torch.isfinite(loss):                 # NaN ayıklama adım 1: ilk sonlu olmayan kaybı yakala
        print("kayıp sonlu değil, batch atlandı"); return None
    loss.backward()
    # AMP kullanılıyorsa burada: scaler.unscale_(opt)  (Ders 27)
    toplam_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_NORM)   # KIRPMADAN ÖNCEKİ normu döndürür
    if not torch.isfinite(toplam_norm):          # NaN/inf gradyan: kırpma düzeltmez, adımı at
        opt.zero_grad(set_to_none=True); print("norm sonlu değil, adım atlandı"); return None
    opt.step()
    return float(loss), float(toplam_norm)       # normu günlüğe yaz; kırpılan adım oranını hesapla

# Değere göre kırpma (yön değişir):
#   torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=0.5)
# Eşdeğer elle yazım (küresel norm):
#   norm = torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters() if p.grad is not None))
#   katsayi = torch.clamp(MAX_NORM / (norm + 1e-6), max=1.0)
#   for p in model.parameters():
#       if p.grad is not None: p.grad.mul_(katsayi)
```

Bu kod bu makinede çalıştırıldı (PyTorch 2.15, CPU). Dersteki `norm_kirp` ve `deger_kirp`, `clip_grad_norm_` ve `clip_grad_value_` ile karşılaştırıldı: kırpılmış gradyanlar 3×10⁻⁸ (float32 yuvarlaması) içinde aynı; dönen norm kırpmadan önceki norm; eşik altında gradyan değişmez; elle yazılmış küresel norm kırpması da aynı sonucu verir. NaN gradyanda `clip_grad_norm_` NaN norm döndürür ve bütün gradyanlar NaN olur; kodun `isfinite` denetimi bu adımı atlar. `clip_grad_norm_`'in `error_if_nonfinite` seçeneği vardır (varsayılan kapalı); açılırsa sonsuz norm hata verir.

### Sık yapılan hatalar

**Hata 1: Kırpma yanlış yerde.** Belirti: kırpma ekledin ama hiçbir şey değişmedi. Neden: `step()`'ten sonra ya da `zero_grad()`'dan sonra kırpıyorsun (gradyan sıfır ya da zaten uygulanmış). Düzeltme: sıra `backward` → kırp → `step`.

**Hata 2: AMP'de unscale\_ yok.** Belirti: gradyan normu 65 536 gibi değerler; kırpma hep tetiklenir. Neden: gradyanlar kayıp ölçeğiyle çarpılı. Düzeltme: kırpmadan önce `scaler.unscale_(opt)` (Ders 3.6).

**Hata 3: Kırpmayı NaN çaresi sanmak.** Belirti: kayıp NaN; kırpma ekledin, hâlâ NaN. Neden: NaN gradyan çarpımla düzelmez. Düzeltme: bölüm 9'daki sıra; sonlu olmayan normda adımı atla.

**Hata 4: Eşik çok düşük.** Belirti: eğitim çok yavaş; kırpılan adım oranı %50'nin üzerinde. Neden: kırpma kalıcı bir öğrenme oranı azaltmasına dönüştü (ölçümde p50 eşiğinde adımların %73-80'i). Düzeltme: eşiği yükselt; asıl sorun yüksek öğrenme oranıysa onu düşür.

**Hata 5: Kayıp ölçeği ya da batch değişince eşiği taşımak.** Belirti: eski bir yapılandırmadan alınan eşik yeni kurulumda hep ya da hiç tetiklenmiyor. Neden: norm kayıp ölçeğine ve batch boyutuna bağlı. Düzeltme: eşiği yeniden ölç.

**Hata 6: Tensör başına kırpma.** Belirti: gradyanın yönü bozuluyor; bazı katmanlar fazla küçülüyor. Düzeltme: küresel norm kullan (`clip_grad_norm_` zaten küreseldir).

**Hata 7: Dönen normu atmak.** Belirti: kırpma var ama izleme yok; sorun ancak NaN olunca fark ediliyor. Düzeltme: `clip_grad_norm_`'in dönüş değerini günlüğe yaz.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *g* = (6, 8) gradyanını *τ* = 2 ile normuna göre kırparsak sonuç nedir?

a) (2 ; 2) — her bileşen en çok 2

b) (1,2 ; 1,6) — aynı doğrultuda, norm 2

c) (0,6 ; 0,8) — birim norm

d) (6 ; 8) — kırpma tetiklenmez

**Soru 2.** Tek bir 1000 katlık gradyan sıçraması Adam'ın sonraki adımlarını neden uzun süre yavaşlatır?

a) Ağırlıklar sıçramayla kalıcı olarak bozulur ve geri dönmez

b) Birinci moment *m* sıçramayı çok uzun süre taşır

c) Adam gradyan işaretine bakar; büyük işaret öğrenme oranını sıfırlar

d) Sıçramanın karesi *v*'ye girer; *v* binlerce adım şişik kalır

**Soru 3.** Kırpmasız gradyan normlarının ortancası 0,26'dır. Eşiği *τ* = 0,26 (ortanca) seçersen ne olur?

a) Adımların çoğu kırpılır; öğrenme oranı fiilen düşer

b) Yalnız nadir sıçramalar kırpılır; eğitim hiç etkilenmez

c) Hiç kırpma olmaz, çünkü eşik ortancadan küçük olamaz

d) Gradyanın yönü bozulur, çünkü eşik fazla küçük seçilmiş

**Soru 4.** Her tensörü ayrı ayrı normuna göre kırpmanın, küresel norm kırpmasına göre sakıncası nedir?

a) Daha yavaştır, çünkü her tensör için ayrı döngü gerekir

b) Gradyanın büyüklüğünü sınırlamaz, yalnız yönünü değiştirir

c) Tensörler arası oranlar bozulur; gradyanın yönü değişir

d) Adam ile kullanılamaz, çünkü *m* ve *v* tensör başına tutulur

**Soru 5.** Kayıp NaN oldu. Gradyan kırpma ekledin, hâlâ NaN. İlk bakılacak yer neresidir?

a) Eşiği 10 kat küçült; norm yeterince küçülünce NaN gider

b) İlk sonlu olmayan batch'i ve ileri geçiş çıktılarını denetle

c) Öğrenme oranı çizelgesini kaldır; çizelge NaN üretir

d) Eniyileyiciyi değiştir; Adam yerine düz SGD kullanmayı dene

### Kendin yap

1. **Kaynağa bakmadan yaz.** `global_norm`, `deger_kirp` ve `norm_kirp` işlevlerini yaz. *g* = (3, 4) için *τ* = 1 ve *c* = 1 sonuçlarını, iki tensörlü örnek için küresel norm 13 → 1,3 sonucunu doğrula. Beklenen: (0,6; 0,8), (1; 1), kosinüs 1 ve 0,9899, oran 2,4 korunur.
2. **Bozup ölç.** Uçurum deneyinde (*T* = 30, *η* = 10⁻³, *w*₀ = 1,12) *τ* ∈ {10, 1, 0,1} dene. |*w* − *w*\*| < 0,005 olana kadar kaç adım gerekir? Beklenen: adım boyu ≤ *ητ* olduğundan yaklaşık 0,14/(*ητ*): *τ* = 10 için ≈ 14, *τ* = 1 için ≈ 140, *τ* = 0,1 için ≈ 1400 adım. Eşik azaldıkça güvenli ama yavaş.
3. **Medium yazısı.** Başlık önerisi: "Gradyan kırpma: ölçeği değil yönü koru". Üç şekil fikri: (1) (3, 4) vektörü ve iki kırpma türü, okla ve açıyla (Şekil 2 gibi); (2) kayıp uçurumu ve kırpmalı/kırpmasız yörünge (Şekil 1 gibi); (3) kendi eğitiminin gradyan normu zaman serisi, yüzdelik çizgileri ve kırpılan adım oranıyla.

## Cevaplar

### Konu 1: Kaybolan ve patlayan gradyan

#### Önce hatırla

**Soru 1.** *σ*′(*z*) = *σ*(*z*) (1 − *σ*(*z*)). *z* = 0'da *σ* = 1/2 olur ve türev 1/4 = 0,25 ile en büyük değerine ulaşır. Bu derste bu sayının sonucunu çıkaracağız.

**Soru 2.** VJP, *v*ᵀ*J* çarpımıdır; *v* çıktıdan gelen gradyandır. Jacobian *n*×*n* boyutundadır ve çoğu katmanda yapısı özeldir (ör. köşegen çarpı matris). Tamamını kurmak bellek ve zaman israfıdır. Geri yayılım her katmanda yalnız *v*ᵀ*J*'yi hesaplar.

**Soru 3.** ∂*L*/∂*z* = *p* − *y* (batch ortalamasında 1/*N* ile). Bu derste ağın en üst katmanından geriye akan ilk gradyan budur.

#### Kendini sına

**Soru 1: c)** Doğru: ‖*J*ₗ‖₂ ≤ 0,25·2 = 0,5; 20 katmanda 0,5²⁰ = 9,5×10⁻⁷. 0,25²⁰ matris normunu 1 sayar; bu tipik oran olabilir ama üst sınır değildir. Küçük kuvvetler katman sayısını yanlış kullanır.

**Soru 2: a)** Doğru: varyans her katmanda 1/2 ile çarpılır; standart sapma 1/√2 ile. 30 katmanda (1/√2)³⁰ = 2⁻¹⁵ ≈ 3×10⁻⁵. 0,5³⁰ ≈ 9×10⁻¹⁰ varyansın oranıdır; sorulan std'dir. Kod çıktısında 49 katman için `2^(−24,5) ≈ 4×10^(−8)` görüldü.

**Soru 3: d)** Doğru: |*z*| büyükse tanh(*z*) → ±1. Büyük `σ_w` her katmanda |*z*|'yi büyütür; bu Şekil 5'in alt satırıdır. Küçük ağırlıklar tersine histogramı 0'a yığar. Öğrenme oranı henüz eğitim yokken (ilk ileri geçiş) etkili değildir.

**Soru 4: b)** Doğru: std her katmanda √2 ile çarpılır; 20 katmanda (√2)²⁰ = 2¹⁰ = 1024. 2²⁰ ≈ 10⁶ varyansın oranıdır. Büyüme doğrusal değil üsteldir. Kod çıktısında 49 katmanda 1,8×10⁷ ölçüldü (√2⁴⁹ ≈ 1,7×10⁷ ile uyumlu).

**Soru 5: c)** Doğru: `‖g_0‖ ≤ ∏ ‖J_l‖‖g_M‖` üst sınırdır. Spektral norm en kötü yönü ölçer; gradyan o yönde olmayabilir. Yine de çarpanlar 1'den büyükse patlama riski vardır. "Kesinlikle büyür" eşitliği iddia eder; "kaybolur" ve "değişmez" 1,1'in üstel etkisini yok sayar.

### Konu 2: İlklendirme: Xavier ve Kaiming

#### Önce hatırla

**Soru 1.** Gradyan varyansı katman başına `χ = σ_w^2E[φ′(z)^2]` ile çarpılır (ağırlık varyansı `σ_w^2/n` için). *χ* < 1 kaybolur, *χ* > 1 patlar. Sağlıklı ağda *χ* ≈ 1. ReLU için *E*[*φ*′²] = 1/2, bu yüzden `σ_w^2 = 2` gerekir. Bu dersin işi bu sayıyı türetmek.

**Soru 2.** *W* şekli (*n*ₒᵤₜ, *n*ᵢₙ) olur. *X* şekli (*N*, *n*ᵢₙ), *Y* şekli (*N*, *n*ₒᵤₜ). Her çıktı birimi *n*ᵢₙ girdinin ağırlıklı toplamıdır. Bu derste *n*ᵢₙ = fan\\_in, *n*ₒᵤₜ = fan\\_out.

**Soru 3.** −ln(1/*C*) = ln *C*. *C* = 10 için 2,303. Bu, bu dersin "başlangıç kaybı" kontrolüdür.

#### Kendini sına

**Soru 1: b)** Doğru: *a* = √(6/(*n*ᵢₙ + *n*ₒᵤₜ)) = √(6/400) = √(0,015) = 0,1225. 0,1414 yalnız *n*ᵢₙ'i kullanır (Kaiming düzgün benzeri). 0,2449 yalnız *n*ₒᵤₜ'u kullanır. 0,0707 Xavier *normal* std'sine benzer ama √(2/400) std'dir, düzgün sınırı değil (*a* = √3 std).

**Soru 2: c)** Doğru: *E*[ReLU(*z*)²] = (1/2)*E*[*z*²]; katman varyansı `n_in σ_w^2·1/2` olur ve 1'e eşitlemek için `σ_w^2 = 2/n_in` gerekir. Pozitif/negatif ağırlıklar ortalamayı sıfırlar, varyansı değil. Geri geçişin *n*ₒᵤₜ toplamı fan\_out modunu ilgilendirir. Batch bağımsızlığı ilklendirme türetmesine girmez.

**Soru 3: a)** Doğru: *h* = 0 olduğu için ∂*L*/∂*W*₂ = 0; *W*₂ = 0 olduğu için gizli katmana gradyan da 0. Yalnız çıkış sapması gradyan alır. Farklılaşma olmaz; simetri bozulmadığı gibi gradyan bile akmaz. Sıfıra bölme yok; kayıp ln *C*'ye (ya da sınıf dağılımının entropisine) yakınsar.

**Soru 4: d)** Doğru: katman başına varyans çarpanı 1/2·*n*·1/3*n* = 1/6; std çarpanı 1/√6. 20 katmanda 6⁻¹⁰ = 1,65×10⁻⁸. 6⁻²⁰ varyansın oranıdır. 2⁻¹⁰ yalnız ReLU'nun yarısını sayar, 1/3 çarpanını atlar.

**Soru 5: b)** Doğru: başlangıç kaybı ln *C*'den büyük, ağın düzgün olmayan ve kendinden emin tahmin yaptığını gösterir. Şekil 5'te *s* ≈ 6 logit std'si bu kayıp aralığına denk gelir. Öğrenme oranı henüz kaybı değiştirmeden ilk ileri geçişte etkili değildir. Sızıntı kaybı düşürür, yükseltmez. Ortalama bozulması yoktur.

### Konu 3: Batch Normalization

#### Önce hatırla

**Soru 1.** ReLU, ön-aktivasyonun yarısını (negatif tarafı) sıfırlar. Simetrik bir girdi için ReLU çıkışının ikinci momenti, ön-aktivasyon varyansının yarısıdır. Varyansın korunması için *n*ᵢₙ Var(*w*)·1/2 = 1 olmalı; buradan Var(*w*) = 2/*n*ᵢₙ çıkar. Xavier'de bu yarım çarpanı yoktur; tanh gibi sıfır merkezli, doğrusala yakın aktivasyon varsayılır.

**Soru 2.** Çıkış katmanı küçük ağırlıkla başlarsa logit'ler sıfıra yakındır, softmax yaklaşık düzgün dağılım verir. Çapraz entropi ln *C* = ln 10 ≈ 2,303 olur. Çok daha büyük bir ilk kayıp, çıkış katmanının fazla büyük ilklendirildiğini gösterir.

**Soru 3.** Sigmoid türevi en çok 0,25'tir. Her katman gradyanı en çok 0,25 ile çarpar (ağırlıkların etkisini bir kenara bırakırsak). Yirmi katmanda çarpım 0,25²⁰ = 2⁻⁴⁰ ≈ 9×10⁻¹³ olur. Gradyan fiilen kaybolur.

#### Kendini sına

**Soru 1: b)** Doğru: 1024. Kanal başına istatistik, kanal dışındaki bütün eksenler üzerinden alınır: 16·8·8 = 1024. 16 yalnız batch ekseni olurdu; evrişimde konumlar da aynı özelliğin örnekleridir. *C*·*H*·*W* tek bir örnekteki bütün kanalları karıştırır; bu LayerNorm'un mantığıdır (Konu 4). 32768 bütün tensörü tek bir gruba koyardı.

**Soru 2: d)** Doğru: son seçenek. Eğitim modunda istatistik o batch'ten hesaplanır; aynı örnek farklı komşularla farklı çıktı verir (kodda −0,062 ve −2,24). Gradyan ve ağırlık güncellemesi `eval()` ile değil `no_grad`/eniyileyici ile ilgilidir. İkinci seçenek tam tersini söyler: çıktı batch'e bağlıdır. Mod kendiliğinden değişmez.

**Soru 3: a)** Doğru: 1,342. *μ* = 4, *σ*² = 5, *σ* = √5; (7 − 4)/√5 = 1,342. 0,6 varyansa bölmek olurdu (karekökü unutmak). 3 ölçeklemeyi unutmak. 0,894 payı yanlış hesaplamaktan (2 almaktan) çıkar.

**Soru 4: c)** Doğru: sıfır. ∂*L*/∂*b* = Σᵢ ∂*L*/∂*z*ᵢ ve BatchNorm'un geri geçişinde Σᵢ ∂*L*/∂*z*ᵢ = 0 (bölüm 5). Bu, ileri geçişte *b*'nin ortalama çıkarmayla silinmesinin geri geçişteki karşılığıdır. Her batch boyutunda geçerlidir (*m* ≥ 2).

**Soru 5: b)** Doğru: ikinci seçenek. BatchNorm çıkışına her adımda değişen gürültü ekleyerek dağılım kaymasını kasıtlı artırmak, eğitimi standart BatchNorm'a göre belirgin biçimde yavaşlatmadı; demek ki kaymayı azaltmak başarının asıl nedeni değil. Santurkar ve arkadaşları asıl etkinin kayıp yüzeyinin pürüzsüzleşmesi olduğunu savundu. BatchNorm'un yararı iyi belgelenmiştir; birinci ve üçüncü seçenek deneye aykırıdır.

### Konu 4: LayerNorm, GroupNorm ve RMSNorm

#### Önce hatırla

**Soru 1.** *m* = *N*·*H*·*W* değerden. İstatistik kanal dışındaki bütün eksenler (batch, yükseklik, genişlik) üzerinden alınır. Kanal başına bir *μ*, bir *σ*², bir *γ*, bir *β* vardır.

**Soru 2.** İstatistik *m* örnekten *tahmin* edilir. Gauss veride varyans tahmininin göreli hatası √(2/(*m* − 1))'dir; *m* küçükse hata büyüktür. Ayrıca eğitimdeki gürültülü batch istatistiği ile çıkarımdaki hareketli ortalama arasındaki fark büyür.

**Soru 3.** Toplanır. Her yol için yerel türevler zincir kuralıyla çarpılır; yolların katkıları toplanır. Konu 3'te *x*ᵢ'nin üç yolu (doğrudan, *μ* üzerinden, *σ* üzerinden) bu yüzden toplandı. Bu derste de aynı kural işleyecek.

#### Kendini sına

**Soru 1: c)** Doğru: 1024. Grup başına *C*/*G* = 4 kanal vardır; her kanalda 16·16 = 256 konum; 4·256 = 1024. 256 tek bir kanal olurdu (InstanceNorm). 4096 *G* ile çarpar, oysa *G* grup sayısıdır ve kümeye girmez. 16384 bütün kanallar demektir (LayerNorm).

**Soru 2: a)** Doğru: BatchNorm. İstatistiği batch'ten alan tek yöntem odur; çıkarımda batch güvenilmez olduğundan hareketli ortalamaya geçer. Öbür üçü istatistiği tek örneğin içinden hesaplar; eğitim ve çıkarımda aynı formülü uygular, hiçbir şey kaydetmez.

**Soru 3: d)** Doğru: 1/√(21) = 0,218. `mean(x^2) = 21`, RMS = √(21) = 4,583. −1,342 LayerNorm'un ilk elemanıdır; RMSNorm ortalamayı çıkarmaz. 0,25 ortalamayla bölmek. 0,048 karekökü unutmak.

**Soru 4: b)** Doğru: ikinci seçenek. *L*(*aW*) = *L*(*W*) olduğundan çıktı değişmez; her iki yanın *W*'ya göre türevi *a*∇*L*(*aW*) = ∇*L*(*W*) verir, yani ∇*L*(2*W*) = ∇*L*(*W*)/2. Gradyanın iki katına çıkması, ölçeğin gradyanı büyüttüğü normalizasyonsuz ağdaki sezgidir; burada tersi olur. Bu yüzden normu büyüyen ağırlığın etkin öğrenme oranı düşer.

**Soru 5: c)** Doğru: üçüncü seçenek. Pre-norm'da *x*ₗ₊₁ = *x*ₗ + *F*(LN(*x*ₗ)); Jacobian'da *I* terimi vardır ve normalizasyon Jacobian'ı bu yolda yoktur. İlk seçenek post-norm'u anlatır. İkincisi post-norm'un tanımıdır ve warmup ihtiyacı post-norm'da daha fazladır. Dördüncüsü anlamsızdır: alt blok atlanmaz, toplanır.

### Konu 5: Artık bağlantılar

#### Önce hatırla

**Soru 1.** 0,9⁵⁰ ≈ 5,2×10⁻³. Gradyan yaklaşık 200 kat küçülür. Çarpan 1,1 olsaydı 1,1⁵⁰ ≈ 117 kat büyürdü. Derin ağda gradyan, Jacobian'ların çarpımıdır; çarpım üstel büyür ya da küçülür.

**Soru 2.** Simetri. Aynı katmandaki her nöron aynı çıktıyı üretir ve aynı gradyanı alır; güncelleme sonrası da aynı kalırlar. Bütün nöronlar kopya olarak kalır. Bu derste ağırlığın *bir bölümünü* (artık dalın son katmanını) sıfırlayacağız; bu simetri sorunu yaratmaz, çünkü katmanın öbür ağırlıkları rastgeledir.

**Soru 3.** *x*ₗ₊₁ = *x*ₗ + *F*(LN(*x*ₗ)). Jacobian *I* + ∂*F*/∂*x* olur; *I* terimi gradyanın normalizasyon Jacobian'ından geçmeden akmasını sağlar. Bu derste bu "toplam yapısı"nı sıfırdan, her adımıyla türeteceğiz.

#### Kendini sına

**Soru 1: a)** Doğru: 1,26. *g*₀ = (1 + 0,5)(1 − 0,3)(1 + 0,2) = 1,5·0,7·1,2 = 1,26. −0,03 düz ağın tek yoludur (*w*₀*w*₁*w*₂). 0,40 yalnız uzunluk-1 yollarının toplamıdır. 1,40 uzunluk-2 ve uzunluk-3 yollarını (−0,11 − 0,03) unutur.

**Soru 2: c)** Doğru: eniyileme zorluğu. Aşırı öğrenmede eğitim hatası düşük olur; burada eğitim hatasının kendisi yüksek. Yapıcı argüman: sığ ağa kimlik katmanları eklenirse eğitim hatası artmamalı. Makale, BatchNorm'lu ağlarda ileri ve geri sinyallerin sağlıklı olduğunu ölçer; bu yüzden bozulmanın kaybolan gradyandan kaynaklanmasının olası olmadığını yazar. Veri azlığı eğitim hatasını yükseltmez, test hatasını yükseltir.

**Soru 3: b)** Doğru: ikinci seçenek. *E*[*b*/*p*] = 1 olduğundan eğitimde dalın beklenen katkısı zaten *F*(*x*)'tir; çıkarımda ek ölçek gerekmez. Birinci seçenek özgün (ters ölçeksiz) kuraldır; ters ölçekli eğitimle birlikte yapılırsa dal iki kez küçülür. Üçüncüsü çift ölçekleme. Dördüncüsü ağı bozar.

**Soru 4: d)** Doğru: *W*₁. ∂*L*/∂*W*₁ *W*₂ üzerinden akar ve *W*₂ = 0 iken sıfırdır. *W*₂'nin gradyanı *g* *a*ᵀ'dır ve sıfır değildir. *g*ₗ = *g*ₗ₊₁ + *J*ᵀ*g*ₗ₊₁ ve *J* = 0 olduğundan *g*ₗ = *g*ₗ₊₁; sıfır değil, kayıpsız iletilir.

**Soru 5: c)** Doğru: 2¹⁰ = 1024 yol; uzunluk Binomial(10, 1/2), ortalama *M*/2 = 5. On yol, her bloğun tek başına seçilmesi demektir (yalnız uzunluk-1 yollar). 100 yanlış kuvvet. Ortalama 10 olması için bütün dalların hep kullanılması gerekir; bu yalnız tek bir yoldur.

### Konu 6: Gradyan kırpma

#### Önce hatırla

**Soru 1.** Dal kazancı *ρ* = 1 ise gradyan her blokta √(1 + *ρ*²) = √2 kat büyür. 50 blokta 2²⁵ ≈ 3×10⁷. Kimlik yolu gradyanın *kaybolmasını* önler; patlamasını önlemez.

**Soru 2.** Gradyan her adımda *c* kat büyürse *m* *c* kat, √*v* *c* kat büyür. Güncelleme *m̂*/(√(*v̂*) + *ε*) oranıdır; *c* sadeleşir (*ε* ihmal edilirse). Bu derste bunun bir sonucunu göreceksin: sabit katsayıyla kırpma Adam'ı değiştirmez; yalnız adımdan adıma değişen katsayı değiştirir.

**Soru 3.** Mini-batch gradyanı *ĝ* = ∇*L* + gürültü ve gürültünün kovaryansı Σ/*B*. Beklenen kare norm: *E*‖*ĝ*‖² = ‖∇*L*‖² + tr(*Σ*)/*B*. *B* büyüdükçe norm düşer (gürültü payı azalır). Sonuç: kırpma eşiği batch boyutuyla birlikte yeniden ayarlanmalıdır.

#### Kendini sına

**Soru 1: b)** Doğru: (1,2 ; 1,6). ‖*g*‖ = 10; *s* = 2/10 = 0,2; *g*′ = (1,2; 1,6), normu 2. (2 ; 2) değere göre *c* = 2 kırpmasının sonucudur ve yönü değiştirir. (0,6 ; 0,8) normu 1 yapar, oysa eşik 2. (6 ; 8)'de norm 10 > 2 olduğundan kırpma tetiklenir.

**Soru 2: d)** Doğru: son seçenek. *v*'ya (1 − *β*₂)*G*² eklenir ve *β*₂ = 0,999 ile ancak yaklaşık binlerce adımda söner; güncelleme *m*/√*v* bu süre boyunca küçük kalır. *m* ise *β*₁ = 0,9 ile yaklaşık 10 adımda unutur. Adam işarete değil *m*/√*v* oranına bakar. Ağırlıklar sıçrama adımında 3 *η* civarı hareket eder (Adam sınırı); kalıcı bozulma olmaz.

**Soru 3: a)** Doğru: ilk seçenek. Normların yarısı ortancanın üstündedir ve bunlar *τ*'ya çekilir (ölçümde adımların %73-80'i). Norma göre kırpma yönü her eşikte korur; son seçenek yanlıştır. Nadir sıçramaları hedeflemek için eşik 90. yüzdelik civarında olmalı. Eşik ortancadan küçük olabilir; kırpma çok sık tetiklenir.

**Soru 4: c)** Doğru: üçüncü seçenek. Her tensör kendi katsayısıyla çarpılınca tensörlerin birbirine oranı değişir (örnekte `‖g_b‖/‖g_W‖`, 2,4'ten 1,0'a düştü). Küresel norm tek katsayı kullanır, oranları korur. Ayrı kırpma her tensörün normunu da sınırlar; ikinci seçenek bu yüzden yanlıştır. Hız farkı sakıncanın asıl nedeni değildir. Adam ile birlikte kullanılabilir.

**Soru 5: b)** Doğru: ikinci seçenek. NaN çarpımla düzelmez: *s*·NaN = NaN. Neden çoğunlukla veride ya da ileri geçişteki bir sayısal işlemdedir (log 0, sıfıra bölme, taşma). Eşiği küçültmek NaN'ı etkilemez. Çizelge ve eniyileyici değişikliği teşhis olmadan yapılan rastgele denemelerdir.

## Ders özeti

- Gradyan, Jacobian'ların çarpımıdır: ‖*g*₀‖ ≤ ∏‖*J*ₗ‖₂ ‖*g*\_M‖. Sigmoid türevi en çok 0,25'tir; 50 katmanda gradyan girişe doğru onlarca mertebe küçülür. Katman başına çarpan *χ* = *σ*\_w² *E*[*φ*′(*z*)²] 1'den küçükse gradyan kaybolur, büyükse patlar.
- Xavier Var(*w*) = 2/(*n*ᵢₙ + *n*ₒᵤₜ) kullanır. Kaiming ReLU için Var(*w*) = 2/*n*ᵢₙ kullanır; çünkü ReLU ikinci momenti yarıya indirir. Tüm ağırlıklar sıfır ya da aynı olursa simetri bozulmaz; ağırlıklar rastgele seçilir.
- BatchNorm her kanalı batch üzerinden ortalar: *y*ᵢ = *γ**x̂*ᵢ + *β*. Eğitimde batch istatistiğini, çıkarımda hareketli ortalamayı kullanır. Gradyanı batch üzerinde toplamı sıfır olur ve önündeki sapma gereksizdir. Batch küçülünce istatistik gürültülenir.
- LayerNorm istatistiği örnek içinden alır; eğitim ve çıkarım aynıdır. RMSNorm ortalama çıkarmaz. Normalizasyondan önceki *W* için *L*(*aW*) = *L*(*W*); etkin öğrenme oranı *η*/‖*W*‖² olur.
- Artık blokta *g*ₗ = *g*ₗ₊₁ + *J*ₗᵀ*g*ₗ₊₁; çarpım yerine toplam vardır ve *g*\_M terimi derinlikten bağımsız ulaşır. Kimlik yolu gradyanın kaybolmasını önler; patlamasını önlemez. Pre-norm kimlik yolunda normalizasyon Jacobian'ı taşımaz.
- Norma göre kırpma *g*′ = *g*·min(1, *τ*/‖*g*‖) yönü korur ve adımı *ητ* ile sınırlar. Değere göre kırpma yönü değiştirir. Kırpma yalnız üst sınır koyar; küçük gradyanı büyütmez. Eşik, kırpmasız normların dağılımından seçilir.

## Gezinme

- Önceki ders: [Derin Öğrenme 3.3 — Optimizasyon](https://medium.com/p/03bce7d416da)
- Sonraki ders: [Derin Öğrenme 3.5 — Genelleme](https://medium.com/p/bb9e99aeb4b9)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Neural Networks: Zero to Hero (Karpathy)](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) — Konu 1: "Building makemore Part 3: Activations & Gradients, BatchNorm" dersi: aktivasyon ve gradyan histogramları, doygunluk, ilklendirme etkisi. Video listesinden seç. Kod: [nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero). Konu 2: "Building makemore Part 3: Activations & Gradients, BatchNorm" dersi: ilklendirme, kazanç, başlangıç kaybı ve doygunluk. Kod: [nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero).

Kaynak 2: [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/) — Konu 1: ilklendirme ve gradyan akışı bölümleri (Bölüm 7: Gradients and initialization). Konu 2: Bölüm 7: "Gradients and initialization"; He ilklendirmesinin varyans türetmesi. Konu 3: Bölüm 11 (Residual networks) içindeki Batch normalization altbölümü. Konu 4: Bölüm 11'de normalizasyon yöntemlerinin karşılaştırıldığı kısım. Konu 5: Bölüm 11 (Residual networks): artık bağlantılar, gradyan akışı ve artık ağlarda patlayan gradyan.

Kaynak 3: [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/) — Konu 1: Bölüm 8.2.4 (uçurumlar ve patlayan gradyan) ve 8.2.5 (uzun vadeli bağımlılıklar: kaybolan ve patlayan gradyan). Konu 2: Bölüm 8.4: parametre ilklendirme stratejileri. Konu 6: Bölüm 8.2.4 "Cliffs and Exploding Gradients": uçurum sezgisi ve kırpma.

Kaynak 4: [Dive into Deep Learning](https://d2l.ai/) — Konu 1: 4.4 "Numerical Stability and Initialization": kaybolan ve patlayan gradyanın kodlu anlatımı. Konu 2: 4.4 "Numerical Stability and Initialization": Xavier ilklendirmesinin türetmesi ve kodu. Konu 3: 7.3 "Normalization Layers" (7.3.1 Batch Normalization; PyTorch kodlu). Konu 4: 7.3.4 "Normalization without Batch Statistics" (Layer, Group ve Instance Normalization) ve 11.1.2 "Normalization" (pre-norm, post-norm, RMSNorm). Konu 5: Bölüm 7.4 "Residual Networks" (eski adı "Residual Networks (ResNet) and ResNeXt"; ResNeXt hâlâ orada geçer; PyTorch kodlu). Konu 6: 8.4 "Recurrent Neural Networks" içindeki "Gradient Clipping" alt başlığı.

Kaynak 5: [Glorot ve Bengio (2010), Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html) — Konu 2: Bölüm 4.2.1: ileri ve geri koşul (Denklem 10–12), standart ilklendirmenin analizi (Denklem 15) ve normalleştirilmiş (Xavier) ilklendirme (Denklem 16).

Kaynak 6: [He ve ark. (2015), Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852) — Konu 2: Bölüm 2.2: ReLU için ileri (Denklem 7–10) ve geri (Denklem 11–14) türetme, ilk katman notu, PReLU koşulu (Denklem 15).

Kaynak 7: [PyTorch `torch.nn.init` belgesi](https://docs.pytorch.org/docs/stable/nn.init.html) — Konu 2: başlatıcı formülleri ve `calculate_gain` tablosu.

Kaynak 8: [Batch Normalization (2015)](https://arxiv.org/abs/1502.03167) — Konu 3: Bölüm 3 ve alt bölümleri: BN dönüşümü ve geri yayılım formülleri, eğitim ile çıkarım, evrişimde uygulama, öğrenme oranı ve düzenlileştirme. Konu 4: karşılaştırma için Bölüm 3.

Kaynak 9: [Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html) — Konu 3: "Building makemore Part 3: Activations & Gradients, BatchNorm" (BatchNorm'u sıfırdan ekler, aktivasyon ve gradyan istatistiklerini izler) ve "Building makemore Part 4: Becoming a Backprop Ninja" (BatchNorm geri geçişini elle yazar). Konu 4: "Let's build GPT: from scratch, in code, spelled out" (LayerNorm'un ve pre-norm yerleşiminin transformer içinde kullanılışı). Konu 5: "Let's build GPT: from scratch, in code, spelled out" videosunda transformer bloğundaki artık bağlantılar.

Kaynak 10: [Layer Normalization (2016)](https://arxiv.org/abs/1607.06450) — Konu 4: LayerNorm'un tanımı ve BatchNorm'dan farkı; ağırlık ve veri dönüşümlerine karşı değişmezlik özelliklerinin analizi.

Kaynak 11: [Root Mean Square Layer Normalization (2019)](https://arxiv.org/abs/1910.07467) — Konu 4: RMSNorm'un tanımı, yeniden ölçeklemenin yeterli olduğu varsayımı ve değişmezlik analizi.

Kaynak 12: [Deep Residual Learning (ResNet, 2015)](https://arxiv.org/abs/1512.03385) — Konu 5: Bölüm 1 (bozulma gözlemi, düz ağlarda eğitim hatası), Bölüm 3 (artık öğrenme, kimlik kısayolu, izdüşüm kısayolu), Bölüm 4.1 (kısayol seçenekleri A, B, C ve darboğaz mimarisi).

Kaynak 13: [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook) — Konu 6: eğitim kararsızlığı ve gradyan kırpma tartışması (depoda "gradient clipping" ifadesini ara); eşik seçimi için gradyan normu dağılımına bakma önerisi.

Kaynak 14: [A Recipe for Training Neural Networks (Karpathy)](http://karpathy.github.io/2019/04/25/recipe/) — Konu 6: hata ayıklama sırası: başlangıç kaybını doğrula, tek batch'e ezberlet. NaN ayıklamanın bu sırayla uyumlu olduğuna dikkat et.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
