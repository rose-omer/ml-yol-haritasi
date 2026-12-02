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
