# Notlar

## Öğrenci tercihleri
- Dil her zaman Türkçe. Cümle kısa, etken çatı, bir cümlede bir fikir.
- "Baştan, hiçbir ayrıntıyı atlamadan" anlatım istiyor (2026-11-30).
- Görsel ve çeşitli anlatım istiyor: her derste en az iki şekil.
- Öğrendiğini Medium'da yazacak; her ders bir yazı fikri ile biter.
- İngilizce kaynak okumak yavaş; ders kendi başına yeterli olmalı.

## Terim sözlüğü (her derste aynı terim)
İlk geçişte "Türkçe (English)" biçiminde yaz; sonra yalnız Türkçesini kullan.

| Türkçe | English |
|---|---|
| sinir ağı | neural network |
| katman | layer |
| ağırlık | weight |
| sapma | bias |
| aktivasyon | activation |
| kayıp | loss |
| gradyan | gradient |
| geri yayılım | backpropagation |
| ileri geçiş / geri geçiş | forward pass / backward pass |
| hesap grafı | computational graph |
| otomatik türev | automatic differentiation |
| zincir kuralı | chain rule |
| öğrenme oranı | learning rate |
| eniyileyici | optimizer |
| ilklendirme | initialization |
| normalizasyon | normalization |
| düzenlileştirme | regularization |
| ağırlık sönümü | weight decay |
| aşırı öğrenme | overfitting |
| genelleme | generalization |
| artık bağlantı | residual connection |
| karışık duyarlık | mixed precision |
| KL sapması | KL divergence |
| tohum | seed |
| çıkarım | inference |

Çevrilmeyen terimler (İngilizce kalır): batch, mini-batch, epoch, momentum, dropout, logit, softmax, warmup, tensor (yazımı: tensör), broadcast.

## Gösterim kuralları (bütün derslerde ve başvuru sayfalarında aynı)

| Kavram | Simge | Not |
|---|---|---|
| Doğal logaritma | \(\ln\) | `\log` yazılmaz; taban 2 ya da 10 gerekirse \(\log_2\), \(\log_{10}\) |
| Sınıf sayısı | \(C\) | \(K\) kullanılmaz |
| Örnek sayısı / batch boyutu | \(N\) / \(B\) | |
| Kayıp | \(L\) | katman ya da blok sayısı için \(L\) kullanılmaz |
| Katman / blok sayısı | \(M\) | katman indisi \(l\) |
| Parametre | \(\theta\) | ağırlık matrisi \(W\), sapma \(b\) |
| Güncelleme indisi | \(\theta_t = \theta_{t-1} - \eta\, g_t\) | \(g_t\): \(\theta_{t-1}\) noktasındaki gradyan; \(t = 1, 2, \dots\) (Adam makalesinin kuralı) |
| Öğrenme oranı | \(\eta\) | |
| Momentum katsayısı | \(\beta\) | Adam'da \(\beta_1, \beta_2\) |
| Sönümleme (dampening) | \(d\) | \(\tau\) kullanılmaz |
| Norm kırpma eşiği | \(\tau\) | |
| Ağırlık sönümü katsayısı | \(\lambda\) | |
| Leaky ReLU eğimi | \(\alpha\) | BatchNorm hareketli ortalama katsayısı da \(\alpha\); aynı derste ikisi geçerse eğim \(\alpha_{\text{leaky}}\) |
| Dropout tutma olasılığı | \(q\) | PyTorch'un `p` değeri \(1-q\) |

Bir simge değiştirilirken dersin elle örnekleri, şekilleri, sınavları ve kod yorumları da aynı simgeye çevrilir; sayısal değerler değişmez.

## Ortam
- Python: `py -3.12`. Çalışma alanında `.venv` var; içinde NumPy ve PyTorch 2.15 (yalnız CPU) kurulu.
- `.venv-gpu`: PyTorch 2.15 (CUDA 13.2) ve torchvision 0.29; GPU: RTX 5070 Ti 16 GB.
- Kod çalıştırma: `.venv\Scripts\python.exe dosya.py`.
- GPU sürümü süreç başına birkaç GB commit bellek ister: aynı anda tek GPU süreci çalıştır; önce boş commit'e bak (en az 8 GB).
- MSVC Build Tools 2022 kurulu; `cl` PATH'te değil. `torch.compile` için `vcvars64.bat` ortamı gerekir.
- 2026-11-30: 30 ders ve başvuru sayfaları bağımsız denetimden geçti; kodlar çalıştırıldı, sıfırdan yazılan yöntemler PyTorch karşılıklarıyla sayısal olarak karşılaştırıldı.
